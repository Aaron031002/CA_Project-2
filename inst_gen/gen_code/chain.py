"""The program of one core (or one 2-core group) running the whole MLP on M images.

Groups never talk to each other; a case with batch B has B/M groups.

Options (opts dict):
  l0_fracs    cumulative K fractions where layer 0 is cut into chunks, so the matmul on the
              first chunk starts while the rest of the input is still loading
  fold        (f, g): layers f..g take their bias from an augmented weight [W; b] in the cache
              (the activation carries a ones column), which removes their BIAS_ADD
  csm = 2     pairwise softmax for one image (M = 1): broadcast the 10 logits into a 10x10 matrix
              d_ij = z_i - z_j (TMU view + BIAS_ADD of -z), then p_i = 1 / (sum_j 1/sig(d_ij) - 10).
              Accurate for any logit size (1/sig(-big) = inf -> p = 0; every summand is >= 1, so
              no NaN and no cancellation), no maximum needed, and faster than SOFTMAX's fixed cost
  csplit      list of layers n: layer n is computed in two column halves and layer n+1 in the
              two matching K halves, so the bias+ReLU of one half overlaps the other matmul
  colsplit    shorthand for csplit = [L-2]
  tailsplit   (2-core groups) the helper, idle after layer 1, also computes the second column
              half of layer L-2 and the matching K half of layer L-1: the root sends it the
              layer L-3 activations and gets a 10-value partial sum back
  l0split     h (2 or 4): the last layer-0 chunk is computed in h column blocks and layer 1 in
              the matching h row blocks, so the partial-sum ADD + ReLU of one block overlaps the
              matmul of the next (these Vector ops cost ~220 cycles each on 4x256 values)
  la          lookahead (layers) for the reads of later biases / folded weights (default 2)
  upfront     read all biases / folded weights before the chain starts (instead of lookahead)
  l0_late     emit the layer-0 matmuls after the early reads (instead of right after their
              input chunk)

Instruction order matters: each core dispatches in program order and stalls when a unit's
8-entry queue is full, and its DRAM serves one request at a time in arrival order.  So the
input chunks and layer-0 matmuls go first, then the few reads needed early, then constants;
later biases and folded weights are read a few layers ahead, inside the chain, so that reads
stuck behind the long layer-0 weight fetch never fill the DMA queue and block dispatch.
"""
from prog import *


def kchunks(K, fracs, align):
    bounds = [0]
    for f in fracs:
        b = int(round(K * f / align)) * align
        b = max(bounds[-1] + align, min(K - align, b))
        bounds.append(b)
    bounds.append(K)
    return list(zip(bounds[:-1], bounds[1:]))


def build_core(p, c, cfg, B, r0, r1, opts, grp=None):
    """grp = dict(q, Q, root, pkts, members[, tail_x, tail_back]): model-parallel group.  Core q
    computes layer-0 columns [q*N0/Q, (q+1)*N0/Q) and the matching K-slice of layer 1; helpers
    (q > 0) send their layer-1 partial sums to the root, which adds them and runs the rest."""
    dims = layer_dims(cfg)
    L = len(dims) - 1
    M = r1 - r0
    inp, outp = in_path(B), out_path(cfg, B)
    N0 = dims[1]
    q, Q = (grp["q"], grp["Q"]) if grp else (0, 1)
    n0a, n0b = q * N0 // Q, (q + 1) * N0 // Q
    helper = q != 0
    chunks = kchunks(784, opts.get("l0_fracs", []), opts.get("align", p.mac))

    fold = opts.get("fold")
    if fold:
        assert 1 <= fold[0] <= fold[1] <= L - 1
        assert not grp or fold[0] >= 2
    if helper:
        fold = None
    folded = set(range(fold[0], fold[1] + 1)) if fold else set()
    csm = int(opts.get("csm", 0))
    assert csm in (0, 2)
    csm2 = csm == 2 and not helper
    if csm2:
        assert M == 1
    tailsplit = bool(opts.get("tailsplit")) and grp is not None and L >= 4 \
        and not ({L - 2, L - 1} & folded)
    csplit = set(opts.get("csplit", []))
    if opts.get("colsplit"):
        csplit.add(L - 2)
    if helper:
        csplit = set()
    for n in sorted(csplit):
        assert 1 <= n <= L - 2 and not ({n, n + 1} & folded) and n + 1 not in csplit, (n, csplit)
        assert not (tailsplit and n + 1 >= L - 2)
        assert not grp or n >= 2
    la = int(opts.get("la", 2))
    upfront = bool(opts.get("upfront"))
    l0_late = bool(opts.get("l0_late"))
    if tailsplit:
        Nt = dims[L - 1]
        ht = Nt // 2
    hs = int(opts.get("l0split", 0)) if not grp else 0
    if hs:
        assert not (fold and fold[0] == 1) and N0 % hs == 0 and L >= 3
    blk = [(i * N0 // hs, (i + 1) * N0 // hs) for i in range(hs)] if hs else None
    assert not (hs and 1 in csplit), "l0split already splits layer 1"

    # ---------------- input chunks and layer-0 matmuls ----------------
    xs, parts = [], []

    def emit_l0(i):
        k0, k1 = chunks[i]
        if hs and i == len(chunks) - 1:
            parts.append([p.array(c, w_path(cfg, 0), k0, k1, a, b, xs[i], int(j == hs - 1), stride=N0,
                                  comment=f"L0 K {k0}:{k1} N {a}:{b}") for j, (a, b) in enumerate(blk)])
            return
        parts.append(p.array(c, w_path(cfg, 0), k0, k1, n0a, n0b, xs[i], 1, stride=N0,
                             comment=f"L0 K {k0}:{k1} N {n0a}:{n0b}"))

    for i, (k0, k1) in enumerate(chunks):
        xs.append(p.dram_read(c, inp, r0, r1, k0, k1, stride=784, comment=f"x[{r0}:{r1}, {k0}:{k1}]"))
        if not l0_late:
            emit_l0(i)

    # ---------------- reads needed early ----------------
    if folded:
        ones_src = p.dram_read(c, b_path(cfg, 0), 0, 1, 0, M, comment="any M finite values")
    if csm2:
        src10 = p.dram_read(c, b_path(cfg, 0), 0, 1, 0, 10, comment="any 10 finite values")
    bias = {0: p.dram_read(c, b_path(cfg, 0), 0, 1, n0a, n0b)}
    if tailsplit:
        bias_t = p.dram_read(c, b_path(cfg, L - 2), 0, 1, ht if helper else 0, Nt if helper else ht)

    # ---------------- later biases / folded weights (read + TMU build) ----------------
    aug, fetched = {}, set()

    def read_layer(n):
        if helper or n in fetched or n >= L:
            return
        fetched.add(n)
        K, N = dims[n], dims[n + 1]
        bias[n] = p.dram_read(c, b_path(cfg, n), 0, 1, 0, N)
        if n in folded:
            last = n == fold[1]
            bias[("w", n)] = p.dram_read(c, w_path(cfg, n), 0, K, 0, N, pad=None if last else N + 1,
                                         comment=f"L{n} weight for folding")

    def build_aug(n):
        if n not in folded or n in aug:
            return
        bn = bias[n] if n == fold[1] else \
            p.tmu(c, "concat", [(bias[n], 1), (ones1, 0)], 1, size=[0, 2])[0]
        aug[n] = p.tmu(c, "concat", [(bias[("w", n)], 1), (bn, 1)], 1, size=[0, 2],
                       comment=f"A{n} = [W{n};b{n}]")[0]

    def prefetch(n):
        read_layer(n)
        build_aug(n)

    if upfront:
        for n in range(1, L):
            read_layer(n)
    if l0_late:
        for i in range(len(chunks)):
            emit_l0(i)

    # ---------------- constants (Vector/TMU, off the critical path) ----------------
    if folded:
        # exact 1.0 from any finite values: x - x = 0, sig(0) = 0.5, 0.5 + 0.5 = 1
        z0 = p.vec(c, "SUB", M, ones_src, ones_src, 0, 1, comment="zeros[M]")
        half = p.vec(c, "SIG", M, z0, 0, 1, 0, comment="0.5")
        onesM = p.vec(c, "ADD", M, half, half, 0, 1, comment="ones[M]")
        ones1 = onesM if M == 1 else p.tmu(c, "split", [(onesM, 0)], M, size=[0, M])[0]
        onesMc = p.tmu(c, "view", [(onesM, 0)], 1, size=[M, 1])[0]
    if csm2:
        zeros10 = p.vec(c, "SUB", 10, src10, src10, 0, 1, comment="zeros[10] = x - x")
        half10 = p.vec(c, "SIG", 10, zeros10, 0, 0, 0, comment="0.5")
        ones10 = p.vec(c, "ADD", 10, half10, half10, 0, 1, comment="ones[10]")
        ten = p.vec(c, "ADD_REDUCE", 0, ones10, 0, 1, 0, all_=1, comment="10.0")
        tens10 = p.tmu(c, "view", [(ten, 1)], 1, size=[10], comment="tens[10]")[0]
    if upfront:
        for n in sorted(folded):
            build_aug(n)

    # ---------------- layer 0: combine the K chunks ----------------
    Nh = n0b - n0a
    n = 1
    if hs:
        bw = N0 // hs
        if len(parts) > 1:
            acc = p.vec(c, "BIAS_ADD", N0, parts[0], bias[0], 1, 1)
            for part in parts[1:-1]:
                acc = p.vec(c, "ADD", N0, acc, part, 1, 1)
            accs = p.tmu(c, "split", [(acc, 1)], hs, size=[1, hs], comment="partial sums by column block")
            xb = [p.vec(c, "RELU", M * bw, p.vec(c, "ADD", bw, accs[j], parts[-1][j], 1, 1), 0, 1, 0)
                  for j in range(hs)]
        else:
            bb = p.tmu(c, "split", [(bias[0], 1)], hs, size=[0, hs])
            xb = [p.vec(c, "RELU", M * bw, p.vec(c, "BIAS_ADD", bw, parts[-1][j], bb[j], 1, 1), 0, 1, 0)
                  for j in range(hs)]
        for k in range(1, 1 + la):
            prefetch(k)
        prefetch(1)
        N1 = dims[2]
        l1 = [p.array(c, w_path(cfg, 1), a, b, 0, N1, xb[j], 1, stride=N1, comment=f"L1 K {a}:{b}")
              for j, (a, b) in enumerate(blk)]
        x = p.vec(c, "BIAS_ADD", N1, l1[0], bias[1], 1, 1)
        for part in l1[1:]:
            x = p.vec(c, "ADD", N1, x, part, 1, 1)
        x = p.vec(c, "RELU", M * N1, x, 0, 1, 0)
        n = 2
    else:
        acc = p.vec(c, "BIAS_ADD", Nh, parts[0], bias[0], 1, 1)
        for part in parts[1:]:
            acc = p.vec(c, "ADD", Nh, acc, part, 1, 1)
        x = p.vec(c, "RELU", M * Nh, acc, 0, 1, 0)
        for k in range(1, 1 + la):
            prefetch(k)

    if grp:
        N1 = dims[2]
        x = p.array(c, w_path(cfg, 1), n0a, n0b, 0, N1, x, 1, stride=N1, comment=f"L1 K {n0a}:{n0b} (partial)")
        if helper:
            p.send(c, x, [grp["root"]], free=1, pkt=grp["pkts"][q - 1])
            if tailsplit:
                Kt, Nf = dims[L - 2], dims[L]
                xr = p.recv(c, grp["tail_x"], [M, Kt])
                b = p.array(c, w_path(cfg, L - 2), 0, Kt, ht, Nt, xr, 1, stride=Nt,
                            comment=f"L{L-2} cols {ht}:{Nt}")
                b = p.vec(c, "BIAS_ADD", Nt - ht, b, bias_t, 1, 1)
                b = p.vec(c, "RELU", M * (Nt - ht), b, 0, 1, 0)
                fb = p.array(c, w_path(cfg, L - 1), ht, Nt, 0, Nf, b, 1, stride=Nf,
                             comment=f"L{L-1} K {ht}:{Nt}")
                p.send(c, fb, [grp["root"]], free=1, pkt=grp["tail_back"])
            return
        prefetch(1 + la)
        x = p.vec(c, "BIAS_ADD", N1, x, bias[1], 1, 1)
        for pk in grp["pkts"]:
            r = p.recv(c, pk, [M, N1])
            x = p.vec(c, "ADD", N1, x, r, 1, 1)
        if L > 2:
            x = p.vec(c, "RELU", M * N1, x, 0, 1, 0)
        n = 2

    # ---------------- layers n .. L-1 ----------------
    while n < L:
        prefetch(n)                 # no-op unless the lookahead missed it
        prefetch(n + la)
        K, N = dims[n], dims[n + 1]
        Nf = dims[L]
        if tailsplit and n == L - 2:
            prefetch(L - 1)
        if tailsplit and n == L - 2:
            hp = [i for i in grp["members"] if i != c][0]
            p.send(c, x, [hp], free=0, pkt=grp["tail_x"])
            a = p.array(c, w_path(cfg, n), 0, K, 0, ht, x, 0, stride=N, comment=f"L{n} cols 0:{ht}")
            a = p.vec(c, "BIAS_ADD", ht, a, bias_t, 1, 1)
            a = p.vec(c, "RELU", M * ht, a, 0, 1, 0)
            fa = p.array(c, w_path(cfg, L - 1), 0, ht, 0, Nf, a, 1, stride=Nf, comment=f"L{L-1} K 0:{ht}")
            fa = p.vec(c, "BIAS_ADD", Nf, fa, bias[L - 1], 1, 1)
            r = p.recv(c, grp["tail_back"], [M, Nf])
            x = p.vec(c, "ADD", Nf, fa, r, 1, 1)
            break
        if n in csplit:
            # two column halves of layer n, then layer n+1 as two K halves
            prefetch(n + 1)
            h = N // 2
            N2 = dims[n + 2]
            a = p.array(c, w_path(cfg, n), 0, K, 0, h, x, 0, stride=N, comment=f"L{n} cols 0:{h}")
            b = p.array(c, w_path(cfg, n), 0, K, h, N, x, 1, stride=N, comment=f"L{n} cols {h}:{N}")
            bh = p.tmu(c, "split", [(bias[n], 1)], 2, size=[0, 2])
            a = p.vec(c, "BIAS_ADD", h, a, bh[0], 1, 1)
            a = p.vec(c, "RELU", M * h, a, 0, 1, 0)
            b = p.vec(c, "BIAS_ADD", N - h, b, bh[1], 1, 1)
            b = p.vec(c, "RELU", M * (N - h), b, 0, 1, 0)
            fa = p.array(c, w_path(cfg, n + 1), 0, h, 0, N2, a, 1, stride=N2, comment=f"L{n+1} K 0:{h}")
            fb = p.array(c, w_path(cfg, n + 1), h, N, 0, N2, b, 1, stride=N2, comment=f"L{n+1} K {h}:{N}")
            fa = p.vec(c, "BIAS_ADD", N2, fa, bias[n + 1], 1, 1)
            x = p.vec(c, "ADD", N2, fa, fb, 1, 1)
            if n + 1 < L - 1:
                x = p.vec(c, "RELU", M * N2, x, 0, 1, 0)
            n += 2
            continue
        if n in folded:
            if n == fold[0]:
                x = p.tmu(c, "concat", [(x, 1), (onesMc, 0)], 1, size=[1, 2], comment="append ones column")[0]
            Np = N if n == fold[1] else N + 1
            x = p.array(c, w_path(cfg, n), 0, K + 1, 0, Np, x, 1, wsrc=(aug[n], 1), comment=f"L{n} folded")
            if n < L - 1:
                x = p.vec(c, "RELU", M * Np, x, 0, 1, 0)
        else:
            x = p.array(c, w_path(cfg, n), 0, K, 0, N, x, 1, comment=f"L{n}")
            x = p.vec(c, "BIAS_ADD", N, x, bias[n], 1, 1)
            if n < L - 1:
                x = p.vec(c, "RELU", M * N, x, 0, 1, 0)
        n += 1

    # ---------------- softmax and output ----------------
    if csm2:
        zc = p.tmu(c, "view", [(x, 0)], 1, size=[10, 1])[0]
        X = p.tmu(c, "view", [(zc, 1)], 1, size=[10, 10], comment="X[i,j] = z_i")[0]
        nz = p.vec(c, "SUB", 10, zeros10, x, 1, 0, comment="-z")
        d = p.vec(c, "BIAS_ADD", 10, X, nz, 1, 1, comment="d[i,j] = z_i - z_j")
        sg = p.vec(c, "SIG", 100, d, 0, 1, 0)
        r = p.vec(c, "RECIP", 100, sg, 0, 1, 0, comment="1 + exp(z_j - z_i)")
        S = p.vec(c, "ADD_REDUCE", 1, r, 0, 1, 0, comment="10 + sum_j exp(z_j - z_i)")
        t = p.vec(c, "SUB", 10, S, tens10, 1, 1, comment="1 / p_i")
        y = p.vec(c, "RECIP", 10, t, 0, 1, 0, comment="softmax")
    else:
        y = p.vec(c, "SOFTMAX", 10, x, 0, 1, 0)
    p.dram_write(c, outp, r0, r1, 0, 10, y, 1)


def build(cfg, B, M, W, H, mac, hbm, noc, opts=None, Q=1):
    """B/M groups of Q cores; group g = cores g*Q .. g*Q+Q-1 (row-major, so keep W % Q == 0)."""
    opts = dict(opts or {})
    G = B // M
    assert G * M == B and W * H == G * Q
    p = Prog(W, H, mac, hbm, noc)
    for g in range(G):
        if Q == 1:
            build_core(p, g, cfg, B, g * M, (g + 1) * M, opts)
            continue
        root = g * Q
        pkts = [p.new_pkt() for _ in range(Q - 1)]
        extra = {}
        if opts.get("tailsplit"):
            assert Q == 2
            extra = dict(tail_x=p.new_pkt(), tail_back=p.new_pkt())
        for q in range(Q):
            build_core(p, root + q, cfg, B, g * M, (g + 1) * M, opts,
                       grp=dict(q=q, Q=Q, root=root, pkts=pkts, members=list(range(root, root + Q)), **extra))
    return p
