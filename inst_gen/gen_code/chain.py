"""Single-core MLP chain for M images (the data-parallel building block).

Every core of a case runs this program on its own M images; cores never communicate.
Options (opts dict):
  l0_fracs    cumulative K fractions where layer 0 is cut into chunks, so the matmul on the
              first chunk starts while the rest of the input is still loading
  fold        (f, g): layers f..g take their bias from an augmented weight [W; b] in the cache
              (input carries a ones column), which removes their BIAS_ADD
  csm         custom softmax (needs fold to reach the last layer): the last matmul produces all
              pairwise logit differences z_i - z_j, then p_i = 1 / (sum_j 1/sig(z_i - z_j) - 10)
  colsplit    split the second-to-last layer's matmul into two column halves so that the
              bias+ReLU of the first half overlaps the matmul of the second half
  bias_early  load biases / folded weights right after the first input chunk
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
    """grp = dict(q, Q, root, pkts): model-parallel group of Q cores.  Core q computes layer-0
    columns [q*N0/Q, (q+1)*N0/Q) and the matching K-slice of layer 1; helpers (q > 0) send their
    layer-1 partial sums to the root, which adds them and runs the rest of the network."""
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
    folded = set(range(fold[0], fold[1] + 1)) if fold else set()
    if fold:
        assert 1 <= fold[0] <= fold[1] <= L - 1
        assert not grp or fold[0] >= 2
    if helper:
        fold, folded = None, set()
    csm = bool(opts.get("csm"))
    if csm:
        assert fold and fold[1] == L - 1
    colsplit = bool(opts.get("colsplit")) and (L - 2) not in folded and (L - 1) not in folded and L >= 3
    need_ones = bool(folded)
    csm = csm and not helper
    colsplit = colsplit and not helper

    # ---------------- DMA prologue (program order = DMA order) ----------------
    xs = [p.dram_read(c, inp, r0, r1, chunks[0][0], chunks[0][1], stride=784,
                      comment=f"x[{r0}:{r1}, {chunks[0][0]}:{chunks[0][1]}]")]
    if need_ones:
        ones_src = p.dram_read(c, b_path(cfg, 0), 0, 1, 0, M, comment="any M finite values")

    def rest_inputs():
        for (k0, k1) in chunks[1:]:
            xs.append(p.dram_read(c, inp, r0, r1, k0, k1, stride=784, comment=f"x[{r0}:{r1}, {k0}:{k1}]"))

    if not opts.get("bias_early"):
        rest_inputs()
    bias = {0: p.dram_read(c, b_path(cfg, 0), 0, 1, n0a, n0b)}
    if not helper:
        for n in range(1, L):
            bias[n] = p.dram_read(c, b_path(cfg, n), 0, 1, 0, dims[n + 1])
    wfold = {}
    for n in sorted(folded):
        K, N = dims[n], dims[n + 1]
        last = (n == fold[1])
        wfold[n] = p.dram_read(c, w_path(cfg, n), 0, K, 0, N, pad=None if last else N + 1,
                               comment=f"L{n} weight for folding")
    if opts.get("bias_early"):
        rest_inputs()

    # ---------------- constants / augmented weights (Vector+TMU, off the critical path) ----------------
    aug = {}
    if need_ones:
        # exact 1.0 from any finite values: x - x = 0, sig(0) = 0.5, 0.5 + 0.5 = 1
        z0 = p.vec(c, "SUB", M, ones_src, ones_src, 0, 1, comment="zeros[M]")
        half = p.vec(c, "SIG", M, z0, 0, 1, 0, comment="0.5")
        onesM = p.vec(c, "ADD", M, half, half, 0, 1, comment="ones[M]")
        ones1 = onesM if M == 1 else p.tmu(c, "split", [(onesM, 0)], M, size=[0, M])[0]
        onesMc = p.tmu(c, "view", [(onesM, 0)], 1, size=[M, 1])[0]
        for n in sorted(folded):
            if n == fold[1]:
                bn = bias[n]
            else:
                bn = p.tmu(c, "concat", [(bias[n], 1), (ones1, 0)], 1, size=[0, 2])[0]
            aug[n] = p.tmu(c, "concat", [(wfold[n], 1), (bn, 1)], 1, size=[0, 2],
                           comment=f"A{n} = [W{n};b{n}]")[0]
    if csm:
        K = dims[L - 1]
        A = aug[L - 1]                      # [(K+1)*10] = [W; b]
        t1 = p.tmu(c, "view", [(A, 0)], 1, size=[K + 1, 10, 1])[0]
        t1 = p.tmu(c, "view", [(t1, 1)], 1, size=[K + 1, 10, 10])[0]      # [k,i,j] = A[k,i]
        t2 = p.tmu(c, "view", [(A, 1)], 1, size=[K + 1, 1, 10])[0]
        t2 = p.tmu(c, "view", [(t2, 1)], 1, size=[K + 1, 10, 10])[0]      # [k,i,j] = A[k,j]
        aug[L - 1] = p.vec(c, "SUB", 100, t1, t2, 1, 1, comment="W_D[k,(i,j)] = A[k,i]-A[k,j]")
        o10 = p.tmu(c, "view", [(ones1, 0)], 1, size=[10])[0]
        ten = p.vec(c, "ADD_REDUCE", 0, o10, 0, 1, 0, all_=1, comment="10.0")
        tens = p.tmu(c, "view", [(ten, 1)], 1, size=[M, 10])[0]

    # ---------------- layer 0: K-chunked ----------------
    parts = []
    for i, (k0, k1) in enumerate(chunks):
        parts.append(p.array(c, w_path(cfg, 0), k0, k1, n0a, n0b, xs[i], 1, stride=N0,
                             comment=f"L0 K {k0}:{k1} N {n0a}:{n0b}"))
    Nh = n0b - n0a
    acc = p.vec(c, "BIAS_ADD", Nh, parts[0], bias[0], 1, 1)
    for part in parts[1:]:
        acc = p.vec(c, "ADD", Nh, acc, part, 1, 1)
    x = p.vec(c, "RELU", M * Nh, acc, 0, 1, 0)
    n = 1
    if grp:
        N1 = dims[2]
        x = p.array(c, w_path(cfg, 1), n0a, n0b, 0, N1, x, 1, stride=N1, comment=f"L1 K {n0a}:{n0b} (partial)")
        if helper:
            p.send(c, x, [grp["root"]], free=1, pkt=grp["pkts"][q - 1])
            return
        x = p.vec(c, "BIAS_ADD", N1, x, bias[1], 1, 1)
        for pk in grp["pkts"]:
            r = p.recv(c, pk, [M, N1])
            x = p.vec(c, "ADD", N1, x, r, 1, 1)
        if L > 2:
            x = p.vec(c, "RELU", M * N1, x, 0, 1, 0)
        n = 2

    # ---------------- layers 1..L-1 ----------------
    while n < L:
        K, N = dims[n], dims[n + 1]
        if colsplit and n == L - 2:
            # two column halves of layer L-2, then layer L-1 as two K halves
            h = N // 2
            Nf = dims[L]
            a = p.array(c, w_path(cfg, n), 0, K, 0, h, x, 0, stride=N, comment=f"L{n} cols 0:{h}")
            b = p.array(c, w_path(cfg, n), 0, K, h, N, x, 1, stride=N, comment=f"L{n} cols {h}:{N}")
            # bias halves come from the full bias via split
            bh = p.tmu(c, "split", [(bias[n], 1)], 2, size=[0, 2])
            a = p.vec(c, "BIAS_ADD", h, a, bh[0], 1, 1)
            a = p.vec(c, "RELU", M * h, a, 0, 1, 0)
            b = p.vec(c, "BIAS_ADD", N - h, b, bh[1], 1, 1)
            b = p.vec(c, "RELU", M * (N - h), b, 0, 1, 0)
            fa = p.array(c, w_path(cfg, L - 1), 0, h, 0, Nf, a, 1, stride=Nf, comment=f"L{L-1} K 0:{h}")
            fb = p.array(c, w_path(cfg, L - 1), h, N, 0, Nf, b, 1, stride=Nf, comment=f"L{L-1} K {h}:{N}")
            fa = p.vec(c, "BIAS_ADD", Nf, fa, bias[L - 1], 1, 1)
            x = p.vec(c, "ADD", Nf, fa, fb, 1, 1)
            n = L
            break
        if n in folded:
            if n == fold[0]:
                x = p.tmu(c, "concat", [(x, 1), (onesMc, 0)], 1, size=[1, 2], comment="append ones column")[0]
            if csm and n == L - 1:
                x = p.array(c, w_path(cfg, n), 0, K + 1, 0, 100, x, 1, wsrc=(aug[n], 1),
                            comment="-E[:, i*10+j] = z_i - z_j")
                break
            Np = N if n == fold[1] else N + 1
            x = p.array(c, w_path(cfg, n), 0, K + 1, 0, Np, x, 1, wsrc=(aug[n], 1), comment=f"L{n} folded")
            if n < L - 1:
                x = p.vec(c, "RELU", M * Np, x, 0, 1, 0)
            n += 1
            continue
        x = p.array(c, w_path(cfg, n), 0, K, 0, N, x, 1, comment=f"L{n}")
        x = p.vec(c, "BIAS_ADD", N, x, bias[n], 1, 1)
        if n < L - 1:
            x = p.vec(c, "RELU", M * N, x, 0, 1, 0)
        n += 1

    if csm:
        s = p.vec(c, "SIG", 100 * M, x, 0, 1, 0, comment="sig(z_i - z_j)")
        r = p.vec(c, "RECIP", 100 * M, s, 0, 1, 0, comment="1 + exp(z_j - z_i)")
        v = p.tmu(c, "view", [(r, 1)], 1, size=[M, 10, 10])[0]
        S = p.vec(c, "ADD_REDUCE", 2, v, 0, 1, 0, comment="10 + sum_j exp(z_j - z_i)")
        t = p.vec(c, "SUB", 10, S, tens, 1, 1)
        y = p.vec(c, "RECIP", 10 * M, t, 0, 1, 0, comment="softmax")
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
        for q in range(Q):
            build_core(p, root + q, cfg, B, g * M, (g + 1) * M, opts,
                       grp=dict(q=q, Q=Q, root=root, pkts=pkts))
    return p
