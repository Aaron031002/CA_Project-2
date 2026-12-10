"""The program of one core (or one 2-core group) running the whole MLP on M images.

Groups never talk to each other; a case with batch B has B/M groups.

Options (opts dict):
  l0_fracs    cumulative K fractions where layer 0 is cut into chunks, so the matmul on the
              first chunk starts while the rest of the input is still loading
  fold        (f, g): layers f..g take their bias from an augmented weight [W; b] in the cache
              (the activation carries a ones column), which removes their BIAS_ADD
  csm = 2     pairwise softmax for one image (M = 1): broadcast the 10 logits into a 10x10 matrix
              d_ij = z_i - z_j (TMU view + BIAS_ADD of -z), then p_i = 1 / (sum_j 1/sig(d_ij) - 10).
              RECIP gets sig + 1e-36 (pairwise_consts), so it never sees 0 and every value stays
              finite; accurate for any logit size (a huge gap gives a sum near 1e36 and p ~ 1e-36;
              every summand is >= 1, so no NaN and no cancellation), no maximum needed, and faster
              than SOFTMAX's fixed cost
  csm = 3/4   csm 2 with the 10x10 sums on the Array (ones . R, R = 1/sig(E) taken from the cache
              with wsrc) instead of ADD_REDUCE; the last layer also yields -z beside z.  csm 4 adds
              a row E = z + 1e32 (SIG = 1, so R = 1; weight -10), so the Array returns 1/p
              directly and the SUB of 10 disappears
  nfold       (csm 4, last layer folded) negate the folded last-layer weights [W; b] off the
              critical path, so the Array yields -z and z = 0 - (-z) runs beside the TMU broadcast
  sym         (2-core groups, own builder build_core_sym) both cores run the chain; per-layer
              modes C (column halves), R (K halves + partial-sum exchange) and F (redundant)
  gx          (sym) exchange the two halves of the layer-0 activation, layer 1 = C, layer 2 = R
  symcs       (sym) list of n: layer n = C and layer n+1 = R
  ssplit      (sym, csm 4) both cores run to the end and each computes / writes 5 of the 10
              softmax outputs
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
  cs          {layer: C} (Q = 1): switches layers >= 1 to the K-part engine run_parts; the last
              K-part of the layer is split into C equal column blocks, which become the K-parts
              of the next layer (e.g. cs {1: 2} with l0split 2: layer 1's second K half is
              computed as two 64-column ops and layer 2 as two K halves).  csplit/colsplit
              layers count as C = 2 in this engine
  cols        {layer: [widths]} (with cs): explicit, possibly uneven column blocks (bias slices
              are read from DRAM)
  csall       {layer: "k" | "c"} (with cs): EVERY K-part of the layer is split into the column
              blocks (no TMU split of a full-width partial sum); "k" = part-major op order,
              "c" = block-major
  pad1        (with cs and fold) layer fold[0]-1 takes [W | 0] from the cache and adds the bias
              [b | 1], so its output already carries the ones column (no concat before the fold)
  os          list of folded layers computed with df OS (cheaper than WS when K+1 <= 3)
  onesw       like pad1, for the plain (non-cs) chain: layer fold[0]-1 multiplies by [W | 0]
              (DMA read with pad N+1, wsrc cache) and adds the bias [b, 1], so its ReLU output
              already carries the ones column that the first folded layer needs
  bb          bias adds on the critical path become ADD(broadcast bias, x): the bias (TMU view
              [M, N]) is the first operand, read before x exists, so only x's read is on the
              path (BIAS_ADD reads x first, then the bias)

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


def run_parts(p, c, cfg, dims, L, M, n, parts, csd, folded, fold, bias, aug, prefetch, la, opts, onesMc, pad1=False,
              add_bias=None):
    """Layers n..L-1 where an activation may come as several K-parts [(k0, k1, id)] (column
    blocks of the previous layer's output).  Layer m with input parts P is cut into column blocks
    (cs[m] equal blocks, or the widths cols[m]):
      default: one Array op per part over all N, except the LAST part, whose op is split into
               the column blocks; the partials are summed (BIAS_ADD on the first, ADD on the
               rest; the full-width sum is cut with a TMU split to match the blocks);
      csall[m] = "k" / "c": every part is split into the blocks ("k": part-major op order,
               "c": block-major), each block summed on its own.
    Each block is ReLU'd on its own and the blocks are the K-parts of layer m+1, so the Vector
    work of one block overlaps the Array work of the next.  Uneven blocks (cols) take their bias
    slices straight from DRAM.  Folded layers need one input part and no blocks."""
    csall = {int(k): v for k, v in opts.get("csall", {}).items()}
    if add_bias is None:
        add_bias = lambda x, b, N: p.vec(c, "BIAS_ADD", N, x, b, 1, 1)
    cols = {int(k): v for k, v in opts.get("cols", {}).items()}
    bslice = {}
    os_layers = set(opts.get("os", []))

    def bias_blocks(m, bl):
        if len(bl) == 1:
            return [bias[m]]
        if len(set(b - a for a, b in bl)) == 1 and m not in cols:
            return p.tmu(c, "split", [(bias[m], 1)], len(bl), size=[0, len(bl)])
        return [bslice[m, a] for a, b in bl]

    def blocks_of(m):
        N = dims[m + 1]
        if m in cols:
            ws = cols[m]
            assert sum(ws) == N and m < L - 1, (m, ws)
        else:
            C = csd.get(m, 1)
            assert N % C == 0 and (C == 1 or m < L - 1), (m, C)
            ws = [N // C] * C
        bl, a = [], 0
        for w in ws:
            bl.append((a, a + w))
            a += w
        return bl

    def read_slices(m):
        if m < L and m in cols and (m, 0) not in bslice:
            for a, b in blocks_of(m):
                bslice[m, a] = p.dram_read(c, b_path(cfg, m), 0, 1, a, b, comment=f"b{m}[{a}:{b}]")

    while n < L:
        prefetch(n)
        prefetch(n + la)
        read_slices(n)
        read_slices(n + 1)
        K, N = dims[n], dims[n + 1]
        last = n == L - 1
        bl = blocks_of(n)
        if n in folded:
            assert len(parts) == 1 and len(bl) == 1, ("folded layers need one input part", n)
            x = parts[0][2]
            if n == fold[0] and not pad1:
                x = p.tmu(c, "concat", [(x, 1), (onesMc, 0)], 1, size=[1, 2], comment="append ones column")[0]
            Np = N if n == fold[1] else N + 1
            if n in os_layers:
                # output-stationary: 4*ceil(M/mac)*ceil(N/mac)*K cycles, less than WS for K <= 3
                x = p.array(c, w_path(cfg, n), 0, K + 1, 0, Np, x, 1, wsrc=(aug[n], 1), df="OS",
                            comment=f"L{n} folded (OS)")
            else:
                x = p.array(c, w_path(cfg, n), 0, K + 1, 0, Np, x, 1, wsrc=(aug[n], 1), comment=f"L{n} folded")
            if last:
                return x
            x = p.vec(c, "RELU", M * Np, x, 0, 1, 0)
            parts = [(0, Np, x)]
            n += 1
            continue
        if pad1 and n == fold[0] - 1:
            # [W | 0] from the cache and bias [b | 1]: the output carries the ones column
            assert len(parts) == 1 and len(bl) == 1, ("pad1 layer needs one input part", n)
            x = p.array(c, w_path(cfg, n), 0, K, 0, N + 1, parts[0][2], 1, wsrc=(aug[n], 1), comment=f"L{n} [W|0]")
            x = add_bias(x, bias[("b1", n)], N + 1)
            x = p.vec(c, "RELU", M * (N + 1), x, 0, 1, 0)
            parts = [(0, N + 1, x)]
            n += 1
            continue
        if len(bl) > 1:
            prefetch(n + 1)
        C = len(bl)
        if len(parts) > 1 and C > 1 and n in csall:
            P = len(parts)
            order = [(i, j) for i in range(P) for j in range(C)] if csall[n] == "k" else \
                    [(i, j) for j in range(C) for i in range(P)]
            ops = {}
            for (i, j) in order:
                k0, k1, xi = parts[i]
                a, b = bl[j]
                ops[i, j] = p.array(c, w_path(cfg, n), k0, k1, a, b, xi, int(j == C - 1 if csall[n] == "k" else
                                                                             (i, j) == max(o for o in order if o[0] == i)),
                                    stride=N, comment=f"L{n} K {k0}:{k1} N {a}:{b}")
            bh = bias_blocks(n, bl)
            accs, cnt, outs = {}, {j: 0 for j in range(C)}, [None] * C
            for (i, j) in order:
                if cnt[j] == 0:
                    accs[j] = add_bias(ops[i, j], bh[j], bl[j][1] - bl[j][0])
                else:
                    accs[j] = p.vec(c, "ADD", bl[j][1] - bl[j][0], accs[j], ops[i, j], 1, 1)
                cnt[j] += 1
                if cnt[j] == P:
                    outs[j] = p.vec(c, "RELU", M * (bl[j][1] - bl[j][0]), accs[j], 0, 1, 0)
            parts = [(bl[j][0], bl[j][1], outs[j]) for j in range(C)]
            n += 1
            continue
        full = [p.array(c, w_path(cfg, n), k0, k1, 0, N, xi, 1, stride=N, comment=f"L{n} K {k0}:{k1}")
                for (k0, k1, xi) in parts[:-1]]
        k0, k1, xi = parts[-1]
        lastp = [p.array(c, w_path(cfg, n), k0, k1, a, b, xi, int(j == C - 1), stride=N,
                         comment=f"L{n} K {k0}:{k1} N {a}:{b}") for j, (a, b) in enumerate(bl)]
        if not full:
            bh = bias_blocks(n, bl)
            comb = lambda j: add_bias(lastp[j], bh[j], bl[j][1] - bl[j][0])
        else:
            assert C == 1 or n not in cols, "uneven blocks after several parts need csall"
            acc = add_bias(full[0], bias[n], N)
            for o in full[1:]:
                acc = p.vec(c, "ADD", N, acc, o, 1, 1)
            accs = [acc] if C == 1 else p.tmu(c, "split", [(acc, 1)], C, size=[1, C], comment="partial sums by column block")
            comb = lambda j: p.vec(c, "ADD", bl[j][1] - bl[j][0], accs[j], lastp[j], 1, 1)
        if last:
            return comb(0)
        outs = [p.vec(c, "RELU", M * (b - a), comb(j), 0, 1, 0) for j, (a, b) in enumerate(bl)]
        parts = [(bl[j][0], bl[j][1], outs[j]) for j in range(C)]
        n += 1
    raise AssertionError("unreachable")


def pairwise_consts(p, c, ten, rows, cols):
    """Constants of the pairwise softmax, all finite: big = 1e32 (SIG(z + big) = 1 exactly for any
    realistic logit z) and an eps = 1e-36 matrix [rows, cols] that is added to SIG's output before
    RECIP.  SIG underflows to 0 (or a denormal) below about -88, so without eps RECIP could see 0;
    with it RECIP's input is >= 1e-36, its output <= 1e36, and the column sums stay finite.  eps
    changes a term 1 + exp(d) by a relative 1e-36 / sig(-d), i.e. at most 1e-6 while p_n > 1e-30."""
    pw = [ten]
    for _ in range(5):
        pw.append(p.vec(c, "MUL", 1, pw[-1], pw[-1], 0, 0))              # 10^2 .. 10^32
    e36 = p.vec(c, "MUL", 1, pw[5], pw[2], 0, 0, comment="1e36")
    eps = p.vec(c, "RECIP", 1, e36, 0, 1, 0, comment="1e-36")
    bigv = p.tmu(c, "view", [(pw[5], 0)], 1, size=[1, 1], comment="1e32")[0]
    epsm = p.tmu(c, "view", [(eps, 1)], 1, size=[rows, cols], comment="eps matrix")[0]
    return bigv, epsm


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
    assert csm in (0, 2, 3, 4)
    csm2 = csm in (2, 3, 4) and not helper
    csmA = csm in (3, 4) and not helper       # column sums of the pairwise matrix on the Array
    nfold = bool(opts.get("nfold")) and csm == 4 and not helper and fold is not None and fold[1] == L - 1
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
    # cs: general column/K-part engine for layers >= 1 (see run_parts)
    cs_mode = "cs" in opts and not grp
    csd = {int(k): int(v) for k, v in opts.get("cs", {}).items()}
    pad1 = bool(opts.get("pad1")) and cs_mode and bool(fold) and fold[0] >= 2
    if cs_mode:
        for k_ in csplit:
            csd.setdefault(k_, 2)
    # onesw (plain chain) / pad1 (cs engine): layer f1 = fold[0]-1 takes [W | 0] from the cache
    # and the bias [b, 1], so its output already carries the ones column
    onesw = bool(opts.get("onesw")) and bool(fold) and not cs_mode
    f1 = fold[0] - 1 if (onesw or pad1) else None
    if onesw:
        assert f1 >= (2 if (hs or grp) else 1) and f1 not in csplit and f1 - 1 not in csplit
    bias_bcast = bool(opts.get("bb"))

    def add_bias(x, b, N):
        """x + b on [M, N]; with bb: ADD of a TMU-broadcast bias (first operand, read while x is
        still being computed) and x"""
        if not bias_bcast:
            return p.vec(c, "BIAS_ADD", N, x, b, 1, 1)
        bv = p.tmu(c, "view", [(b, 1)], 1, size=[M, N], comment="bias broadcast")[0]
        return p.vec(c, "ADD", N, bv, x, 1, 1)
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
        if n == f1:
            bias[("w", n)] = p.dram_read(c, w_path(cfg, n), 0, K, 0, N, pad=N + 1,
                                         comment=f"L{n} weight [W | 0]")

    def build_aug(n):
        if n == f1 and n not in aug:
            aug[n] = bias[("w", n)]
            bias[("b1", n)] = p.tmu(c, "concat", [(bias[n], 1), (ones1, 0)], 1, size=[0, 2],
                                    comment=f"[b{n} | 1]")[0]
            return
        if n not in folded or n in aug:
            return
        bn = bias[n] if n == fold[1] else \
            p.tmu(c, "concat", [(bias[n], 1), (ones1, 0)], 1, size=[0, 2])[0]
        aug[n] = p.tmu(c, "concat", [(bias[("w", n)], 1), (bn, 1)], 1, size=[0, 2],
                       comment=f"A{n} = [W{n};b{n}]")[0]
        if nfold and n == L - 1:
            # negated last layer: the Array then yields -z directly (z = 0 - (-z) runs beside it)
            sz = (dims[n] + 1) * dims[n + 1]
            zA = p.vec(c, "SUB", sz, aug[n], aug[n], 0, 0, comment="zeros (W finite)")
            aug[n] = p.vec(c, "SUB", sz, zA, aug[n], 1, 1, comment=f"-A{n}")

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
        ten = p.vec(c, "ADD_REDUCE", 0, ones10, 0, int(not csmA), 0, all_=1, comment="10.0")
        if csm == 4:
            # xa = [1]*10 + [-10]
            z1 = p.vec(c, "SUB", 1, ten, ten, 0, 0, comment="0")
            m10 = p.vec(c, "SUB", 1, z1, ten, 1, 0, comment="-10")
            xa = p.tmu(c, "concat", [(ones10, 0), (m10, 1)], 1, size=[0, 2], comment="[1]*10 + [-10]")[0]
        else:
            tens10 = p.tmu(c, "view", [(ten, 1)], 1, size=[10], comment="tens[10]")[0]
        bigv, epsm = pairwise_consts(p, c, ten, 11 if csm == 4 else 10, 10)
        if csmA:
            zeros10c = p.tmu(c, "view", [(zeros10, 0)], 1, size=[10, 1], comment="zeros[10, 1]")[0]
    if upfront:
        for n in sorted(folded | ({f1} if f1 is not None else set())):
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
        if cs_mode:
            parts_in = [(a, b, xb[j]) for j, (a, b) in enumerate(blk)]
            n = 1
        l1 = [] if cs_mode else [p.array(c, w_path(cfg, 1), a, b, 0, N1, xb[j], 1, stride=N1, comment=f"L1 K {a}:{b}")
              for j, (a, b) in enumerate(blk)]
        if not cs_mode:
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
    nz = None
    if cs_mode:
        if not hs:
            parts_in = [(0, dims[n], x)]
        x = run_parts(p, c, cfg, dims, L, M, n, parts_in, csd, folded, fold, bias, aug, prefetch, la, opts,
                      onesMc if folded else None, pad1, add_bias)
        n = L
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
            if csmA:
                nb = p.vec(c, "SUB", Nf, zeros10c, bias[L - 1], 0, 0, comment="-b")
                nfa = p.vec(c, "SUB", Nf, nb, fa, 1, 0, comment="-(fa + b)")
            fa = p.vec(c, "BIAS_ADD", Nf, fa, bias[L - 1], 1, 1)
            r = p.recv(c, grp["tail_back"], [M, Nf])
            if csmA:
                nz = p.vec(c, "SUB", Nf, nfa, r, 1, 0, comment="-z")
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
            a = add_bias(a, bh[0], h)
            a = p.vec(c, "RELU", M * h, a, 0, 1, 0)
            b = add_bias(b, bh[1], N - h)
            b = p.vec(c, "RELU", M * (N - h), b, 0, 1, 0)
            fa = p.array(c, w_path(cfg, n + 1), 0, h, 0, N2, a, 1, stride=N2, comment=f"L{n+1} K 0:{h}")
            fb = p.array(c, w_path(cfg, n + 1), h, N, 0, N2, b, 1, stride=N2, comment=f"L{n+1} K {h}:{N}")
            fa = p.vec(c, "BIAS_ADD", N2, fa, bias[n + 1], 1, 1)
            x = p.vec(c, "ADD", N2, fa, fb, 1, 1)
            if n + 1 < L - 1:
                x = p.vec(c, "RELU", M * N2, x, 0, 1, 0)
            n += 2
            continue
        if n == f1:
            x = p.array(c, w_path(cfg, n), 0, K, 0, N + 1, x, 1, wsrc=(aug[n], 1), comment=f"L{n} [W|0]")
            x = add_bias(x, bias[("b1", n)], N + 1)
            x = p.vec(c, "RELU", M * (N + 1), x, 0, 1, 0)
        elif n in folded:
            if n == fold[0] and f1 is None:
                x = p.tmu(c, "concat", [(x, 1), (onesMc, 0)], 1, size=[1, 2], comment="append ones column")[0]
            Np = N if n == fold[1] else N + 1
            x = p.array(c, w_path(cfg, n), 0, K + 1, 0, Np, x, 1, wsrc=(aug[n], 1), comment=f"L{n} folded")
            if n < L - 1:
                x = p.vec(c, "RELU", M * Np, x, 0, 1, 0)
            elif nfold:
                nz = p.tmu(c, "view", [(x, 0)], 1, size=[10, 1], comment="-z as a column")[0]
                x = p.vec(c, "SUB", 10, zeros10, x, 0, 0, comment="z")
        elif csmA and n == L - 1:
            nb = p.vec(c, "SUB", N, zeros10c, bias[n], 0, 0, comment="-b")
            u = p.array(c, w_path(cfg, n), 0, K, 0, N, x, 1, comment=f"L{n}")
            nz = p.vec(c, "SUB", N, nb, u, 1, 0, comment="-z")
            x = p.vec(c, "BIAS_ADD", N, u, bias[n], 1, 1)
        else:
            x = p.array(c, w_path(cfg, n), 0, K, 0, N, x, 1, comment=f"L{n}")
            x = add_bias(x, bias[n], N)
            if n < L - 1:
                x = p.vec(c, "RELU", M * N, x, 0, 1, 0)
        n += 1

    # ---------------- softmax and output ----------------
    if csmA:
        # E[k,n] = z_n - z_k; R = 1/sig(E) = 1 + exp(z_k - z_n); S_n = sum_k R[k,n] = 10 + 1/p_n
        # (an Array op ones . R with R from the cache).  csm 4 appends a row k = 10 with E = z + 1e32
        # (R = 1) and weight -10, so the Array returns 1/p_n directly.  R is RECIP(sig + 1e-36).
        if nz is None:
            nz = p.vec(c, "SUB", 10, zeros10c, x, 0, 0, comment="-z")
        Kr = 10
        if csm == 4:
            nz = p.tmu(c, "concat", [(nz, 1), (bigv, 0)], 1, size=[0, 2], comment="[-z, 1e32]")[0]
            Kr = 11
        # nz has shape [10, 1] (the shape of zeros10c), so the concat gives [Kr, 1] directly
        Xn = p.tmu(c, "view", [(nz, 1)], 1, size=[Kr, 10], comment="Xn[k,n] = -z_k")[0]
        E = p.vec(c, "BIAS_ADD", 10, Xn, x, 1, 1, comment="E[k,n] = z_n - z_k")
        sg = p.vec(c, "SIG", Kr * 10, E, 0, 1, 0)
        sg = p.vec(c, "ADD", Kr * 10, epsm, sg, 1, 1, comment="sig + 1e-36 > 0")
        R = p.vec(c, "RECIP", Kr * 10, sg, 0, 1, 0, comment="1 + exp(z_k - z_n)")
        S = p.array(c, w_path(cfg, 0), 0, Kr, 0, 10, xa if csm == 4 else ones10, 1, wsrc=(R, 1),
                    comment="column sums")
        if csm == 3:
            S = p.vec(c, "SUB", 10, S, tens10, 1, 1, comment="1 / p_n")
        y = p.vec(c, "RECIP", 10, S, 0, 1, 0, comment="softmax")
    elif csm2:
        zc = p.tmu(c, "view", [(x, 0)], 1, size=[10, 1])[0]
        X = p.tmu(c, "view", [(zc, 1)], 1, size=[10, 10], comment="X[i,j] = z_i")[0]
        nz = p.vec(c, "SUB", 10, zeros10, x, 1, 0, comment="-z")
        d = p.vec(c, "BIAS_ADD", 10, X, nz, 1, 1, comment="d[i,j] = z_i - z_j")
        sg = p.vec(c, "SIG", 100, d, 0, 1, 0)
        sg = p.vec(c, "ADD", 100, epsm, sg, 1, 1, comment="sig + 1e-36 > 0")
        r = p.vec(c, "RECIP", 100, sg, 0, 1, 0, comment="1 + exp(z_j - z_i)")
        S = p.vec(c, "ADD_REDUCE", 1, r, 0, 1, 0, comment="10 + sum_j exp(z_j - z_i)")
        t = p.vec(c, "SUB", 10, S, tens10, 1, 1, comment="1 / p_i")
        y = p.vec(c, "RECIP", 10, t, 0, 1, 0, comment="softmax")
    else:
        y = p.vec(c, "SOFTMAX", 10, x, 0, 1, 0)
    p.dram_write(c, outp, r0, r1, 0, 10, y, 1)


def build_core_sym(p, c, cfg, B, r0, r1, opts, grp):
    """sym (2-core group): both cores run the chain; the layers are split between them by a
    per-layer mode: C = core q computes column half q (bias half + ReLU -> its half of the
    activation), R = core q computes the K half q (the partial sums are exchanged and added),
    F = both cores compute the whole layer (redundantly, so no activation has to be sent).
    Layer 0 is C (input chunks as in build_core); layer 1 is R, or with gx the halves of the
    layer-0 activation are exchanged (all-gather), layer 1 is C (as two K-half matmuls, the own
    half first) and layer 2 is R.  symcs = [n, ...] adds C/R pairs (n, n+1) later in the chain.
    After the last R layer the helper sends its partial sums to the root only and stops; every
    earlier R exchanges the partial sums both ways.  rows = n (M even; n is the last R layer):
    at layer n each core keeps the rows of its own half of the images instead (the partial sums
    are split by rows, the other core's rows are sent and its partial sums for the own rows are
    received), runs the rest of the chain on M/2 images and writes their output rows.  bb: bias
    adds are ADDs of a broadcast bias (read before the activation exists)."""
    dims = layer_dims(cfg)
    L = len(dims) - 1
    M = r1 - r0
    assert M == 1 or not opts.get("csm")
    inp, outp = in_path(B), out_path(cfg, B)
    q = grp["q"]
    assert grp["Q"] == 2
    other = grp["members"][1 - q]
    root = q == 0
    ssplit = bool(opts.get("ssplit"))       # both cores run to the end; each does half the softmax
    rows = opts.get("rows")
    full = root or ssplit or rows is not None
    bias_bcast = bool(opts.get("bb"))
    pk = grp["pk"]

    def pkt(key):
        if key not in pk:
            pk[key] = p.new_pkt()
        return pk[key]

    gx = bool(opts.get("gx"))
    mode = {0: "C"}
    if gx:
        mode[1], mode[2] = "C", "R"
    else:
        mode[1] = "R"
    for n in sorted(opts.get("symcs", [])):
        assert n > max(mode) and n + 1 <= L - 1, (n, mode)
        mode[n], mode[n + 1] = "C", "R"
    for n in range(L):
        mode.setdefault(n, "F")
    last_r = max(n for n in range(L) if mode[n] == "R")
    Mr = M                                  # images per core after the row split
    if rows is not None:
        assert rows == last_r and M % 2 == 0 and not ssplit and not opts.get("csm"), (rows, last_r)
        Mr = M // 2
    fold = opts.get("fold")
    folded = set(range(fold[0], fold[1] + 1)) if fold else set()
    assert all(mode[n] == "F" for n in folded)
    assert rows is None or all(n > rows for n in folded)
    if not full:
        folded = {n for n in folded if n < last_r}
    csm = int(opts.get("csm", 0))
    assert csm in (0, 4)
    csmA = csm == 4 and full
    assert csmA or not ssplit
    nfold = bool(opts.get("nfold")) and csmA and fold is not None and fold[1] == L - 1
    la = int(opts.get("la", 2))
    N0 = dims[1]
    n0a, n0b = q * N0 // 2, (q + 1) * N0 // 2
    chunks = kchunks(784, opts.get("l0_fracs", []), opts.get("align", p.mac))

    def half(N):
        return q * N // 2, (q + 1) * N // 2

    # ---------------- input chunks and layer-0 matmuls ----------------
    xs, parts = [], []
    for i, (k0, k1) in enumerate(chunks):
        xs.append(p.dram_read(c, inp, r0, r1, k0, k1, stride=784, comment=f"x[{r0}:{r1}, {k0}:{k1}]"))
        parts.append(p.array(c, w_path(cfg, 0), k0, k1, n0a, n0b, xs[i], 1, stride=N0,
                             comment=f"L0 K {k0}:{k1} N {n0a}:{n0b}"))

    # ---------------- reads needed early ----------------
    if folded:
        ones_src = p.dram_read(c, b_path(cfg, 0), 0, 1, 0, Mr, comment="any M finite values")
    if csmA:
        src10 = p.dram_read(c, b_path(cfg, 0), 0, 1, 0, 10, comment="any 10 finite values")
    bias = {0: p.dram_read(c, b_path(cfg, 0), 0, 1, n0a, n0b)}
    aug, fetched = {}, set()

    def needed(n):
        return n < L and (full or n <= last_r)

    def read_layer(n):
        if not needed(n) or n in fetched:
            return
        fetched.add(n)
        K, N = dims[n], dims[n + 1]
        if mode[n] == "C":
            a, b = half(N)
            bias[n] = p.dram_read(c, b_path(cfg, n), 0, 1, a, b)
        elif mode[n] == "R" and n == last_r and not full:
            pass
        else:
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
        if nfold and n == L - 1:
            # negated last layer: the Array then yields -z directly (z = 0 - (-z) runs beside it)
            sz = (dims[n] + 1) * dims[n + 1]
            zA = p.vec(c, "SUB", sz, aug[n], aug[n], 0, 0, comment="zeros (W finite)")
            aug[n] = p.vec(c, "SUB", sz, zA, aug[n], 1, 1, comment=f"-A{n}")

    def prefetch(n):
        read_layer(n)
        build_aug(n)

    # ---------------- constants ----------------
    if folded:
        z0 = p.vec(c, "SUB", Mr, ones_src, ones_src, 0, 1, comment="zeros[M]")
        hf = p.vec(c, "SIG", Mr, z0, 0, 1, 0, comment="0.5")
        onesM = p.vec(c, "ADD", Mr, hf, hf, 0, 1, comment="ones[M]")
        ones1 = onesM if Mr == 1 else p.tmu(c, "split", [(onesM, 0)], Mr, size=[0, Mr])[0]
        onesMc = p.tmu(c, "view", [(onesM, 0)], 1, size=[Mr, 1])[0]
    if csmA:
        zeros10 = p.vec(c, "SUB", 10, src10, src10, 0, 1, comment="zeros[10] = x - x")
        half10 = p.vec(c, "SIG", 10, zeros10, 0, 0, 0, comment="0.5")
        ones10 = p.vec(c, "ADD", 10, half10, half10, 0, 1, comment="ones[10]")
        ten = p.vec(c, "ADD_REDUCE", 0, ones10, 0, 0, 0, all_=1, comment="10.0")
        z1 = p.vec(c, "SUB", 1, ten, ten, 0, 0, comment="0")
        m10 = p.vec(c, "SUB", 1, z1, ten, 1, 0, comment="-10")
        xa = p.tmu(c, "concat", [(ones10, 0), (m10, 1)], 1, size=[0, 2], comment="[1]*10 + [-10]")[0]
        bigv, epsm = pairwise_consts(p, c, ten, 11, 5 if ssplit else 10)
        zeros10c = p.tmu(c, "view", [(zeros10, 0)], 1, size=[10, 1], comment="zeros[10, 1]")[0]

    # ---------------- layer 0: combine the K chunks ----------------
    acc = p.vec(c, "BIAS_ADD", n0b - n0a, parts[0], bias[0], 1, 1)
    for part in parts[1:]:
        acc = p.vec(c, "ADD", n0b - n0a, acc, part, 1, 1)
    x = p.vec(c, "RELU", M * (n0b - n0a), acc, 0, 1, 0)
    for k in range(1, 1 + la):
        prefetch(k)

    def add_b(x, b, N, rows_now, free_x=1):
        """x + b on [rows_now, N] (BIAS_ADD, or with bb an ADD of a broadcast bias)"""
        if not bias_bcast:
            return p.vec(c, "BIAS_ADD", N, x, b, free_x, 1)
        bv = p.tmu(c, "view", [(b, 1)], 1, size=[rows_now, N], comment="bias broadcast")[0]
        return p.vec(c, "ADD", N, bv, x, 1, free_x)

    # ---------------- layers 1 .. L-1 ----------------
    nz = None
    zhalf = False
    Mc = M                                  # images this core holds now
    n = 1
    while n < L:
        if not full and n > last_r:
            return
        prefetch(n)
        prefetch(n + la)
        K, N = dims[n], dims[n + 1]
        m = mode[n]
        if m == "C":
            a, b = half(N)
            if mode[n - 1] == "C":      # all-gather of the previous layer's halves (gx)
                ka, kb = half(K)
                p.send(c, x, [other], free=0, pkt=pkt(("g", n, q)))
                y = p.array(c, w_path(cfg, n), ka, kb, a, b, x, 0, stride=N, comment=f"L{n} K {ka}:{kb} N {a}:{b}")
                oa, ob = (kb, K) if q == 0 else (0, ka)
                r = p.recv(c, pkt(("g", n, 1 - q)), [M, ob - oa])
                y = add_b(y, bias[n], b - a, M)
                y2 = p.array(c, w_path(cfg, n), oa, ob, a, b, r, 1, stride=N, comment=f"L{n} K {oa}:{ob} N {a}:{b}")
                y = p.vec(c, "ADD", b - a, y, y2, 1, 1)
            else:
                y = p.array(c, w_path(cfg, n), 0, K, a, b, x, 1, stride=N, comment=f"L{n} N {a}:{b}")
                y = add_b(y, bias[n], b - a, M)
            x = p.vec(c, "RELU", M * (b - a), y, 0, 1, 0)
        elif m == "R":
            ka, kb = half(K)
            part = p.array(c, w_path(cfg, n), ka, kb, 0, N, x, 1, stride=N, comment=f"L{n} K {ka}:{kb} (partial)")
            if n == rows:
                # row split: keep the partial sums of the own images, send the other core's
                hv = p.tmu(c, "split", [(part, 1)], 2, size=[0, 2], comment="partial sums by row half")
                p.send(c, hv[1 - q], [other], free=1, pkt=pkt(("rows", n, q)))
                Mc = Mr
                xb = add_b(hv[q], bias[n], N, Mc)
                r = p.recv(c, pkt(("rows", n, 1 - q)), [Mc, N])
                x = p.vec(c, "ADD", N, xb, r, 1, 1)
                if n < L - 1:
                    x = p.vec(c, "RELU", Mc * N, x, 0, 1, 0)
                n += 1
                continue
            final = n == last_r and not ssplit
            if final and not root:
                p.send(c, part, [grp["root"]], free=1, pkt=pkt(("r", n, q)))
                return
            if not final:
                p.send(c, part, [other], free=0, pkt=pkt(("r", n, q)))
            if csmA and n == L - 1:
                nb = p.vec(c, "SUB", N, zeros10c, bias[n], 0, 0, comment="-b")
                nfa = p.vec(c, "SUB", N, nb, part, 1, 0, comment="-(part + b)")
            if csmA and n == L - 1:     # bias[n] is also read by the "-b" SUB: no TMU view may free it
                xb = p.vec(c, "BIAS_ADD", N, part, bias[n], int(final), 1)
            else:
                xb = add_b(part, bias[n], N, M, free_x=int(final))
            r = p.recv(c, pkt(("r", n, 1 - q)), [M, N])
            if csmA and n == L - 1 and ssplit:
                # z is needed only for this core's 5 columns: split before the add
                xbh = p.tmu(c, "split", [(xb, 1)], 2, size=[1, 2])[q]
                rh = p.tmu(c, "split", [(r, 0)], 2, size=[1, 2])[q]
                nz = p.vec(c, "SUB", N, nfa, r, 1, 0, comment="-z")
                x = p.vec(c, "ADD", N // 2, xbh, rh, 1, 1, comment="z half")
                zhalf = True
                n += 1
                continue
            if csmA and n == L - 1:
                nz = p.vec(c, "SUB", N, nfa, r, 1, 0, comment="-z")
            x = p.vec(c, "ADD", N, xb, r, 1, 1)
            if n < L - 1:
                x = p.vec(c, "RELU", M * N, x, 0, 1, 0)
        elif n in folded:
            if n == fold[0]:
                x = p.tmu(c, "concat", [(x, 1), (onesMc, 0)], 1, size=[1, 2], comment="append ones column")[0]
            Np = N if n == fold[1] else N + 1
            x = p.array(c, w_path(cfg, n), 0, K + 1, 0, Np, x, 1, wsrc=(aug[n], 1), comment=f"L{n} folded")
            if n < L - 1:
                x = p.vec(c, "RELU", Mc * Np, x, 0, 1, 0)
            elif nfold:
                nz = p.tmu(c, "view", [(x, 0)], 1, size=[10, 1], comment="-z as a column")[0]
                x = p.vec(c, "SUB", 10, zeros10, x, 0, 0, comment="z")
        elif csmA and n == L - 1 and ssplit:
            nb = p.vec(c, "SUB", N, zeros10c, bias[n], 0, 0, comment="-b")
            bh = p.tmu(c, "split", [(bias[n], 0)], 2, size=[0, 2])[q]
            u = p.array(c, w_path(cfg, n), 0, K, 0, N, x, 1, comment=f"L{n}")
            uh = p.tmu(c, "split", [(u, 0)], 2, size=[1, 2])[q]
            nz = p.vec(c, "SUB", N, nb, u, 1, 0, comment="-z")
            x = p.vec(c, "BIAS_ADD", N // 2, uh, bh, 1, 1, comment="z half")
            zhalf = True
        elif csmA and n == L - 1:
            nb = p.vec(c, "SUB", N, zeros10c, bias[n], 0, 0, comment="-b")
            u = p.array(c, w_path(cfg, n), 0, K, 0, N, x, 1, comment=f"L{n}")
            nz = p.vec(c, "SUB", N, nb, u, 1, 0, comment="-z")
            x = p.vec(c, "BIAS_ADD", N, u, bias[n], 1, 1)
        else:
            x = p.array(c, w_path(cfg, n), 0, K, 0, N, x, 1, comment=f"L{n}")
            x = add_b(x, bias[n], N, Mc)
            if n < L - 1:
                x = p.vec(c, "RELU", Mc * N, x, 0, 1, 0)
        n += 1

    # ---------------- softmax (root) and output ----------------
    if csmA:
        if nz is None:
            nz = p.vec(c, "SUB", 10, zeros10c, x, 0, 0, comment="-z")
        nz = p.tmu(c, "concat", [(nz, 1), (bigv, 0)], 1, size=[0, 2], comment="[-z, 1e32]")[0]
        nc = 5 if ssplit else 10
        Xn = p.tmu(c, "view", [(nz, 1)], 1, size=[11, nc], comment="Xn[k,n] = -z_k")[0]
        if ssplit and not zhalf:          # core q: columns n in [5q, 5q + 5)
            zr = p.tmu(c, "view", [(x, 1)], 1, size=[1, 10])[0]
            x = p.tmu(c, "split", [(zr, 1)], 2, size=[1, 2], comment="z halves")[q]
        E = p.vec(c, "BIAS_ADD", nc, Xn, x, 1, 1, comment="E[k,n] = z_n - z_k")
        sg = p.vec(c, "SIG", 11 * nc, E, 0, 1, 0)
        sg = p.vec(c, "ADD", 11 * nc, epsm, sg, 1, 1, comment="sig + 1e-36 > 0")
        R = p.vec(c, "RECIP", 11 * nc, sg, 0, 1, 0, comment="1 + exp(z_k - z_n)")
        S = p.array(c, w_path(cfg, 0), 0, 11, 0, nc, xa, 1, wsrc=(R, 1), comment="1 / p_n")
        y = p.vec(c, "RECIP", nc, S, 0, 1, 0, comment="softmax")
        if ssplit:
            p.dram_write(c, outp, r0, r1, 5 * q, 5 * q + 5, y, 1, stride=10)
            return
    else:
        y = p.vec(c, "SOFTMAX", 10, x, 0, 1, 0)
    if rows is not None:
        p.dram_write(c, outp, r0 + q * Mr, r0 + (q + 1) * Mr, 0, 10, y, 1)
        return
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
        if opts.get("sym"):
            assert not set(opts) & {"cs", "cols", "csall", "pad1", "os", "onesw", "l0split", "csplit",
                                    "colsplit", "tailsplit"}, "option not supported by build_core_sym"
            grp = dict(Q=Q, root=root, members=list(range(root, root + Q)), pk={})
            for q in range(Q):
                build_core_sym(p, root + q, cfg, B, g * M, (g + 1) * M, opts, dict(grp, q=q))
            continue
        pkts = [p.new_pkt() for _ in range(Q - 1)]
        extra = {}
        if opts.get("tailsplit"):
            assert Q == 2
            extra = dict(tail_x=p.new_pkt(), tail_back=p.new_pkt())
        for q in range(Q):
            build_core(p, root + q, cfg, B, g * M, (g + 1) * M, opts,
                       grp=dict(q=q, Q=Q, root=root, pkts=pkts, members=list(range(root, root + Q)), **extra))
    return p
