# FP2 instruction generator

Generates the 30 MLP cases (`inst_gen/MLP_<config>/B<batch>/`) and keeps them reproducible.

```bash
python3 inst_gen/gen_code/gen_all.py                       # write all 30 case folders
docker exec -w /workspace cafp2 python3 run_scripts/score_mlp.py   # check + metrics
bash inst_gen/gen_code/make_zip.sh <group_id>              # Group_<id>_FP2_code.zip
```

| File | Role |
|---|---|
| `prog.py` | Low-level builder: per-core instruction lists, data-id allocation, DRAM owners, writes `core_<i>_insts.txt`, `dram_map.yaml`, `acc_config.yaml` |
| `chain.py` | The program of one core (or one 2-core group) running the whole MLP on M images |
| `gen_all.py` | Builds every case from `choices.json` |
| `choices.json` | Per case: images per group `M`, group size `Q`, `mac_array`, `hbm_bytes_per_cycle`, `noc_bytes_per_cycle` (8 if absent), chain options; picked by simulation search (cycles and metric recorded) |

## Mapping

* **Batch → groups.** A case with batch B uses B/M independent groups; group g handles images
  g·M … g·M+M−1 and writes its own rows of the output. Groups never talk to each other.
  M = 1 for B ≤ 2 and M = 4 for B ≥ 4: four images per core with `mac_array` 32 balance the
  layer-0 matmul (compute 4·⌈K/32⌉·⌈N/32⌉·4) against its weight fetch (4·K·N/256 cycles) while
  sharing the fixed per-layer costs, which gives the lowest area × latency² per image. A group is
  one core, except the 2-core groups below.
* **2-core groups** (`sym`, small/large/extra_large at B1/B2). Both cores run the chain and each
  layer has a mode: C (each core computes half the columns), R (half the K rows, partial sums
  exchanged over the NoC and added) or F (both compute it). Layer 0 is C; with `gx` the halves of
  its activation are exchanged while each core starts layer 1 (also C) on its own half; layer 2
  is R; `symcs` adds a C/R pair near the end; with `ssplit` each core computes and writes 5 of
  the 10 probabilities (a strided DMA write of its own columns). Each core sends two or three
  messages per image. medium and tiny gain less than the √2 needed for twice the area.
* **2-core groups with 4 images** (`sym` + `rows`, large_mlp at B ≥ 4, `noc_bytes_per_cycle` 16).
  Layer 0 is C (each core fetches half of the 784 × 256 weights and uses them for all 4 images),
  the halves are exchanged (`gx`), layer 1 is C and layer 2 is R; with `rows = 2` the layer-2
  partial sums are split by images instead of being exchanged whole: each core sends the other
  core the rows of its 2 images, adds the rows it receives to its own, and runs layers 3–8 and
  SOFTMAX on its own 2 images, writing their output rows. Per image this is 2.4 % better than one
  core with 4 images; noc 16 pays here because the messages are 4 × 128 and 2 × 64 values.
* **Layer 0 K-chunking** (`l0_fracs`, `align`). The input is read in two column chunks; the matmul
  on the first chunk starts while the second is still loading, and partial sums are added.
* **Column blocks** (B ≥ 4). `l0split` issues the matmul on the last input chunk as two column
  blocks and layer 1 as the matching row blocks; the K-part engine (`cs`, `cols`, `csall`) carries
  such blocks further (layer 1's second half as two blocks, extra_large's layers 14/15 as
  64 + 64 and 160 + 96 columns), so each block's add + ReLU overlaps the next block's matmul.
  `csplit`/`colsplit` split one layer into column halves the same way.
* **Bias folding** (`fold`). For a run of small layers the cached weight is `[W; b]` (built with
  TMU concat while earlier layers run) and the activation carries a ones column, so BIAS_ADD
  disappears. The layer before the run multiplies by `[W | 0]` and adds `[b, 1]` (`onesw` /
  `pad1`), so its output already carries the ones column. The ones come from exact arithmetic:
  x − x = 0, sig(0) = 0.5, 0.5 + 0.5 = 1. Folded layers with K + 1 ≤ 3 use the OS dataflow (`os`).
* **Early bias broadcast** (`bb`). Remaining bias adds are `ADD(broadcast bias, x)` with the bias
  broadcast (TMU view) prepared early: the Vector unit reads its first operand before the second
  exists, so only the activation's read stays on the critical path.
* **Pairwise softmax** (`csm = 4`, every case with one image per group). The logits z and −z are
  broadcast into an 11 × 10 matrix (an extra row with −z_k = 1e32), BIAS_ADD gives
  E[k,n] = z_n − z_k, SIG then RECIP(SIG + 1e-36) give 1 + exp(z_k − z_n) (exactly 1 in the extra
  row), one Array op multiplies [1, …, 1, −10] by that matrix to get 1/p_n, and RECIP gives p_n.
  No maximum is needed and every logit size works. SIG underflows to 0 below about −88, so the
  1e-36 keeps RECIP's input ≥ 1e-36: every value stays finite (no 0 into RECIP, no inf, no NaN),
  and the error it adds is at most 1e-6 (relative) for any p_n > 1e-30. It costs one Vector ADD
  (about 30 cycles) and is still about 100 cycles faster than SOFTMAX. With `nfold` the folded
  last-layer weights are negated in the prologue so the last matmul yields −z directly. With
  four images it would work on 440 values, so B ≥ 4 uses SOFTMAX (flat 313 cycles).
* **Instruction order** (`la`, `upfront`, `l0_late`). Each core dispatches in program order and
  stalls when a unit's 8-entry queue is full, and its DRAM serves one request at a time. Input
  chunks and layer-0 matmuls come first; later biases and folded weights are read a few layers
  ahead inside the chain.

All 30 cases pass `score_mlp.py` with the same latency on all three inputs. They were also run
on 7 more inputs each (the provided images, uniform random, binary, sparse, half ones/zeros, and
gradient-ascent inputs that drive the logits far apart): all pass with unchanged latency, both on
the provided simulator build and on a copy built with its `assert`s enabled (the default Release
build compiles them out), so no program relies on a disabled check.

| Config | B1 | B2 | B4–B32 |
|---|---|---|---|
| tiny_mlp | 1,584 | 1,584 | 2,163 |
| small_mlp | 1,718 (2 cores) | 1,718 (4 cores) | 3,271 |
| medium_mlp | 2,932 | 2,932 | 3,907 |
| large_mlp | 3,371 (2 cores) | 3,371 (4 cores) | 4,492 (B/2 cores) |
| extra_large_mlp | 4,313 (2 cores) | 4,313 (4 cores) | 8,208 |

Latency in cycles; B ≥ 4 uses B/4 cores except large_mlp (B/2).
