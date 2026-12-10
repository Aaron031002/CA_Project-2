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
| `choices.json` | Per case: images per group `M`, group size `Q`, `mac_array`, `hbm_bytes_per_cycle`, chain options; picked by simulation search (cycles and metric recorded) |

## Mapping

* **Batch → groups.** A case with batch B uses B/M independent groups; group g handles images
  g·M … g·M+M−1 and writes its own rows of the output. Groups never talk to each other.
  M = 1 for B ≤ 2 and M = 4 for B ≥ 4: four images per core with `mac_array` 32 balance the
  layer-0 matmul (compute 4·⌈K/32⌉·⌈N/32⌉·4) against its weight fetch (4·K·N/256 cycles) while
  sharing the fixed per-layer costs, which gives the lowest area × latency² per image.
* **Group = 1 core**, except large_mlp and extra_large_mlp at B1/B2: a pair of neighbouring cores
  splits layer 0 by output columns and layer 1 by its input rows (each core fetches half of the
  two big weight matrices), and the helper sends its layer-1 partial sum to the root over the NoC.
  For extra_large the helper, idle after that, also computes the second column half of layer 15
  and the matching K half of layer 16 (`tailsplit`): the root sends it the 128 activations
  entering layer 15 and gets a 10-value partial sum back.
* **Layer 0 K-chunking** (`l0_fracs`). The input is read in two column chunks; the matmul on the
  first chunk starts while the second is still loading, and partial sums are added with Vector ADD.
* **Layer 0 column blocks** (`l0split`, B ≥ 4). The matmul on the last input chunk is issued as two
  column blocks and layer 1 as the two matching row blocks, so the partial-sum ADD + ReLU of the
  first block (≈ 220 cycles on 4 × 128 values) overlaps the matmul of the second.
* **Bias folding** (`fold`). For a run of small layers the cached weight is `[W; b]` (built with
  TMU concat while earlier layers run) and the activation carries a ones column, so BIAS_ADD
  disappears from the critical path. The ones come from exact arithmetic: x − x = 0,
  sig(0) = 0.5, 0.5 + 0.5 = 1.
* **Column split** (`colsplit` / `csplit`). A layer is computed in two column halves and the next
  layer in the two matching K halves, so the bias/ReLU of one half overlaps the other matmul.
* **Pairwise softmax** (`csm = 2`, every config at B ≤ 2). The 10 logits are broadcast into a
  10 × 10 matrix with TMU views and BIAS_ADD of −z gives d_ij = z_i − z_j; then
  p_i = 1 / (Σ_j 1/sig(d_ij) − 10) with SIG, RECIP, ADD_REDUCE, SUB and RECIP. It needs no maximum
  and stays accurate for any logit size: 1/sig(−big) = inf gives p = 0 (±inf intermediates are
  allowed; no NaN is possible because every summand is ≥ 1), and Σ − 10 ≥ 1 so there is no
  cancellation. It is cheaper than SOFTMAX's fixed 313 cycles for one image; with four images it
  would work on 400 values and cost more, so B ≥ 4 uses SOFTMAX.
* **Instruction order** (`la`, `upfront`, `l0_late`). Each core dispatches in program order and
  stalls when a unit's 8-entry queue is full, and its DRAM serves one request at a time. Input
  chunks and layer-0 matmuls come first; later biases and folded weights are read a few layers
  ahead inside the chain, so that reads stuck behind the long layer-0 weight fetch never block
  dispatch.

All 30 cases pass `score_mlp.py` with the same latency on all three inputs; they were also
checked on 150 extra in-range inputs (binary, sparse, half ones/zeros, and gradient-ascent
inputs that drive the logits apart), all passing with unchanged latency.

| Config | B1 | B2 | B4–B32 |
|---|---|---|---|
| tiny_mlp | 1,606 | 1,606 | 2,191 |
| small_mlp | 2,582 | 2,582 | 3,298 |
| medium_mlp | 2,977 | 2,977 | 3,943 |
| large_mlp | 3,599 (2 cores) | 3,599 (4 cores) | 6,597 |
| extra_large_mlp | 4,597 (2 cores) | 4,597 (4 cores) | 8,396 |

Latency in cycles; B ≥ 4 uses B/4 cores.
