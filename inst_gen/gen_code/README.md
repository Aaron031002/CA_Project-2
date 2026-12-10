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
  g·M … g·M+M−1 and writes its own rows of the output. Groups never talk, so `noc_bytes_per_cycle`
  stays at the minimum 8. M = 1 for B ≤ 2 and M = 4 for B ≥ 4: four images per core with
  `mac_array` 32 balance the layer-0 matmul (≈ 800 cycles) against its weight fetch (784 cycles at
  256 B/cycle) while sharing the fixed per-layer costs, which gives the lowest area × latency² per image.
* **Group = 1 core**, except large_mlp B1/B2: a pair of neighbouring cores splits layer 0 by
  output columns and layer 1 by its input rows (each core fetches half of the two big weight
  matrices), and the helper sends its layer-1 partial sum to the root over the NoC.
* **Layer 0 K-chunking.** The input is read in two column chunks; the matmul on the first chunk
  starts while the second is still loading, and partial sums are added with Vector ADD.
* **Bias folding** (`fold`). For a run of small layers the cached weight is `[W; b]` (built once
  with TMU concat while layer 0 runs) and the activation carries a ones column, so BIAS_ADD
  disappears from the critical path. The ones come from exact arithmetic: x − x = 0,
  sig(0) = 0.5, 0.5 + 0.5 = 1.
* **Column split** (`colsplit`). The second-to-last layer is computed in two column halves so the
  bias/ReLU of one half overlaps the matmul of the other.
* **Pairwise softmax** (`csm`, tiny/small at B ≤ 2). The last matmul produces every difference
  z_i − z_j directly (weight columns W_i − W_j, built in the prologue), then
  p_i = 1 / (Σ_j 1/sig(z_i − z_j) − 10). It needs no maximum, is exact for any logit size
  (huge gaps give 1/0 = inf → p = 0, allowed by rule 10; no NaN is possible because every term is
  ≥ 1), and S − 10 ≥ 1 so there is no cancellation. It is cheaper than SOFTMAX's 244-cycle fixed
  cost at M = 1.

All 30 cases pass `score_mlp.py`; they were also checked on 150 extra in-range inputs
(binary, sparse, half ones/zeros, and gradient-ascent inputs that drive the logits apart).
