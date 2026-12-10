# CBI Simulator — CA_FP2_26 (dense-MLP student handout)

A cycle-level, SystemC-based simulator of a many-core accelerator: a 2-D
mesh of cores (each with an Array/Vector/TMU/DMA unit, local DRAM and a
scratch cache) connected by a NoC. You choose the mesh size (any width ×
height, at most 1024 cores) and three hardware knobs per case. The workload is a 5-config dense-MLP MNIST classifier
(`tiny_mlp`/`small_mlp`/`medium_mlp`/`large_mlp`/`extra_large_mlp`), each
run at batch sizes 1, 2, 4, 8, 16 and 32.

**Start with [USER_GUIDE.md](USER_GUIDE.md).** It covers everything:

- **Part 1 — Environment setup.** Install WSL 2 and Docker Desktop (Windows)
  or Docker (Linux/macOS), load the provided environment image, and start it
  with `bash start_env.sh`.
- **Part 2 — The assignment.** What you produce for each of the 30 cases,
  file formats, how to build and run the testbenches, and how to check the
  results with `run_scripts/score_mlp.py`.

Reference material:

| File | Contents |
|---|---|
| [USER_GUIDE.md](USER_GUIDE.md) | Setup, file formats, build/run/check |
| [new_code/inst_spec.md](new_code/inst_spec.md) | Instruction grammar (every opcode and field) |
| [new_code/curr_arch.md](new_code/curr_arch.md) | What each hardware unit does, module wiring |
| [new_code/README.md](new_code/README.md) | Simulator internals: configuration YAML, build options, input/output data layout |

This repository is distributed as one archive, `CA_FP2_26.tar.gz`, not a
`git clone`. Everything it needs is inside: the simulator, the scripts,
yaml-cpp under `third_party/`, and the provided weight and input files under
`new_code/DRAM_sim/DRAM_data/`. The Docker environment is a separate file
(USER_GUIDE.md §3.2); start it with `bash start_env.sh`.
