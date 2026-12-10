# CBI Simulator — User Guide

This guide has two parts:

- **Part 1 — Environment Setup** gets your machine ready to configure and build the simulator.
- **Part 2 — The Assignment** explains what you produce for each case, where it goes, how to
  build, run, and check it.

---

## Contents

**Part 1 — Environment Setup**

1. [What you need](#1-what-you-need)
2. [Windows: install WSL 2 and extract the repository](#2-windows-install-wsl-2-and-extract-the-repository)
3. [Docker](#3-docker)
4. [Linux and macOS](#4-linux-and-macos)
5. [Verify your environment](#5-verify-your-environment)
6. [Every new terminal session](#6-every-new-terminal-session)
7. [Troubleshooting](#7-troubleshooting)

**Part 2 — The Assignment**

8. [Overview](#8-overview)
9. [What is provided and what you produce](#9-what-is-provided-and-what-you-produce)
10. [Case folders](#10-case-folders)
11. [Choosing the hardware (mesh and knobs)](#11-choosing-the-hardware-mesh-and-knobs)
12. [File formats](#12-file-formats)
13. [Writing your generator script](#13-writing-your-generator-script)
14. [Generating and building the testbench](#14-generating-and-building-the-testbench)
15. [Running and self-checking](#15-running-and-self-checking)

---

# Part 1 — Environment Setup

---

## 1. What you need

You work inside a **Docker container** that the course provides as a ready-made image. It already
contains the compiler, SystemC and Python with all packages, so you don't install any of them
yourself.

| | |
|---|---|
| **Files from the course** | `ca_fp_env_v1.tar.gz` (the environment image, about 1 GB) and `CA_FP2_26.tar.gz` (this repository) |
| **Computer** | An x86_64 computer with about **5 GB** of free disk space |
| **Windows** | WSL 2 + Docker Desktop (§2, §3). This is the setup this guide describes step by step |
| **Linux / macOS** | Docker (§4) |

If you load the image once (§3.2), you can use it for both final projects: each project's
repository has its own `start_env.sh`, and both use the same image.

---

## 2. Windows: install WSL 2 and extract the repository

WSL 2 runs a Linux system (Ubuntu) inside Windows. You build and run everything from its terminal.

1. Install WSL 2 with the **Ubuntu** distribution by following Microsoft's instructions:
   <https://learn.microsoft.com/windows/wsl/install>. During the setup you choose a Linux user
   name and password.
2. Open *Ubuntu* from the Start menu. From now on, "WSL terminal" means this window.
3. Extract the repository **in the WSL terminal**, into your Linux home folder. Your Windows
   `Downloads` folder is `/mnt/c/Users/<your Windows user name>/Downloads`:
   ```bash
   tar -xzf /mnt/c/Users/<your Windows user name>/Downloads/CA_FP2_26.tar.gz -C ~
   cd ~/CA_FP2_26
   ```
   `~/CA_FP2_26` is the **repository root** that the rest of this guide refers to.

> Don't extract the archive with Windows tools (Explorer, 7-Zip), and don't work in a Windows
> folder (`/mnt/c/…`): Windows tools lose the Linux file permissions, and builds in `/mnt/c/…`
> are much slower.

---

## 3. Docker

### 3.1 Install and start Docker Desktop

1. Install **Docker Desktop** from <https://docs.docker.com/desktop/>. Keep **"Use WSL 2 instead
   of Hyper-V"** selected (the default).
2. Open Docker Desktop and wait until it shows **"Engine running"**. Docker Desktop must be
   running whenever you use the project, also after every reboot (closing its window is fine; it
   keeps running in the system tray).
3. In Docker Desktop, open **Settings → Resources → WSL integration**, turn on **Ubuntu**, and click
   **Apply & restart**.
4. Check it in a **new** WSL terminal:
   ```bash
   docker run --rm hello-world      # must print "Hello from Docker!"
   ```

### 3.2 Load the provided image (one time)

Don't extract `ca_fp_env_v1.tar.gz`. Load it into Docker, with `<your image path>` replaced by the
path of the file you downloaded (in WSL, your Windows `Downloads` folder is
`/mnt/c/Users/<your Windows user name>/Downloads`):

```bash
docker load -i <your image path>                            # ends with "Loaded image: ca_fp_env:latest"
docker run --rm ca_fp_env cat /etc/ca_fp_env_versions.txt   # checks the image: prints a list of versions
```

If either command prints an error, the download is damaged: download the file again and repeat
both commands. The image stays in Docker after a reboot, so you only do this once.

### 3.3 Start a container

From the **repository root**, in a WSL terminal:

```bash
cd ~/CA_FP2_26
bash start_env.sh
```

This opens a shell in the container, at `/workspace`, which **is your repository folder**:
everything you create or change there stays in `~/CA_FP2_26` after you leave. Anything you write
outside `/workspace` is lost when the container exits. To leave, type `exit` (or `Ctrl-D`).

The prompt looks like `(ca_fp_2026) I have no name!@…:/workspace$`, and you may see
`groups: cannot find name for group ID …`. Both are harmless.

You can also run one command without opening a shell, e.g.
`bash start_env.sh python3 run_scripts/score_mlp.py`.

**Editing with VS Code:** install the *WSL* extension, run `code .` in the repository root in a
WSL terminal, and edit there. Use VS Code's terminal (`` Ctrl+` ``) for `bash start_env.sh`.

---

## 4. Linux and macOS

Use the same image. Install Docker, then follow §3.2 and §3.3 in a normal terminal (there is no
`/mnt/c/…`: use the folder you downloaded the files to). Extract the repository with
`tar -xzf CA_FP2_26.tar.gz -C ~`.

- **Linux:** install **Docker Engine** (<https://docs.docker.com/engine/install/>) and start it
  with `sudo systemctl start docker`. To use `docker` without `sudo`, run
  `sudo usermod -aG docker "$USER"` once, then log out and back in.
- **macOS:** install **Docker Desktop** (<https://docs.docker.com/desktop/>) and keep it running.
  On Apple Silicon (M1/M2/…) Macs the image runs under emulation, so everything is slower but
  works the same.
- **No Docker available** (e.g. a shared workstation without administrator rights): we recommend
  using your own computer. A native install is possible but not supported; it must match the
  versions pinned in [`Dockerfile`](Dockerfile) exactly (Ubuntu 24.04, GCC 13.3.0, SystemC 3.0.0
  built as C++17, and the conda environment in [`environment.yml`](environment.yml)).

---

## 5. Verify your environment

Inside the container (`bash start_env.sh`), from `/workspace`:

```bash
cd new_code && mkdir -p build && cd build && cmake .. && cd ../..
```

It must end with `SystemC found: TRUE` in the summary, then `Configuring done` and
`Generating done`. Always build in `new_code/build/`, never in `new_code/` itself.

Building and running a case is covered in [Part 2](#part-2--the-assignment).


---

## 6. Every new terminal session

1. Make sure Docker is running (Docker Desktop open, or the Docker engine started on Linux).
2. In a WSL (or Linux/macOS) terminal: `cd ~/CA_FP2_26` and `bash start_env.sh`.

Nothing else is needed.

---

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `CMakeCache.txt directory … is different`, or CMake errors after you built outside the container | Delete `new_code/build/` and run `cmake ..` again inside the container |
| `Permission denied` when you edit files in your folder | Run `bash start_env.sh --fix-owner` once, and always start the container with `bash start_env.sh` |

---

# Part 2 — The Assignment

---

## 8. Overview

You will map the inference (forward pass) of an **MNIST digit classifier MLP** onto the simulated
many-core accelerator. There are **5 MLP configurations**, and each one runs at **6 batch sizes**,
for **30 cases** in total.

For each case, you write the program the accelerator executes:

1. **Instructions**: one instruction file per core.
2. **DRAM mapping**: which core's local DRAM holds each weight/input/output file.
3. **Hardware**: the mesh's width and height, which together set the number of cores, and three
   hardware knobs: the size of each core's MAC array, the HBM bandwidth and the NoC bandwidth.

You won't write these files by hand. You'll **write your own script** that generates them for any
(config, batch, mesh size), and then use the provided `run_scripts/` helpers to turn each config
into a compilable testbench `.cpp`.

### The 5 MLP configurations

Every config takes a flattened 28×28 image (**784** inputs) and outputs **10** class probabilities.
Each hidden layer is `Linear → bias → ReLU`. The last layer is `Linear → bias` followed by a
**softmax**.

| Index | Config | Hidden layer sizes | Full layer dims | Linear layers |
|:---:|---|---|---|:---:|
| 0 | `tiny_mlp` | 64, 32, 16, 8 | 784 → 64 → 32 → 16 → 8 → 10 | 5 |
| 1 | `small_mlp` | 128, 64, 32, 16 | 784 → 128 → 64 → 32 → 16 → 10 | 5 |
| 2 | `medium_mlp` | 128, 64, 32, 16, 8, 16, 32, 64 | 784 → 128 → … → 64 → 10 | 9 |
| 3 | `large_mlp` | 256, 128, 64, 32, 16, 32, 64, 128 | 784 → 256 → … → 128 → 10 | 9 |
| 4 | `extra_large_mlp` | 256, 128, 64, 32, 16, 8, 4, 2, 2, 4, 8, 16, 32, 64, 128, 256 | 784 → 256 → … → 256 → 10 | 17 |

The **Index** column is the number you pass to `gen_acc_from_case.sh` in [§14](#14-generating-and-building-the-testbench).

### The 6 batch sizes

**B = 1, 2, 4, 8, 16, 32**: the number of images classified in one run.

---

## 9. What is provided and what you produce

| | Item | Location |
|---|---|---|
| ✅ Provided | Pre-converted weights and biases (`float32`) | `new_code/DRAM_sim/DRAM_data/model_weight/mlp_bin/<config>/layer<N>_{weight,bias}.bin` |
| ✅ Provided | Trained PyTorch checkpoints, used only by the self-check script | `new_code/DRAM_sim/DRAM_data/model_weight/5mlp_weight/<config>/` |
| ✅ Provided | Input images for each batch size, plus ground-truth labels | `new_code/DRAM_sim/DRAM_data/in_tensor/mlp/in_B<batch>.bin`, `labels_B<batch>.bin` |
| ✅ Provided | The simulator, testbench generators, and sweep/check scripts | `new_code/`, `run_scripts/` |
| ✍️ **You produce** | **A generator script** that writes everything below | Your choice (e.g. `inst_gen/gen_code/`) |
| ✍️ **You produce** | `core_<i>_insts.txt` for every core | `inst_gen/MLP_<config>/B<batch>/` |
| ✍️ **You produce** | `dram_map.yaml` | `inst_gen/MLP_<config>/B<batch>/` |
| ✍️ **You produce** | `acc_config.yaml` (mesh width/height and hardware knobs) | `inst_gen/MLP_<config>/B<batch>/` |
| ⚙️ Generated by script | `new_code/test/<config>_Acc.cpp` testbench | From `run_scripts/gen_acc_from_case.sh` |
| ⚙️ Optional, generated by script | `new_code/test/<name>_Acc.cpp` testbench for one fixed mesh and knob setting, for trying out hardware | From `run_scripts/gen_acc.sh` ([§14](#trying-out-a-mesh-and-knobs-gen_accsh)) |
| ⚙️ Produced by the simulation | Output probabilities `<config>_out_B<batch>.bin` | `new_code/DRAM_sim/DRAM_data/out_tensor/mlp/` |

---

## 10. Case folders

`inst_gen/` already contains one folder per **(config, batch size)** case. All 30 of them are
created for you and start out empty:

```
inst_gen/
├── MLP_tiny_mlp/
│   ├── B1/   ├── B2/   ├── B4/   ├── B8/   ├── B16/   └── B32/
├── MLP_small_mlp/
│   ├── B1/ … B32/
├── MLP_medium_mlp/
│   ├── B1/ … B32/
├── MLP_large_mlp/
│   ├── B1/ … B32/
└── MLP_extra_large_mlp/
    ├── B1/ … B32/
```

The folder name tells you the case. For example, `inst_gen/MLP_medium_mlp/B8/` is
**`medium_mlp` with a batch of 8 images**.

Each case folder must contain all of the following once your generator has run:

```
inst_gen/MLP_<config>/B<batch>/
├── acc_config.yaml          # mesh width/height + hardware knobs
├── dram_map.yaml            # which core owns which DRAM file
├── core_0_insts.txt         # instructions for core 0
├── core_1_insts.txt
├── …
└── core_<W*H-1>_insts.txt   # one file per core, W*H files in total
```

> **Every core needs a file, even an idle one.** If a core does nothing in your mapping, still
> write its `core_<i>_insts.txt` with only comment lines (or empty). The testbench refuses to start
> if `core_0_insts.txt` or the last core's file is missing.

---

## 11. Choosing the hardware (mesh and knobs)

The accelerator is a 2-D **mesh** of cores connected by a NoC. You choose its shape **and three
hardware knobs** [(below)](#hardware-knobs) **separately for every case** (every config × batch
size) in that case's `acc_config.yaml`. The shape is two numbers:

- **`width`** (W): cores along x
- **`height`** (H): cores along y
- **Number of cores** = W × H

Any rectangle works, including non-square shapes such as 4×2 or 1×N, and a single core (1×1),
up to **1024 cores** (W × H ≤ 1024, e.g. 32×32 or 1024×1). Larger meshes also simulate more
slowly ([§12.5](#125-limits-and-behaviours-to-know)).
Choosing the mesh shape and mapping the MLP onto it is up to you. `score_mlp.py` reports each
case's core count and knobs next to its latency ([§15](#score-everything-score_mlppy)); how the
hardware is charged is in the assignment description, so more cores or bigger knobs are not
automatically better.

### Core numbering

Core IDs are assigned row by row:

```
core_id = y * W + x          (x = 0 … W-1,  y = 0 … H-1)
```

For example, on a 4×2 mesh:

```
 y=1 │  4   5   6   7
 y=0 │  0   1   2   3
     └────────────────
        x=0 x=1 x=2 x=3
```

Each core's NoC distance to another core depends on these coordinates, so where you place work
affects communication cost.

### Rules

1. **Each case has its own mesh.** For example, `MLP_tiny_mlp/B1` may use 1×1 while
   `MLP_tiny_mlp/B32` uses 4×4. The testbench reads `acc_config.yaml` from the case folder at run
   time.
2. **Your files must match the mesh.** For a W×H mesh you must write exactly W×H
   `core_<i>_insts.txt` files (no more, no fewer), and `num_cores` in `dram_map.yaml` must equal
   W×H. Every core ID referenced in your instructions (NoC destinations, sync lists) must be < W×H.
3. **Changing a case's mesh means regenerating that case** (instructions, `dram_map.yaml`,
   `acc_config.yaml`). No rebuild is needed.

### Hardware knobs

Every core of a case gets the same values. Your instructions don't change with the knobs (they
run the same way on any setting); only the timing does.

| Key | What it sets | Allowed values |
|---|---|---|
| `mac_array` | Edge of each core's square MAC array: `mac_array` × `mac_array` MACs | 4, 8, 16, 32, 64 |
| `hbm_bytes_per_cycle` | Bandwidth of each core's local DRAM (HBM), in bytes per cycle | 32, 64, 128, 256 |
| `noc_bytes_per_cycle` | Bandwidth of every NoC link, in bytes per cycle | 8, 16, 32, 64 |

What each knob speeds up (the formulas are in
[`curr_arch.md` §8](new_code/curr_arch.md#8-timing-model-what-the-knobs-change)):

- **`mac_array`**: the compute time of an `Array` instruction. A `[M, K] × [K, N]` product takes
  about `⌈K/mac_array⌉ · ⌈N/mac_array⌉ · M · 4` cycles in float32, so it helps only while the layer
  is at least `mac_array` wide in K and N. The Array's own cache port also widens with it
  (`32 · mac_array` bits per cycle).
- **`hbm_bytes_per_cycle`**: reading and writing the core's local DRAM. The DMA moves at most
  **64 bytes per cycle**, so for `DMA DRAM read`/`write` any value above 64 changes nothing. An
  `Array` instruction that reads its weights straight from DRAM (without `wsrc cache`) uses the
  full HBM bandwidth.
- **`noc_bytes_per_cycle`**: how long a packet occupies each NoC link. A packet is stored and
  forwarded at every hop, so its size counts once per hop.

Which knob matters depends on the case: with a small batch most of the time goes into moving
weights (HBM, NoC), with a large batch into the MACs. Raising a knob that isn't the bottleneck
doesn't make the case faster.

### Writing `acc_config.yaml`

Your generator can write it directly (format in [§12.3](#123-acc_configyaml)), or call the
provided helper:

```bash
bash run_scripts/gen_acc_config.sh inst_gen/MLP_tiny_mlp/B1 --width 4 --height 2 \
    --mac-array 16 --hbm-bytes-per-cycle 256 --noc-bytes-per-cycle 32
```

> Avoid `gen_acc_config.sh --all`: it writes the **same** values into all 30 folders. If you
> leave out `--width`/`--height`, it uses the default 8×8 from `new_code/config/hardware.yaml`;
> the knobs default to 16 / 256 / 32.

---

## 12. File formats

### 12.1 `core_<i>_insts.txt`

This is a plain-text file with **one instruction per line**, executed in order by core *i*.
`#` starts a comment, either at the start of a line or after an instruction (with a space before
the `#`), and blank lines are ignored. Use comments generously, since they make your output much
easier to debug.

**Every other line must match the grammar exactly.** A misspelled opcode or mode (`Vectr`,
`Vector RELUU`, `DMA DRAM reed`), a missing or non-numeric field, or an extra token stops the
simulation before it starts, naming the file, line and problem:

```
Fatal: MainCtrl/DECODE: core 3, inst_gen/MLP_tiny_mlp/B4/core_3_insts.txt:17: unknown Vector mode 'RELUU' (see inst_spec.md for the list)
    > Vector RELUU 64 4 0 5 0 0
```

The full grammar for every opcode is in [`new_code/inst_spec.md`](new_code/inst_spec.md). What each
unit does is described in [`new_code/curr_arch.md`](new_code/curr_arch.md). The simulator accepts
more than this assignment needs. **Only what `inst_spec.md` describes as supported is supported**
(its first section, "Scope in this assignment"). These are the instructions most relevant to an MLP:

| Unit | Opcodes | Used for |
|---|---|---|
| DMA | `DMA DRAM read` / `DMA DRAM write` | Loading inputs/weights from DRAM, and writing the final output |
| DMA | `DMA NoC send` / `DMA NoC recv` | Moving tensors between cores |
| DMA | `DMA Cache copy` | Copying a tensor to a new ID on the same core |
| Array | `Array NORMAL` | Matrix multiply (activation × weight) |
| Vector | `Vector BIAS_ADD`, `Vector RELU`, `Vector SOFTMAX` | Bias, activation, and the final softmax |
| TMU | `TMU concat` | Combining partial results (e.g. column shards) into one tensor |
| TCore | `TCore LOCAL_SYNC`, `TCore GLOBAL_SYNC` | Synchronisation within a core and across cores |

The other supported instructions (for example `Vector ADD`, `Vector ADD_REDUCE`, `TMU split`,
`TMU view`) may be used too. The full list:

| Unit | Supported |
|---|---|
| DMA | `DRAM read` / `DRAM write` with `index` coordinates and optional `stride` (`pad` on `read` only); `NoC send` / `NoC recv`; `Cache copy` |
| Array | `NORMAL` with `index` coordinates, optional `stride`, `df`, `wsrc cache` |
| Vector | `ADD`, `SUB`, `MUL`, `RECIP`, `INV_SQRT`, `RELU`, `SIG`, `SILU`, `DIV_CONSTANT`, `BIAS_ADD`, `SOFTMAX` (without a sink), `ADD_REDUCE`, `DOT_PRODUCT` |
| TMU | `concat`, `split`, `scatter`, `trans`, `view`, `pad`, `gather` |
| TCore | `WAIT`, `LOCAL_SYNC`, `GLOBAL_SYNC` |

**Not supported** (the simulator accepts them for other workloads, and `score_mlp.py` rejects a
case that uses them): Array `DOT_PRODUCT`, `QK`, `SV`; the `tensor` coordinates; Vector `SWIGLU`,
`RMS`, `ROPE`, `TOP_K`, `SPARSE_GATE`, `REDUCE_MAX_ABS`, `QUANTIZE_DEQUANT_Q8_0*`; `SOFTMAX` with
an attention sink; `DMA Cache mc`; `pad` on a `DMA DRAM write`; a `DMA NoC send` to the sending
core itself; the keywords `rename` and `newids`.

**Undefined** means the documentation doesn't say what happens: the simulator may give a wrong
result, hang, crash or charge the wrong time. `inst_spec.md` lists these cases (for example data ID
0, a `TMU split` into more parts than the axis has, or a packet that is never received). The
documentation describes the provided simulator; if the two ever disagree, what the provided
simulator does counts. If you are not sure whether something is allowed, ask.

**Example: format only.** These lines are excerpts from one 8×8 mapping and show syntax only.
They are not a complete or recommended mapping. File paths are written relative to the repository
root (see [§12.5](#125-limits-and-behaviours-to-know)).

```text
# ─── Core 0  MLP=tiny_mlp  BATCH=1 ───
# Load the input image (rows 0..1, cols 0..784) into on-chip buffer id 500000
DMA DRAM read new_code/DRAM_sim/DRAM_data/in_tensor/mlp/in_B1.bin index 0 1 0 784 500000

# Layer 0 on an 8-column slice: load the bias, then x·W + b, ReLU
DMA DRAM read new_code/DRAM_sim/DRAM_data/model_weight/mlp_bin/tiny_mlp/layer0_bias.bin index 0 1 0 8 500002
Array NORMAL new_code/DRAM_sim/DRAM_data/model_weight/mlp_bin/tiny_mlp/layer0_weight.bin index 0 784 0 8 stride 64 500000 500003 0
Vector BIAS_ADD 8 500003 500002 500004 1 1
Vector RELU 8 500004 0 500005 1 0
```

```text
# ─── Core 8: final stage ───
DMA NoC recv 1990000 500000 1 10
Vector SOFTMAX 10 500000 0 500001 1 0
DMA DRAM write new_code/DRAM_sim/DRAM_data/out_tensor/mlp/tiny_mlp_out_B1.bin index 0 1 0 10 500001 0
TCore GLOBAL_SYNC 0 9 0 1 2 3 4 5 6 7 8
```

Things that are easy to get wrong:

- **`Array NORMAL` reads the weight from DRAM by itself.** Its `layer_name` field is the weight
  file, and `index … stride` selects the block. You do **not** need a separate `DMA DRAM read` of
  the weight. Loading it with DMA as well costs extra time and fills the cache with data that is
  never used. If you do want the Array to take the weight from the cache, add
  `wsrc cache <w_id> <w_reserved>` (see `inst_spec.md`).
- **`stride` is the full row width of the file** (here 64, the `out_dim` of layer 0), not the
  width of your slice. `DMA DRAM read` / `write` take the same optional `stride`. Without it, the
  row width is taken to be `col_end`, which is only right for whole rows or a single row. So to
  write columns 5..10 of a `[4, 10]` output, write `index 0 4 5 10 stride 10`.
- **The sizes in `DMA NoC recv` are the shape of the received tensor**, and their product must
  equal the number of elements sent: `recv … 4 10` receives 40 elements as `[4, 10]`.
- **A core's DMA starts its instructions one at a time, in file order.** A `send` whose data isn't
  ready yet blocks every later DMA instruction of that core, and at most 4 `recv`s can wait for
  their packets at once. A bad order deadlocks (`inst_spec.md`, "Rules that hold for every unit").
- **Each unit queues at most 8 instructions.** When the next instruction is for a unit whose queue
  is full, no later instruction of that core is handed out, for any unit. So a waiting instruction
  (for example a `send` of data not produced yet) followed by 9 or more instructions for the same
  unit stops the whole core, and the instruction that would produce the data never starts.
- **The read that frees a data ID (`*_reserved = 1`) must be its last read.** A later read waits
  forever.
- **`dim` means different things for different Vector ops.** For `BIAS_ADD` and `SOFTMAX` it is
  the row width (the op repeats over every row). For `RELU` it is the **total number of elements**
  (batch × width), and the same holds for the other one-input ops (`SIG`, `SILU`, `RECIP`,
  `INV_SQRT`, `DIV_CONSTANT`). With `RELU 8` on a 4×8 tensor, only the first 8 elements come
  out. At B=1 the two meanings give the same number, so this mistake only shows up at larger
  batches. For `ADD_REDUCE` and `DOT_PRODUCT`, `dim` is an axis number (0 = first axis).
- **End a multicast `send` with the `truncate` flag.** After the two IDs, `DMA NoC send` reads
  every number as a destination core, except one case: if there are two or more numbers and the
  last one is `0` or `1`, that last number is the `truncate` flag (`1` = free the source buffer
  after sending), not a core. So `DMA NoC send 1900000 500000 3 2 1` sends only to cores 3 and 2
  and frees buffer 500000; core 1 never gets the packet and the run deadlocks. Whenever you list
  more than one core, end the line with the flag: `… 3 2 1 0` (keep the buffer) or `… 3 2 1 1`
  (free it). A send to a single core (`… 1`) is not affected.

### 12.2 `dram_map.yaml`

This file tells the simulator **which core's local DRAM holds each file** that a `DMA DRAM read`
or `DMA DRAM write` touches. It contains ownership metadata only, never tensor data.

```yaml
version: 1
num_cores: 8                        # must equal width * height
entries:
  - path: "new_code/DRAM_sim/DRAM_data/in_tensor/mlp/in_B1.bin"
    owner: 0                        # a single owning core …
  - path: "new_code/DRAM_sim/DRAM_data/model_weight/mlp_bin/tiny_mlp/layer0_weight.bin"
    owners: [0, 1, 2, 3]            # … or replicated on several cores
  - path: "new_code/DRAM_sim/DRAM_data/out_tensor/mlp/tiny_mlp_out_B1.bin"
    owner: 7
    kind: output                    # mark the file your program writes as output
```

- **Every** file named in a `DMA DRAM read/write` or `Array` instruction needs an entry, and
  every entry needs `owner: <core>` or `owners: [<core>, …]` with cores of this case's mesh
  (0 … W×H−1). `score_mlp.py` checks both.
- **A core can only access files in its own local DRAM.** Every core that reads a file (with
  `DMA DRAM read` or `Array`) or writes it (`DMA DRAM write`) must be listed under that file's
  `owners`; `score_mlp.py` checks this. A `DMA DRAM read` by a core that isn't listed also stops the
  simulation immediately with
  `Fatal: DMA/REMOTE_DRAM: core X attempted a remote read of a file owned by non-group core Y`.
  Listing a file under several owners (replication) costs nothing.
- The `path` strings must match the paths in your instructions **exactly** (same spelling, both
  relative).
- **One entry per file.** To give a file several owners, list them all in its one entry
  (`owners: [0, 1, 2, 3]`). An entry has either `owner` or `owners`, not both. `score_mlp.py`
  rejects a second entry with the same `path` (the simulator would use only the first one, and the
  other owners' reads would stop the run).
- **Several cores may write the output.** Each core that writes part of it uses its own
  `DMA DRAM write` on its own rows or columns (the `index` range), and every writing core is
  listed under `owners`. The parts must not overlap, and together they must cover the whole output
  in every run. A part made of columns needs `stride` ([§12.1](#121-core_i_inststxt)).

### 12.3 `acc_config.yaml`

```yaml
width: 4
height: 2
mac_array: 16
hbm_bytes_per_cycle: 256
noc_bytes_per_cycle: 32
```

- **All five keys are required**, at the top level, each once. Any other key is an error: a
  misspelled key would otherwise silently fall back to a default.
- Every value is a plain positive integer: `width: 4`, not `width: "4"`, `4.0` or `0x4`. The three
  knobs must be one of their allowed values ([§11](#hardware-knobs)), and `width` × `height` is at
  most 1024.
- Lines starting with `#` are comments.
- The file is parsed as YAML, so JSON works too if your generator finds that easier, as long as
  the file is still named `acc_config.yaml`:

```json
{"width": 4, "height": 2, "mac_array": 16, "hbm_bytes_per_cycle": 256, "noc_bytes_per_cycle": 32}
```

The testbench and `score_mlp.py` check the same rules. At start the testbench prints the hardware
it built, for example
`[TB] hw: mesh=4x2 mac_array=16 hbm_bytes_per_cycle=256 noc_bytes_per_cycle=32`, and
`score_mlp.py` checks that this line matches `acc_config.yaml`.

### 12.4 Data layout of the provided tensors

All tensors are flat, row-major **`float32`** files with no header. The coordinates you give in
`index <row_s> <row_e> <col_s> <col_e>` follow these shapes (end-exclusive):

| File | Shape | Notes |
|---|---|---|
| `in_tensor/mlp/in_B<batch>.bin` | `[batch, 784]` | One flattened image per row |
| `model_weight/mlp_bin/<config>/layer<N>_weight.bin` | `[in_dim, out_dim]` | Already transposed: `y = x · W` |
| `model_weight/mlp_bin/<config>/layer<N>_bias.bin` | `[1, out_dim]` | |
| `out_tensor/mlp/<config>_out_B<batch>.bin` (**your output**) | `[batch, 10]` | Post-softmax probabilities |
| `in_tensor/mlp/labels_B<batch>.bin` | `[batch]` (`int32`) | Ground truth. Used only by the self-check, never by the simulator |

Layer `N` runs from `0` to (number of linear layers − 1). The `in_dim`/`out_dim` of each layer
follow the "Full layer dims" column in [§8](#8-overview).
`model_weight/mlp_bin/<config>/manifest.json` lists them too.

> **The output file name is fixed.** Your program must write its final result to
> `new_code/DRAM_sim/DRAM_data/out_tensor/mlp/<config>_out_B<batch>.bin`, because that is where the
> run and check scripts look for it.

### 12.5 Limits and behaviours to know

| Topic | What happens |
|---|---|
| **Mesh size** | At most **1024 cores** (W × H ≤ 1024); the testbench and `score_mlp.py` reject a larger mesh. Larger meshes cost more memory and simulation (wall-clock) time, because every core is simulated every cycle, idle or not. Measured with one transfer across the mesh: 8×8 ≈ 0.3 s / 27 MB, 16×16 ≈ 2.5 s / 93 MB, 32×32 ≈ 55 s / 360 MB. **`score_mlp.py` allows each run at most 1 hour of wall-clock time**; a case that runs longer fails ([§15](#score-everything-score_mlppy)) |
| **Cache capacity** | Each core's cache holds at most **2 MiB** (2,097,152 bytes) of resident data. Nothing is evicted automatically. Free data you no longer need with the `*_reserved` flags (`1` = drop the input after use) or the `truncate` flag of `DMA NoC send`. When the cache is full, a new write waits until enough data is freed; if nothing frees space, it waits forever: the log shows `[CACHE-OOM]` / `[STALL0]`, and the run ends with `WATCHDOG EXPIRED` |
| **File paths** | Write paths **relative to the repository root** (`new_code/DRAM_sim/…`), with `/` as the separator, and always run from the repository root. `score_mlp.py` does this. Absolute paths break as soon as the repository is somewhere else, e.g. on the grader's machine or under `/workspace` in Docker, and `score_mlp.py` rejects them. Windows-style `\` separators can't be opened by the simulator (which runs on Linux) |
| **IDs are not checked** | Data IDs must be ≥ 1. The simulator doesn't report duplicate data IDs in a core or two senders using the same packet ID for one receiver. These bugs show up as wrong results or deadlocks, so keep IDs unique by construction in your generator |
| **Partial output** | If your program writes only part of the output tensor, the rest of the file keeps whatever was there before. `score_mlp.py` fills the file with NaN before each run, so unwritten values always fail |
| **Timing** | What each instruction costs, and how the knobs change it, is in [`curr_arch.md` §8](new_code/curr_arch.md#8-timing-model-what-the-knobs-change). It is enough to estimate a mapping's latency before you simulate it |

---

## 13. Writing your generator script

Write a script (Python in the `ca_fp_2026` environment is recommended) that, given a
**config**, a **batch size**, and a **mesh width/height**, writes the complete contents of that
case folder:

```
inputs:   config (tiny_mlp … extra_large_mlp), batch (1 … 32), width, height,
          mac_array, hbm_bytes_per_cycle, noc_bytes_per_cycle
outputs:  inst_gen/MLP_<config>/B<batch>/core_<0..W*H-1>_insts.txt
          inst_gen/MLP_<config>/B<batch>/dram_map.yaml
          inst_gen/MLP_<config>/B<batch>/acc_config.yaml
```

Then run it for all 30 cases. Some tips:

- **Read the layer dimensions** from `model_weight/5mlp_weight/<config>/config.json` (hidden
  sizes; input is 784, output is 10) instead of hard-coding them per config.
  `mlp_bin/<config>/manifest.json` also lists `layer_dims`; its `weight_root` is that folder's
  path relative to the repository root.
- **Write file paths relative to the repository root** (e.g.
  `new_code/DRAM_sim/DRAM_data/in_tensor/mlp/in_B4.bin`), never absolute paths, so your case
  folders work on any machine, including the grader's. To find files from inside your script,
  locate the root relative to the script's own location rather than hard-coding your home
  directory.
- **Use `/` in the paths you write into the files**, even if you run your script on Windows. There,
  `os.path.join` produces `\`, which the simulator can't open and which also breaks
  `dram_map.yaml`. Write the path strings with `/` yourself, or use `posixpath.join` /
  `pathlib.PurePosixPath`.
- **Run your generator script inside the container too** (or from WSL). Then it uses the same
  Python and writes the files with Linux line endings. Windows line endings (CRLF) are accepted,
  though.
- **Generate `dram_map.yaml` from the same data structures** you use to emit the `DMA DRAM`
  instructions, so the two can never disagree.
- **Keep IDs unique.** Buffer IDs and NoC transfer tags in the example above are just numbers, but
  a send and its matching recv must agree on the tag, and IDs must not collide within a core. See
  [`inst_spec.md`](new_code/inst_spec.md) for the exact rules.
- **Write a clean folder each time.** If you shrink the mesh, delete the stale `core_<i>_insts.txt`
  files left over from a larger mesh in that folder.

---

## 14. Generating and building the testbench

Each config needs a compiled simulator binary. `run_scripts/gen_acc_from_case.sh` generates its
C++ source.

```bash
# from the repository root
bash run_scripts/gen_acc_from_case.sh 0      # 0 = tiny_mlp
bash run_scripts/gen_acc_from_case.sh 1      # 1 = small_mlp
bash run_scripts/gen_acc_from_case.sh 2      # 2 = medium_mlp
bash run_scripts/gen_acc_from_case.sh 3      # 3 = large_mlp
bash run_scripts/gen_acc_from_case.sh 4      # 4 = extra_large_mlp
```

Each call writes **`new_code/test/<config>_Acc.cpp`**, a SystemC testbench. Don't edit this file
by hand. The testbench doesn't hard-code the hardware. Each time it runs, it reads the mesh size
and the knobs from the `acc_config.yaml` of the case folder you pass it, and builds that hardware.

Then build:

```bash
mkdir -p new_code/build && cd new_code/build
cmake ..                                     # picks up new *_Acc.cpp files automatically
cmake --build . --target tiny_mlp_Acc -j4    # or: make -j4 tiny_mlp_Acc
# all five at once:
cmake --build . -j4 --target tiny_mlp_Acc small_mlp_Acc medium_mlp_Acc large_mlp_Acc extra_large_mlp_Acc
cd ../..                                     # back to the repository root
```

or, from anywhere, `bash new_code/build.sh -j4`, which re-runs
`cmake ..` and builds every generated `<config>_Acc`.

The first build compiles the whole simulator (about 60 files): a few minutes with `-j4`, and up
to about 15 minutes on a single core. `-j4` uses 4 CPU cores; on a shared workstation, don't
use more. Later builds only recompile what changed. One warning, `argument 1 null where non-null expected
[-Wnonnull]` from the C++ standard library, is harmless.

Binaries land in `new_code/build/bin/<config>_Acc`. **One binary serves all 6 batch sizes** of
that config, whatever mesh and knobs each case uses.

**You don't have to build all five at once.** Generate and build only the configs you are working
on, and check them with `python3 run_scripts/score_mlp.py --config <config>` ([§15](#score-everything-score_mlppy)).
Without `--config`, a config whose binary isn't built yet fails with a message that says how to
build it. Before you submit, build all five and run `score_mlp.py` on all 30 cases.

> You only need to do this once. Changing your instruction files, `dram_map.yaml` or
> `acc_config.yaml` needs **no rebuild**, because all three are read at run time.

### Trying out a mesh and knobs: `gen_acc.sh`

This step is optional. `run_scripts/gen_acc.sh` generates a testbench for **one accelerator whose
hardware you choose on the command line**: the mesh size (how many cores and in what shape) and
the three knobs. Use it to compare several hardware choices on the same instructions without
editing `acc_config.yaml` each time.

```bash
# from the repository root: a 4×2 mesh (8 cores) with a 32×32 MAC array
bash run_scripts/gen_acc.sh --prefix try4x2 --width 4 --height 2 \
    --mac-array 32 --hbm-bytes-per-cycle 256 --noc-bytes-per-cycle 32
cd new_code/build && cmake .. && cmake --build . --target try4x2_Acc -j4 && cd ../..
new_code/build/bin/try4x2_Acc inst_gen/MLP_tiny_mlp/B4 \
    new_code/DRAM_sim/DRAM_data/out_tensor/mlp/tiny_mlp_out_B4.bin  4 10
```

| Option | Meaning | Default |
|---|---|---|
| `--prefix NAME` | Writes `new_code/test/NAME_Acc.cpp`; the binary is `new_code/build/bin/NAME_Acc`. Letters, digits and `_` only. The five config names are not allowed, so it never replaces a `<config>_Acc.cpp` | `xxx` |
| `--width N`, `--height N` | Mesh size ([§11](#11-choosing-the-hardware-mesh-and-knobs)) | 8 × 8 |
| `--mac-array N`, `--hbm-bytes-per-cycle N`, `--noc-bytes-per-cycle N` | The knobs, with the same allowed values as in `acc_config.yaml` ([§11](#hardware-knobs)) | 16 / 256 / 32 |

How it differs from the `<config>_Acc` testbenches:

- **The hardware is fixed when you generate the file.** To try another mesh or knob value, run
  `gen_acc.sh` again (a new `--prefix` keeps the old one) and rebuild. Run `cmake ..` again after
  you generate a new prefix, so the build finds the new file.
- **It does not read `acc_config.yaml`.** If the case folder's `acc_config.yaml` says something
  else, it prints a `[WARN]` line and still runs with its own hardware.
- **The case folder must match its mesh.** It needs `core_0_insts.txt` … `core_<W×H−1>_insts.txt`
  and a `dram_map.yaml` written for that mesh, as in [§13](#13-writing-your-generator-script).
- **Grading never uses it.** `run_mlp_configs.sh` and `score_mlp.py` run the `<config>_Acc`
  binaries, which take the hardware from each case's `acc_config.yaml`. Once you have chosen a
  mesh and knobs, write them into that case's `acc_config.yaml`
  ([§11](#writing-acc_configyaml)), and check the case with `score_mlp.py`.

With the same mesh and knobs, both testbenches give the same cycle count and the same output.
`bash new_code/build.sh -j4` with no config name also builds every `NAME_Acc` you have generated.

---

## 15. Running and self-checking

### Run one case

**Run every command in this section from the repository root.** All file paths in your
instructions and `dram_map.yaml` are relative to it. Started from anywhere else (for example from
`new_code/build/`), the testbench stops with
`[ERROR] Run this from the repository root …`.

```bash
new_code/build/bin/tiny_mlp_Acc  inst_gen/MLP_tiny_mlp/B4 \
    new_code/DRAM_sim/DRAM_data/out_tensor/mlp/tiny_mlp_out_B4.bin  4 10
```

The arguments are `<case folder> [<output file> <batch> <num_classes=10>]`. The last three are
optional. When you give them, the testbench also checks that the output file exists, has the right
size, and contains only finite values.

On a successful run you'll see something like:

```
[TB] Acc mesh test (tiny_mlp, mesh size: 4x2)
[TB] hw: mesh=4x2 mac_array=16 hbm_bytes_per_cycle=256 noc_bytes_per_cycle=32
...
[TB] All 8 cores (4x2 mesh) done at 123456 ns (123456 cycles)
...
[TB] 4 checks, 0 failures
```

Lines such as `[MC-PROG] @… inst[50]` (core 0's progress) may appear in between; they are normal.

The **cycle count** on the `done at` line is that case's **latency**, the number `score_mlp.py`
reports ([§15](#score-everything-score_mlppy)).

> **Watchdog:** a run that hasn't finished after **10,000,000 cycles** stops with
> `WATCHDOG EXPIRED`. This almost always means a deadlock in your instructions: a `recv` with no
> matching `send`, mismatched tags, a sync list that names a core which never arrives, or a
> multicast `send` whose last core is 0 or 1 (read as the `truncate` flag, see [§12.1](#121-core_i_inststxt)).

### Check correctness of one case

```bash
python3 run_scripts/compare_output_mlp.py --config tiny_mlp --batch 4
```

This recomputes the same forward pass in PyTorch from the provided checkpoint and compares it with
your simulator output. It reports the maximum absolute difference, whether the predicted classes
(argmax) match, and the accuracy against the ground-truth labels. It prints **PASS** or **FAIL**.
If the simulator ran on another input file, give it with `--input <file>`.

**PASS** needs all three: every probability within 1e-4 of the reference, the same predicted class,
and every logarithm of a probability within 1e-3 of the reference's (for the probabilities above
1e-30). The last check matters when the network is very sure of one class: the other probabilities
are then tiny, and a wrong result would hardly change them in absolute terms. A correct program is
far inside all three limits (float rounding gives differences around 1e-5).

It also prints whether each input image is inside the input range that the assignment description
defines (rule 3), e.g. `input range (rule 3): all 4 image(s) in range`. The check is only
information: it doesn't change PASS or FAIL. Use it if you test your program on inputs of your own:
an image reported outside the range is not one the grading uses.

> **Careful:** `compare_output_mlp.py` only reads the output file. If your run crashed, hung, or
> wrote only part of the output, the file may still hold a correct result from an earlier run, and
> the comparison will say PASS. Trust `score_mlp.py` below, which resets the output before every
> run.

### Score everything: `score_mlp.py`

This is **the same script used for grading**:

```bash
python3 run_scripts/score_mlp.py                              # all 30 cases
python3 run_scripts/score_mlp.py --config tiny_mlp --batch 4  # only some cases (debugging)
python3 run_scripts/score_mlp.py -j 4                         # limit parallel runs (default: up to 8)
python3 run_scripts/score_mlp.py --seed <seed>                # repeat a run's random inputs
```

For every case, it:

1. checks the case folder: `acc_config.yaml` ([§12.3](#123-acc_configyaml)), exactly W×H `core_<i>_insts.txt` files,
   `dram_map.yaml` `num_cores` and an entry with valid owners for every file your instructions name
   ([§12.2](#122-dram_mapyaml)), and the rules [below](#rules-checked-by-score_mlppy) (DRAM files and owners,
   `dram_map.yaml` fields, supported instructions);
2. runs the simulator (at most **1 hour** of wall-clock time per run; a longer run fails), checks
   that the hardware it reports (`[TB] hw: …`) is the one in `acc_config.yaml`, and reads the
   latency;
3. checks that the output file was written **by this run** and passes `compare_output_mlp.py`;
4. repeats steps 2–3 twice more, with other inputs in place of `in_B<batch>.bin`: other provided
   MNIST images (the last `<batch>` images of `in_B32.bin`, in reverse order), and **random images
   generated for this grading run** (every pixel a random value in [0, 1)). For these runs it uses
   a copy of your case folder in which every `in_B<batch>.bin` path points to the other input. Your
   own files are not changed.

**Every run must pass, and a case's latency must be the same on all three inputs.** A correct
program does the same work whatever the pixel values are, so its latency doesn't change. A program
that only works for the provided images (for example, one that skips pixels that are 0 in every
provided image, or neurons that happen to be 0 for them) fails here. The reported latency is the
one for `in_B<batch>.bin`. Each case runs three times, so a full grading run takes about three
times as long as one simulation of every case.

At the end it prints four tables, one cell per case: cores/latency, the knobs
(`mac_array/hbm_bytes_per_cycle/noc_bytes_per_cycle`), the hardware area, and the metric
(area × latency², lower is better) of every case that passes. A case that fails has no metric.
The assignment description explains the area and how the metric is used. Everything is also saved in a new folder `sim_logs/score_<timestamp>/`: `score.json` (the
results, each case's latency on every input, and the random inputs' `seed`), the inputs under
`inputs/`, the copies of your case folders used for the other inputs under `cases/`, and for each
case and input the simulator log (`.stdout`, `.stderr`), the output (`.out.bin`) and the comparison
(`.compare`). `score.json` also records each case's mesh, knobs, area and exact metric. To repeat a run with the same
random inputs, pass its seed with `--seed`.

Each case always writes the same output file, so run one `score_mlp.py` at a time (it already runs
several cases in parallel, see `-j`). A second one started while one is running prints
`Another score_mlp.py is running …` and waits for it. Don't run the simulator by hand on a case
that is being checked either.

> **Grading uses this script.** The TAs run an unmodified `score_mlp.py`, with the provided
> simulator and data, on the case folders you submit. Grading also runs your cases on a few more
> inputs; the assignment description says which. Run the script as often as you like, and organise
> your own work (scripts, extra runs, other inputs) however you want.

Example output (shortened):

```
config                        B1              B2   …             B32
tiny_mlp                 1c/7111         1c/7233   …       2c/34349
…
config                        B1              B2   …             B32
tiny_mlp               16/256/32       16/256/32   …      16/256/32
…
config                        B1              B2   …             B32
tiny_mlp                     896             896   …           1792
…
config                        B1              B2   …             B32
tiny_mlp              4.5307e+10      4.6875e+10   …      2.1143e+12
…
RESULT: all 30 cases PASS (same latency on all 3 inputs); each case's metric is in the last table
```

### Rules checked by `score_mlp.py`

`score_mlp.py` fails a case that breaks any of these rules:

- **Correct for every input in the range.** The output must be right for every input in the range
  that the assignment description defines, not only for the provided images, and the latency must
  not depend on the input values (step 4 above).
- **DRAM files.** Your instructions (`DMA DRAM read` and `Array`) may read only the provided input
  file `in_B<batch>.bin` and that config's provided `layer<N>_{weight,bias}.bin` files. The only
  file they may write is the output, `out_tensor/mlp/<config>_out_B<batch>.bin`, and the final
  result must be written there by a `DMA DRAM write`. Intermediate results stay on chip: they move
  between cores over the NoC, not through files in DRAM.
- **`acc_config.yaml`.** Exactly the five keys, plain positive integers, at most 1024 cores, knobs
  among their allowed values ([§12.3](#123-acc_configyaml)), and the simulator reports the same
  hardware.
- **`dram_map.yaml` fields.** Only `version`, `num_cores` and `entries`, and in each entry `path`,
  `owner`/`owners` and `kind: output`; one entry per `path`. The simulator's parser knows more
  fields (for other workloads); `score_mlp.py` rejects them.
- **DRAM ownership.** Every core that reads or writes a DRAM file is listed under that file's
  `owners` ([§12.2](#122-dram_mapyaml)).
- **Only supported instructions.** No instruction, mode, coordinate form or keyword from the
  not-supported list in [§12.1](#121-core_i_inststxt), and no `DMA NoC send` to the sending core.

What to submit and how the results are ranked are in the assignment description.

### Common error messages

| Message | Meaning |
|---|---|
| `[ERROR] Missing or invalid …/acc_config.yaml: <reason>` (`score_mlp.py`: `acc_config.yaml: <reason>`) | The case folder has no `acc_config.yaml`, or a key is missing, unknown, given twice or not an unquoted positive integer, or a knob isn't one of its allowed values ([§12.3](#123-acc_configyaml)). The reason says which |
| `score_mlp.py`: `the simulator ran with hardware '…' but acc_config.yaml says '…'` | The binary in `new_code/build/bin/` is out of date. Regenerate the testbench with the provided `gen_acc_from_case.sh` and rebuild ([§14](#14-generating-and-building-the-testbench)) |
| `bash: run_scripts/….sh: Permission denied` | The script lost its execute permission (this can happen when the archive is extracted with Windows tools). Run it as `bash run_scripts/….sh`, as written in this guide |
| `[ERROR] Run this from the repository root …` | You started the binary from another folder (e.g. `new_code/build/`). `cd` back to the repository root |
| `[ERROR] Missing instruction file: …/core_<i>_insts.txt` | Fewer `core_<i>_insts.txt` files than W × H |
| `[ERROR] Missing DRAM map: …/dram_map.yaml` | The case folder has no `dram_map.yaml` ([§10](#10-case-folders)) |
| `[ERROR] Could not read the case files in … (check dram_map.yaml): …` | `dram_map.yaml` isn't valid YAML or misses an entry; the text after the colon says what and where |
| `[ERROR] … starts with a UTF-8 byte-order mark (BOM)` | The file was saved as "UTF-8 with BOM" (some Windows editors, or Python's `encoding="utf-8-sig"`). Save it as plain UTF-8 |
| `Error: DRAMSim/do_read: read_data returned 0 element(s) … unreadable: <path>` | That file can't be read: a typo in the path, a path with `\`, or the provided data isn't in `new_code/DRAM_sim/DRAM_data/` |
| `score_mlp.py`: `provided data file(s) missing: …` | Provided files under `new_code/DRAM_sim/DRAM_data/` were moved or deleted. Extract the archive again into another folder (§2) and copy its `new_code/DRAM_sim/DRAM_data/` over yours |
| `score_mlp.py`: `path '…' contains '\'` / `is absolute` | Fix the path strings your generator writes ([§13](#13-writing-your-generator-script)) |
| `score_mlp.py`: `… is not supported in this assignment` / `dram_map.yaml … not allowed` / `reads file(s) other than …` / `writes file(s) other than the output file` | The case breaks a rule in [§15](#rules-checked-by-score_mlppy) |
| `score_mlp.py`: `core X reads or writes '…' but is not listed under its owner/owners` | Add core X to that file's `owners` in `dram_map.yaml` ([§12.2](#122-dram_mapyaml)) |
| `score_mlp.py`: `'…' has no entry in dram_map.yaml` / `needs owner: <core> or owners: [...]` | Add an entry for that exact path string, with owners among the mesh's cores ([§12.2](#122-dram_mapyaml)) |
| `score_mlp.py`: `with input mnist_alt (…)` / `with input random (…)` then a reason | The case passes on `in_B<batch>.bin` but not on another input: it depends on the values in the provided images, e.g. it skips pixels or neurons that are 0 only for them. The inputs and outputs of that run are in the log folder ([§15](#score-everything-score_mlppy)) |
| `score_mlp.py`: `the latency depends on the input values` | The same program took a different number of cycles on different inputs. Look for work that depends on the data |
| `Fatal: MainCtrl/DECODE: core X, …/core_X_insts.txt:<line>: …` | That line doesn't match the instruction grammar: misspelled opcode/mode, a missing or extra field. The message says which ([§12.1](#121-core_i_inststxt)) |
| `Fatal: NoCSim: node X sent packet P to node D, but this WxH mesh only has nodes 0..N-1` | A `DMA NoC send` names a destination core that doesn't exist in this case's mesh. Check the core IDs against `acc_config.yaml` ([§11](#11-choosing-the-hardware-mesh-and-knobs)) |
| `Fatal: DMA/REMOTE_DRAM: core X attempted a remote read …` | Core X uses `DMA DRAM read` on a file whose `dram_map.yaml` entry doesn't list X as an owner |
| `[CACHE-WREQ-MISMATCH] … write request and data disagree` (exit -6) | Usually a `DMA NoC recv` whose sizes multiply to a different number of elements than the matching `send` sent ([§12.1](#121-core_i_inststxt)) |
| `simulation failed (exit -8: SIGFPE …)` | The simulator hit a division by zero, usually from an instruction with a size or `dim` of 0 |
| `[CACHE-OOM] … Cache OOM` then `WATCHDOG EXPIRED` | A core's cache is full (2 MiB). Free data with the `*_reserved` / `truncate` flags |
| `[ARR-STUCK]`, `[VEC-STUCK]`, `[STALL0] stuck on inst[n]` then `WATCHDOG EXPIRED` | A unit is waiting for data that never arrives: a `recv` without a matching `send`, a wrong packet ID or size, or a data ID that was never produced (or was already freed). Also check every multicast `send` whose last core is 0 or 1, and the order of your DMA instructions (one starts at a time, at most 4 waiting `recv`s, at most 8 queued instructions per unit; [§12.1](#121-core_i_inststxt)) |
| `[FAIL] Output values are all finite` | Part of the output was never written, e.g. wrong row/column range in `DMA DRAM write`, or a Vector `dim` that's too small |
