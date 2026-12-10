"""score_mlp.py — runs every MLP case and computes each case's grading metric.

For each of the 5 configs x 6 batch sizes (30 cases) this script:
  1. checks the case folder (acc_config.yaml: mesh size, at most MAX_CORES
     cores, and hardware knobs with their allowed values, one core_<i>_insts.txt per core,
     dram_map.yaml num_cores) and the assignment's rules:
     instructions read only the provided input/weight files and write only
     the output file, dram_map.yaml has exactly one entry (owners among the
     mesh's cores) for every file the instructions name and uses only
     path/owner/owners/kind, and no Vector mode from the not-allowed list
     (MoE routing, quantization) is used;
  2. runs new_code/build/bin/<config>_Acc on it, checks that the hardware
     the testbench reports ("[TB] hw: ...") is the one in acc_config.yaml,
     and reads the latency (cycles) from its "done at ... (N cycles)" line;
  3. checks that the output file (reset to NaN before the run) was fully
     written by this run and passes run_scripts/compare_output_mlp.py;
  4. repeats 2-3 with two other inputs in place of in_B<batch>.bin: other
     provided MNIST images (the last <batch> images of in_B32.bin, in
     reverse order) and random images generated for this grading run. The
     program has to be correct for any input, and its latency must be the
     same for all of them.

Every case that passes gets its own metric (lower is better); a case that
fails has none:

    core_area  = 256 + mac_array^2 + hbm_bytes_per_cycle + 4 * noc_bytes_per_cycle
                 (CORE_AREA; the knobs of that case's acc_config.yaml)
    area       = cores * core_area                (cores = width * height)
    metric     = area * latency^2

Usage:
    python3 run_scripts/score_mlp.py                   # all 30 cases
    python3 run_scripts/score_mlp.py -j 4              # 4 cases in parallel
    python3 run_scripts/score_mlp.py --inst-root /path/to/inst_gen
                                                       # grade case folders elsewhere
    python3 run_scripts/score_mlp.py --config tiny_mlp --batch 1,4
                                                       # only these cases
    python3 run_scripts/score_mlp.py --seed 1234       # repeat a run's random inputs
                                                       # (seed in score.json)
"""
import argparse
import concurrent.futures
import datetime
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import yaml


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA = os.path.join(_REPO_ROOT, "new_code", "DRAM_sim", "DRAM_data")

ALL_CONFIGS = ["tiny_mlp", "small_mlp", "medium_mlp", "large_mlp", "extra_large_mlp"]
ALL_BATCHES = [1, 2, 4, 8, 16, 32]
IN_DIM = 784
NUM_CLASSES = 10

# The testbench's own lines start at the beginning of a line; the last one counts.
_DONE_RE = re.compile(r"^\[TB\] All (\d+) cores .* done at .* \((\d+) cycles\)$", re.M)
_CHECKS_RE = re.compile(r"^\[TB\] (\d+) checks, (\d+) failures$", re.M)
_CORE_FILE_RE = re.compile(r"^core_(\d+)_insts\.txt$")
# Simulator lines that say why a run stopped. "Fatal: ..." / "Error: ..." (SystemC, e.g.
# MainCtrl/DECODE, NoC destination out of range, an unreadable DRAM file) and the testbench's
# "[FAIL] ..." / "[ERROR] ..." lines, plus unit messages such as "[CACHE-WREQ-MISMATCH] ...".
_FAIL_PREFIXES = ("[FAIL] ", "[ERROR] ", "Fatal: ", "Error: ")
_UNIT_ERROR_RE = re.compile(r"^\[[A-Z0-9_-]*(MISMATCH|ERROR|FATAL)[A-Z0-9_-]*\]")
_SIGNAL_HINTS = {
    "SIGFPE": "arithmetic error in the simulator, usually an instruction with a size or dim of 0",
    "SIGSEGV": "the simulator crashed, usually on an out-of-range size or index",
}
# What some unit messages usually mean in this assignment.
_MESSAGE_HINTS = {
    "CACHE-WREQ-MISMATCH": "usually a DMA NoC recv whose size differs from the size of the matching send",
}

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_output_mlp  # noqa: E402  (same folder; provides the PyTorch reference)

# A random input must not have a near-tie between the two most likely classes of any image: the
# check also compares the predicted class, which a near-tie would make depend on rounding.
MIN_TOP2_MARGIN = 1e-3
INPUT_LABELS = ("provided", "mnist_alt", "random")

# Vector modes the simulator accepts (they serve other workloads) but this assignment does not
# allow: MoE routing (TOP_K, SPARSE_GATE) and the quantization family. Their timing model does
# not apply to these MLPs, so a mapping using them would not be comparable with the others.
# Instructions the simulator decodes but this assignment doesn't support (they exist for other
# workloads: MoE routing, quantization, attention, LLM layers). USER_GUIDE.md §12.1 lists what is
# supported; keep the two in sync.
NOT_ALLOWED_VECTOR_MODES = ("TOP_K", "SPARSE_GATE", "REDUCE_MAX_ABS", "QUANTIZE_DEQUANT_Q8_0",
                            "QUANTIZE_DEQUANT_Q8_0_EXT_SCALE", "QUANTIZE_DEQUANT_Q8_0_BOUNDARY_FIX",
                            "SWIGLU", "ROPE", "RMS", "RMSNORM")
NOT_ALLOWED_ARRAY_MODES = ("QK", "SV", "DOT_PRODUCT")
NOT_ALLOWED_KEYWORDS = ("rename", "newids")     # zero-copy renames of other workloads
# dram_map.yaml keys this assignment allows (the simulator parses more, for other workloads).
ALLOWED_MAP_KEYS = ("version", "num_cores", "entries")
ALLOWED_ENTRY_KEYS = ("path", "owner", "owners", "kind")
# acc_config.yaml: the mesh size and the hardware knobs, all required. The allowed knob values
# are the testbench's HW_KNOB_VALUES (run_scripts/gen_acc_from_case.sh) and gen_acc_config.sh's
# checks; keep all three in sync.
HW_KNOBS = {
    "mac_array":           (4, 8, 16, 32, 64),
    "hbm_bytes_per_cycle": (32, 64, 128, 256),
    "noc_bytes_per_cycle": (8, 16, 32, 64),
}
CASE_CONFIG_KEYS = ("width", "height") + tuple(HW_KNOBS)
# Largest mesh allowed: width * height cores. Same limit in the testbench and gen_acc*.sh.
MAX_CORES = 1024
# Hardware area of one core in the metric (a model, not a real area): base + mac * mac_array^2
# + hbm * hbm_bytes_per_cycle + noc * noc_bytes_per_cycle (a router drives up to 4 links).
# 896 for the default 16/256/32.
CORE_AREA = {"base": 256, "mac": 1, "hbm": 1, "noc": 4}
# The hardware the testbench actually built ("[TB] hw: ..."); it must match acc_config.yaml.
_HW_RE = re.compile(r"^\[TB\] hw: (.*)$", re.M)


def layer_dims(config):
    path = os.path.join(_DATA, "model_weight", "5mlp_weight", config, "config.json")
    with open(path) as f:
        hidden = json.load(f)[config]["hidden_layers_dims"]
    return [IN_DIM] + hidden + [NUM_CLASSES]


def output_path(config, batch):
    return os.path.join(_DATA, "out_tensor", "mlp", f"{config}_out_B{batch}.bin")


def provided_files(config, batch):
    """Files a case may read without writing them first."""
    files = {os.path.join(_DATA, "in_tensor", "mlp", f"in_B{batch}.bin")}
    weight_dir = os.path.join(_DATA, "model_weight", "mlp_bin", config)
    for n in range(len(layer_dims(config)) - 1):
        for kind in ("weight", "bias"):
            files.add(os.path.join(weight_dir, f"layer{n}_{kind}.bin"))
    return {os.path.realpath(f) for f in files}


class _TagAwareLoader(yaml.SafeLoader):
    """SafeLoader whose scalar nodes record whether the file gave them an explicit tag
    (e.g. `!!int 16`): the testbench (yaml-cpp) does not take such a value as a plain integer."""
    def compose_scalar_node(self, anchor):
        explicit = self.peek_event().tag is not None
        node = super().compose_scalar_node(anchor)
        node.explicit_tag = explicit
        return node


def read_case_config(case_dir):
    """A case's acc_config.yaml (block YAML or JSON): exactly the keys of CASE_CONFIG_KEYS, each
    once, every value a plain (unquoted) positive decimal integer, width * height <= MAX_CORES,
    and the hardware knobs among HW_KNOBS. The same rules as the testbench (run_scripts/gen_acc_from_case.sh,
    read_case_config). Values are read from the scalar's text, as the testbench does, so a
    YAML-1.1 reading such as 010 = 8 (octal) never applies. Returns {key: int}."""
    example = ", ".join(f"'{k}: {v}'" for k, v in zip(CASE_CONFIG_KEYS, (4, 2, 16, 256, 32)))
    with open(os.path.join(case_dir, "acc_config.yaml"), encoding="utf-8") as f:
        node = yaml.compose(f, Loader=_TagAwareLoader)
    if not isinstance(node, yaml.MappingNode):
        raise ValueError(f"must be a mapping with the top-level keys {', '.join(CASE_CONFIG_KEYS)} "
                         f"(e.g. {example})")
    cfg = {}
    for k, v in node.value:
        key = k.value if isinstance(k, yaml.ScalarNode) else ""
        if key not in CASE_CONFIG_KEYS:
            raise ValueError(f"unknown key '{key}' (allowed: {', '.join(CASE_CONFIG_KEYS)})")
        if key in cfg:
            raise ValueError(f"key '{key}' appears more than once")
        # style None = plain scalar; a quoted "4" is a string, not a number.
        plain = isinstance(v, yaml.ScalarNode) and v.style is None and not v.explicit_tag
        text = v.value if plain else ""
        if not re.fullmatch(r"[0-9]{1,9}", text) or int(text) <= 0:
            raise ValueError(f"'{key}' must be a positive integer (unquoted)")
        cfg[key] = int(text)
    for key in CASE_CONFIG_KEYS:
        if key not in cfg:
            raise ValueError(f"missing top-level '{key}' (expected e.g. {example})")
    if cfg["width"] * cfg["height"] > MAX_CORES:
        raise ValueError(f"width x height = {cfg['width']}x{cfg['height']} = "
                         f"{cfg['width'] * cfg['height']} cores; at most {MAX_CORES} are allowed")
    for key, allowed in HW_KNOBS.items():
        if cfg[key] not in allowed:
            raise ValueError(f"'{key}' must be one of {', '.join(map(str, allowed))} "
                             f"(got {cfg[key]})")
    return cfg


def hw_line(cfg):
    """The testbench's "[TB] hw: ..." line for this acc_config.yaml."""
    return (f"mesh={cfg['width']}x{cfg['height']} mac_array={cfg['mac_array']} "
            f"hbm_bytes_per_cycle={cfg['hbm_bytes_per_cycle']} "
            f"noc_bytes_per_cycle={cfg['noc_bytes_per_cycle']}")


def input_path(batch):
    return os.path.join(_DATA, "in_tensor", "mlp", f"in_B{batch}.bin")


def reference_files(config):
    """Provided files the check scripts themselves need (not read by the simulator)."""
    return [os.path.join(_DATA, "model_weight", "5mlp_weight", config, f"{config}_mlp_model.pth"),
            input_path(max(ALL_BATCHES))]       # source of the other MNIST inputs


def check_provided_data(config, batch):
    """The provided DRAM_data files must be in place before anything else can work."""
    missing = sorted(f for f in list(provided_files(config, batch)) + reference_files(config)
                     if not os.path.isfile(f))
    if missing:
        rel = [os.path.relpath(f, _REPO_ROOT) for f in missing]
        return (f"provided data file(s) missing: {rel[:3]}{' ...' if len(rel) > 3 else ''} -- "
                f"they are part of the repository archive: extract it again into another folder "
                f"(USER_GUIDE.md §2) and copy its new_code/DRAM_sim/DRAM_data/ over yours")
    return None


def check_path_token(path, where):
    """DRAM file paths must be repository-root-relative and use '/'."""
    if "\\" in path:
        return (f"{where}: path '{path}' contains '\\'. Use '/' as the separator (on Windows, "
                f"build paths with '/' or posixpath.join, not os.path.join)")
    if os.path.isabs(path) or re.match(r"^[A-Za-z]:", path):
        return (f"{where}: path '{path}' is absolute. Write it relative to the repository root, "
                f"e.g. new_code/DRAM_sim/DRAM_data/in_tensor/mlp/in_B1.bin")
    return None


def inst_tokens(line):
    """The tokens of one instruction line exactly as the simulator decodes them (MainCtrl.cpp):
    a '#' at the start of the line or after whitespace starts a comment, and tokens are
    separated by ASCII whitespace. Comment text must never count as part of the instruction."""
    line = re.split(r"(?:^|(?<=[ \t\n\v\f\r]))#", line, maxsplit=1)[0]
    return [t for t in re.split(r"[ \t\n\v\f\r]+", line) if t]


def array_reads_dram(tok):
    """An Array instruction reads its layer_name file unless it takes the weight from the cache
    (`wsrc cache ...`, a keyword after the coordinates)."""
    return "wsrc" not in tok[3:]


def not_supported(tok):
    """The not-supported instruction (as text) in one tokenised line, or None."""
    op = tok[0].upper()
    if op == "VECTOR" and len(tok) > 1:
        mode = tok[1].upper()
        if mode in NOT_ALLOWED_VECTOR_MODES:
            return f"Vector {tok[1]}"
        # SOFTMAX with an attention sink: a nonzero w_id or w_reserved (fields 4 and 7)
        if mode == "SOFTMAX" and len(tok) > 7 and (tok[4] != "0" or tok[7] != "0"):
            return "Vector SOFTMAX with an attention sink (w_id and w_reserved must be 0)"
    if op == "ARRAY" and len(tok) > 3:
        if tok[1].upper() in NOT_ALLOWED_ARRAY_MODES:
            return f"Array {tok[1]}"
        if tok[3] == "tensor":
            return "Array with the 'tensor' coordinates (use 'index')"
    if tok[0] == "DMA" and len(tok) > 4 and tok[1] == "DRAM" and tok[4] == "tensor":
        return "DMA DRAM with the 'tensor' coordinates (use 'index')"
    if tok[0] == "DMA" and len(tok) > 2 and tok[1] == "Cache" and tok[2] == "mc":
        return "DMA Cache mc"
    if tok[0] == "DMA" and len(tok) > 2 and tok[1] == "DRAM" and tok[2] == "write" and "pad" in tok:
        return "'pad' on a DMA DRAM write (pad is for reads only)"
    for k in NOT_ALLOWED_KEYWORDS:
        if k in tok[1:]:
            return f"the '{k}' keyword"
    return None


def check_case_files(config, batch, case_dir):
    """Static checks. Returns (acc_config.yaml as a dict or None, error message or None)."""
    if not os.path.isdir(case_dir):
        root = os.path.dirname(os.path.dirname(case_dir))
        hint = (" (--inst-root takes the folder that contains MLP_<config>/B<batch>/, not a case "
                "folder itself)" if os.path.isfile(os.path.join(root, "core_0_insts.txt")) else "")
        return None, f"case folder missing: {case_dir}{hint}"
    if not os.path.isfile(os.path.join(case_dir, "acc_config.yaml")):
        return None, (f"acc_config.yaml missing in {case_dir} (your generator writes it, with the "
                      f"mesh size and the hardware knobs; USER_GUIDE.md §12.3)")
    try:
        cfg = read_case_config(case_dir)
    except (OSError, ValueError, yaml.YAMLError) as e:
        return None, f"acc_config.yaml: {e}"
    num_cores = cfg["width"] * cfg["height"]

    core_ids = set()
    for name in os.listdir(case_dir):
        m = _CORE_FILE_RE.match(name)
        if m:
            core_ids.add(int(m.group(1)))
    if core_ids != set(range(num_cores)):
        missing = sorted(set(range(num_cores)) - core_ids)
        extra = sorted(core_ids - set(range(num_cores)))
        return cfg, (f"core_<i>_insts.txt must be exactly i=0..{num_cores - 1} "
                           f"for a {w}x{h} mesh (missing {missing[:5]}, extra {extra[:5]})")

    # Instruction paths first: a Windows backslash path also breaks the YAML
    # parse of dram_map.yaml below, with a much less helpful message.
    path_tokens = []
    for i in range(num_cores):
        name = f"core_{i}_insts.txt"
        with open(os.path.join(case_dir, name), "rb") as f:
            if f.read(3) == b"\xef\xbb\xbf":
                return cfg, (f"{name} starts with a UTF-8 byte-order mark (BOM); save it as "
                                   f"plain UTF-8 without BOM (in Python: encoding=\"utf-8\")")
        with open(os.path.join(case_dir, name), encoding="utf-8", errors="replace") as f:
            for ln, line in enumerate(f, 1):
                tok = inst_tokens(line)
                if not tok:
                    continue
                if tok[0] == "DMA" and len(tok) > 3 and tok[1] == "DRAM":
                    path_tokens.append((tok[3], f"{name}:{ln}"))
                elif tok[0].upper() == "ARRAY" and len(tok) > 2 and array_reads_dram(tok):
                    path_tokens.append((tok[2], f"{name}:{ln}"))
    for path, where in path_tokens:
        err = check_path_token(path, where)
        if err:
            return cfg, err

    try:
        with open(os.path.join(case_dir, "dram_map.yaml"), encoding="utf-8", errors="replace") as f:
            text = f.read()
        dram_map = yaml.safe_load(text) or {}
    except OSError as e:
        return cfg, f"dram_map.yaml: {e}"
    except yaml.YAMLError as e:
        hint = (" (it contains '\\': use '/' as the path separator)" if "\\" in text else "")
        return cfg, f"dram_map.yaml is not valid YAML{hint}: {e}"
    if not isinstance(dram_map, dict):
        return cfg, "dram_map.yaml must be a mapping (version/num_cores/entries)"
    if dram_map.get("num_cores") != num_cores:
        return cfg, (f"dram_map.yaml num_cores={dram_map.get('num_cores')} "
                           f"!= width*height={num_cores}")
    extra = sorted(str(k) for k in dram_map if k not in ALLOWED_MAP_KEYS)
    if extra:
        return cfg, (f"dram_map.yaml: key(s) {extra} not allowed "
                           f"(only {', '.join(ALLOWED_MAP_KEYS)}; see USER_GUIDE.md §15, 'Rules checked by score_mlp.py')")
    for e in dram_map.get("entries") or []:
        if not isinstance(e, dict):
            continue
        extra = sorted(str(k) for k in e if k not in ALLOWED_ENTRY_KEYS)
        if extra:
            return cfg, (f"dram_map.yaml entry {e.get('path')!r}: field(s) {extra} not allowed "
                               f"(only {', '.join(ALLOWED_ENTRY_KEYS)}; see USER_GUIDE.md §15, 'Rules checked by score_mlp.py')")
        if "kind" in e and e["kind"] != "output":
            return cfg, (f"dram_map.yaml entry {e.get('path')!r}: kind {e['kind']!r} not allowed "
                               f"(the only kind is 'output', for the output file)")
    for e in dram_map.get("entries") or []:
        if isinstance(e, dict) and isinstance(e.get("path"), str):
            err = check_path_token(e["path"], "dram_map.yaml")
            if err:
                return cfg, err
    entry_paths = set()
    owners_of = {}
    for e in dram_map.get("entries") or []:
        if not isinstance(e, dict) or not isinstance(e.get("path"), str):
            return cfg, f"dram_map.yaml: every entry needs a path string (got {e!r})"
        if e["path"] in entry_paths:
            # The simulator keeps only the first entry of a path: list every owner in that one.
            return cfg, (f"dram_map.yaml: {e['path']!r} has more than one entry; give each file one "
                         f"entry and list all its owners there (owners: [...])")
        entry_paths.add(e["path"])
        owners = [e["owner"]] if "owner" in e else e.get("owners")
        if "owner" in e and "owners" in e:
            return cfg, f"dram_map.yaml entry {e['path']!r}: use either owner or owners, not both"
        if (not isinstance(owners, list) or not owners
                or any(type(o) is not int or not 0 <= o < num_cores for o in owners)):
            return cfg, (f"dram_map.yaml entry {e['path']!r}: needs owner: <core> or "
                               f"owners: [<core>, ...] with cores 0..{num_cores - 1}")
        owners_of.setdefault(e["path"], set()).update(owners)
    for path, where in path_tokens:
        if path not in entry_paths:
            return cfg, (f"{where}: '{path}' has no entry in dram_map.yaml (every file named in "
                               f"a DMA DRAM or Array instruction needs one, with exactly the same "
                               f"path string; see USER_GUIDE.md §12.2)")

    reads, writes = set(), set()
    for i in range(num_cores):
        # Only the ASCII instruction tokens matter here; comments may be in any
        # encoding (e.g. Big5/CP950 from a Windows editor), which the simulator
        # ignores too, so undecodable bytes must not abort the check.
        with open(os.path.join(case_dir, f"core_{i}_insts.txt"), encoding="utf-8",
                  errors="replace") as f:
            for line in f:
                tok = inst_tokens(line)
                if not tok:
                    continue
                err = not_supported(tok)
                if err:
                    return cfg, (f"core_{i}_insts.txt: {err} is not supported in this assignment "
                                 f"(see USER_GUIDE.md §12.1 and §15, 'Rules checked by score_mlp.py')")
                if tok[0] == "DMA" and len(tok) > 5 and tok[1] == "NoC" and tok[2] == "send":
                    dests = tok[5:]
                    try:
                        dests = [int(d) for d in dests]
                    except ValueError:
                        dests = []                  # the simulator rejects the line anyway
                    if len(dests) >= 2 and dests[-1] in (0, 1):
                        dests = dests[:-1]          # the trailing truncate flag
                    if i in dests:
                        return cfg, (f"core_{i}_insts.txt: core {i} sends a NoC packet to itself, which is "
                                     f"not supported in this assignment (use DMA Cache copy; see "
                                     f"USER_GUIDE.md §12.1 and §15, 'Rules checked by score_mlp.py')")
                touched = None
                if tok[0] == "DMA" and len(tok) > 3 and tok[1] == "DRAM":
                    touched = tok[3]
                    (reads if tok[2] == "read" else writes).add(os.path.realpath(os.path.join(_REPO_ROOT, touched)))
                elif tok[0].upper() == "ARRAY" and len(tok) > 2 and array_reads_dram(tok):
                    # With `wsrc cache`, the weight comes from the cache and the
                    # simulator never opens layer_name, so it may be a placeholder.
                    touched = tok[2]
                    reads.add(os.path.realpath(os.path.join(_REPO_ROOT, touched)))
                if touched is not None and i not in owners_of.get(touched, ()):
                    return cfg, (f"core_{i}_insts.txt: core {i} reads or writes '{touched}' but is not "
                                 f"listed under its owner/owners in dram_map.yaml (every core that "
                                 f"touches a DRAM file must own it; see USER_GUIDE.md §12.2)")

    allowed = provided_files(config, batch)
    out = os.path.realpath(output_path(config, batch))
    rel = lambda paths: [os.path.relpath(x, _REPO_ROOT) for x in paths[:3]]
    bad_reads = sorted(reads - allowed)
    if bad_reads:
        return cfg, (f"reads file(s) other than the provided input/weights: {rel(bad_reads)} "
                           f"(intermediate results move between cores over the NoC, not through DRAM files)")
    bad_writes = sorted(writes & allowed)
    if bad_writes:
        return cfg, f"overwrites provided input/weight files: {rel(bad_writes)}"
    bad_writes = sorted(writes - {out})
    if bad_writes:
        return cfg, (f"writes file(s) other than the output file: {rel(bad_writes)} "
                           f"(the only DMA DRAM write target is {os.path.relpath(out, _REPO_ROOT)})")
    if out not in writes:
        return cfg, f"no DMA DRAM write to the required output file {output_path(config, batch)}"
    return cfg, None


def run_case(config, batch, inst_root, log_dir, timeout):
    result = {"config": config, "batch": batch, "cores": None, "hw": None, "area": None, "latency": None,
              "metric": None, "status": "FAIL", "reason": None}
    # Anything unexpected in one case (a malformed file, ...) fails that case
    # only, instead of aborting the whole grading run with a traceback.
    try:
        return _run_case(config, batch, inst_root, log_dir, timeout, result)
    except Exception as e:
        result["status"] = "FAIL"
        result["reason"] = f"could not check this case: {type(e).__name__}: {e}"
        return result


def _run_case(config, batch, inst_root, log_dir, timeout, result):
    case_dir = os.path.join(inst_root, f"MLP_{config}", f"B{batch}")

    err = check_provided_data(config, batch)
    if err:
        result["reason"] = err
        return result

    cfg, err = check_case_files(config, batch, case_dir)
    if cfg:
        num_cores = cfg["width"] * cfg["height"]
        result["cores"] = num_cores
        result["hw"] = {k: cfg[k] for k in CASE_CONFIG_KEYS}
        result["area"] = num_cores * core_area(cfg)
    if err:
        result["reason"] = err
        return result

    binary = os.path.join(_REPO_ROOT, "new_code", "build", "bin", f"{config}_Acc")
    if not os.access(binary, os.X_OK):
        result["reason"] = (f"{binary} not built (run_scripts/gen_acc_from_case.sh "
                            f"{ALL_CONFIGS.index(config)}, then build {config}_Acc)")
        return result

    # The case as it is (it reads in_B<batch>.bin), then the other inputs, each with a copy of
    # the case folder whose in_B<batch>.bin paths point at that input.
    latencies = {}
    for label in INPUT_LABELS:
        in_file = os.path.join(log_dir, "inputs", f"B{batch}_{label}.bin")
        if label == "provided":
            run_dir = case_dir
        else:
            run_dir = os.path.join(log_dir, "cases", f"{config}_B{batch}_{label}")
            copy_case_with_input(case_dir, run_dir, num_cores, batch, in_file)
        latency, reason = run_once(config, batch, binary, run_dir, in_file, cfg,
                                   os.path.join(log_dir, f"{config}_B{batch}_{label}"), timeout)
        if reason:
            result["reason"] = (reason if label == "provided" else
                                f"with input {label} ({os.path.relpath(in_file, _REPO_ROOT)}): {reason}")
            return result
        latencies[label] = latency
    result["latencies"] = latencies
    if len(set(latencies.values())) != 1:
        result["reason"] = (f"the latency depends on the input values ({latencies}); the program "
                            f"must do the same work for every input")
        return result
    result["latency"] = latencies["provided"]
    result["metric"] = result["area"] * result["latency"] ** 2
    result["status"] = "PASS"
    return result


def write_inputs(batches, seed, in_dir):
    """For each batch size: the provided input, other provided MNIST images (the last <batch>
    images of in_B32.bin, in reverse order) and random images with values in [0, 1) (every pixel
    nonzero). A random image is drawn again while any config's two most likely classes for it
    are too close."""
    os.makedirs(in_dir, exist_ok=True)
    pool = np.fromfile(input_path(max(ALL_BATCHES)), dtype=np.float32).reshape(-1, IN_DIM)
    # Missing provided files are reported per case (check_provided_data); skip what can't be made.
    configs = [c for c in ALL_CONFIGS if all(os.path.isfile(f) for f in reference_files(c))]
    if not os.path.isfile(input_path(max(ALL_BATCHES))) or not configs:
        return
    for b in batches:
        if not os.path.isfile(input_path(b)):
            continue
        shutil.copyfile(input_path(b), os.path.join(in_dir, f"B{b}_provided.bin"))
        pool[::-1][:b].tofile(os.path.join(in_dir, f"B{b}_mnist_alt.bin"))
        rng = np.random.default_rng([seed, b])
        x = rng.random((b, IN_DIM), dtype=np.float32)
        for _ in range(100):
            bad = np.zeros(b, dtype=bool)
            for c in configs:
                p = np.sort(compare_output_mlp.pytorch_reference(c, b, x=x), axis=1)
                bad |= p[:, -1] - p[:, -2] < MIN_TOP2_MARGIN
            if not bad.any():
                break
            x[bad] = rng.random((int(bad.sum()), IN_DIM), dtype=np.float32)
        x.tofile(os.path.join(in_dir, f"B{b}_random.bin"))


def copy_case_with_input(case_dir, dst, num_cores, batch, in_file):
    """Copy the case folder to dst, with every reference to in_B<batch>.bin (in the instructions
    and in dram_map.yaml) pointing at in_file instead. Nothing else changes."""
    orig = os.path.realpath(input_path(batch))
    new = os.path.relpath(in_file, _REPO_ROOT).replace(os.sep, "/")
    is_input = lambda p: os.path.realpath(os.path.join(_REPO_ROOT, p)) == orig
    shutil.copytree(case_dir, dst)
    for i in range(num_cores):
        name = f"core_{i}_insts.txt"
        with open(os.path.join(case_dir, name), "rb") as f:
            lines = f.read().split(b"\n")
        for n, raw in enumerate(lines):
            tok = inst_tokens(raw.decode("utf-8", errors="replace"))
            if not tok:
                continue
            pos = None
            if tok[0] == "DMA" and len(tok) > 3 and tok[1] == "DRAM":
                pos = 3
            elif tok[0].upper() == "ARRAY" and len(tok) > 2:
                pos = 2
            if pos is not None and is_input(tok[pos]):
                # Rebuild the line from its tokens (the path token is replaced; the
                # simulator splits on whitespace, so the spacing doesn't matter).
                tok[pos] = new
                lines[n] = " ".join(tok).encode()
        with open(os.path.join(dst, name), "wb") as f:
            f.write(b"\n".join(lines))
    with open(os.path.join(case_dir, "dram_map.yaml"), encoding="utf-8", errors="replace") as f:
        dram_map = yaml.safe_load(f)
    for e in dram_map.get("entries") or []:
        if is_input(e["path"]):
            e["path"] = new
    with open(os.path.join(dst, "dram_map.yaml"), "w") as f:
        yaml.safe_dump(dram_map, f, sort_keys=False)


def failure_details(rc, out_log, err_log):
    """Why a run stopped: the simulator's error lines, else the signal that killed it."""
    lines = (out_log + "\n" + err_log).splitlines()
    msgs = [l[7:] if l.startswith("[FAIL] ") else l for l in lines
            if l.startswith(_FAIL_PREFIXES) or _UNIT_ERROR_RE.match(l)]
    if rc < 0:
        try:
            name = signal.Signals(-rc).name
        except ValueError:
            name = f"signal {-rc}"
        if name in _SIGNAL_HINTS:
            msgs.append(f"{name}: {_SIGNAL_HINTS[name]}")
        elif not msgs:
            msgs.append(name)
    msgs += [f"({hint})" for tag, hint in _MESSAGE_HINTS.items() if any(tag in m for m in msgs)]
    return "; ".join(dict.fromkeys(m.strip() for m in msgs))


def run_once(config, batch, binary, case_dir, in_file, cfg, stem, timeout):
    """One simulation of case_dir plus the output check. Returns (latency, None) or (None, reason)."""
    out_file = output_path(config, batch)
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    # Reset the output to NaN so that any element this run does not write
    # (left over from an earlier run) fails the finite/compare checks.
    np.full((batch, NUM_CLASSES), np.nan, dtype=np.float32).tofile(out_file)
    logs = f"see {stem}.stdout / .stderr"
    start = time.time()
    try:
        with open(stem + ".stdout", "w") as so, open(stem + ".stderr", "w") as se:
            proc = subprocess.run([binary, case_dir, out_file, str(batch), str(NUM_CLASSES)],
                                  cwd=_REPO_ROOT, stdout=so, stderr=se, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"wall-clock timeout after {timeout}s ({logs})"
    with open(stem + ".stderr", encoding="utf-8", errors="replace") as f:
        log = f.read()

    if "WATCHDOG EXPIRED" in log:
        return None, f"simulation watchdog expired (likely deadlock, {logs})"
    done = ([None] + list(_DONE_RE.finditer(log)))[-1]
    checks = ([None] + list(_CHECKS_RE.finditer(log)))[-1]
    if proc.returncode != 0 or not done or not checks or checks.group(2) != "0":
        with open(stem + ".stdout", encoding="utf-8", errors="replace") as f:
            out_log = f.read()
        details = failure_details(proc.returncode, out_log, log)
        return None, (f"simulation failed (exit {proc.returncode}"
                      f"{': ' + details if details else ''}, {logs})")
    num_cores = cfg["width"] * cfg["height"]
    if int(done.group(1)) != num_cores:
        return None, f"simulated {done.group(1)} cores, expected {num_cores}"
    # The testbench and this script read acc_config.yaml separately: the hardware simulated
    # must be the one this script checked (and reports).
    hw = ([None] + list(_HW_RE.finditer(log)))[-1]
    if not hw or hw.group(1) != hw_line(cfg):
        return None, (f"the simulator ran with hardware "
                      f"'{hw.group(1) if hw else '(not reported)'}' but acc_config.yaml says "
                      f"'{hw_line(cfg)}' (rebuild {config}_Acc from the provided "
                      f"run_scripts/gen_acc_from_case.sh, {logs})")
    if not os.path.exists(out_file) or os.path.getmtime(out_file) < start:
        return None, "output file was not written by this run"
    shutil.copyfile(out_file, stem + ".out.bin")

    cmp = subprocess.run([sys.executable, os.path.join(_REPO_ROOT, "run_scripts", "compare_output_mlp.py"),
                          "--config", config, "--batch", str(batch), "--input", in_file],
                         cwd=_REPO_ROOT, capture_output=True, text=True)
    with open(stem + ".compare", "w") as f:
        f.write(cmp.stdout + cmp.stderr)
    if cmp.returncode != 0:
        return None, f"output does not match the PyTorch reference (see {stem}.compare)"
    return int(done.group(2)), None


def short_hw(hw, mesh=True):
    """A case's hardware in a few characters: [WxH ]mac/hbm/noc."""
    s = f"{hw['mac_array']}/{hw['hbm_bytes_per_cycle']}/{hw['noc_bytes_per_cycle']}"
    return f"{hw['width']}x{hw['height']} {s}" if mesh else s


def core_area(hw):
    """Hardware area of one core of a case (integers, so the metric stays exact)."""
    return (CORE_AREA["base"] + CORE_AREA["mac"] * hw["mac_array"] ** 2
            + CORE_AREA["hbm"] * hw["hbm_bytes_per_cycle"] + CORE_AREA["noc"] * hw["noc_bytes_per_cycle"])


def parse_list(value, allowed, cast):
    items = [cast(v) for v in value.split(",")]
    for v in items:
        if v not in allowed:
            raise SystemExit(f"unknown value '{v}', must be one of {allowed}")
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="comma-separated subset of configs (debugging only)")
    ap.add_argument("--batch", help="comma-separated subset of batch sizes (debugging only)")
    ap.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1),
                    help="cases to run in parallel (default: min(8, CPUs))")
    ap.add_argument("--inst-root", default=os.path.join(_REPO_ROOT, "inst_gen"),
                    help="folder holding the MLP_<config>/B<batch> case folders (default: inst_gen/)")
    ap.add_argument("--timeout", type=int, default=3600,
                    help="wall-clock seconds allowed per run (default: 3600)")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed of the random inputs (default: a new one each time)")
    args = ap.parse_args()
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little")

    configs = parse_list(args.config, ALL_CONFIGS, str) if args.config else ALL_CONFIGS
    batches = parse_list(args.batch, ALL_BATCHES, int) if args.batch else ALL_BATCHES

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # A new folder for every grading run, also when two start in the same second.
    for n in range(1, 1000):
        log_dir = os.path.join(_REPO_ROOT, "sim_logs", f"score_{stamp}" + (f"_{n}" if n > 1 else ""))
        try:
            os.makedirs(log_dir)
            break
        except FileExistsError:
            continue
    # Each case writes its own fixed output file, so two grading runs at the same time would
    # overwrite each other's outputs: a second run waits for the first one.
    lock = open(os.path.join(_REPO_ROOT, "sim_logs", ".score.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Another score_mlp.py is running in this repository (both would write the same output "
              "files). Waiting for it to finish ...", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
    except OSError:
        pass                              # file system without locks: don't wait
    print(f"Running {len(configs) * len(batches)} cases from {args.inst_root}, "
          f"{args.jobs} at a time, each on 3 inputs ({', '.join(INPUT_LABELS)}). Logs: {log_dir}")
    try:
        write_inputs(batches, seed, os.path.join(log_dir, "inputs"))
    except Exception as e:
        print(f"RESULT: could not prepare the inputs: {type(e).__name__}: {e} "
              f"(are the provided data files in place? USER_GUIDE.md §2)")
        return 1

    cases = [(c, b) for c in configs for b in batches]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_case, c, b, os.path.abspath(args.inst_root), log_dir, args.timeout): (c, b) for c, b in cases}
        for fut in concurrent.futures.as_completed(futures):
            r = fut.result()
            detail = (f"cores={r['cores']} {short_hw(r['hw'])} latency={r['latency']}"
                      if r["status"] == "PASS" else r["reason"])
            print(f"  [{r['status']}] {r['config']:<16} B={r['batch']:<3} {detail}", flush=True)
            futures[fut] = r
    results = sorted(futures.values(), key=lambda r: (ALL_CONFIGS.index(r["config"]), r["batch"]))

    print()
    print(f"{'config':<16}" + "".join(f"{'B' + str(b):>16}" for b in batches))
    for c in configs:
        row = [r for r in results if r["config"] == c]
        cells = [f"{r['cores']}c/{r['latency']}" if r["status"] == "PASS" else "FAIL" for r in row]
        print(f"{c:<16}" + "".join(f"{x:>16}" for x in cells))
    print("(cells are cores/latency in cycles)\n")
    print(f"{'config':<16}" + "".join(f"{'B' + str(b):>16}" for b in batches))
    for c in configs:
        row = [r for r in results if r["config"] == c]
        cells = [short_hw(r["hw"], mesh=False) if r["hw"] else "-" for r in row]
        print(f"{c:<16}" + "".join(f"{x:>16}" for x in cells))
    print("(cells are mac_array/hbm_bytes_per_cycle/noc_bytes_per_cycle from acc_config.yaml)\n")
    print(f"{'config':<16}" + "".join(f"{'B' + str(b):>16}" for b in batches))
    for c in configs:
        row = [r for r in results if r["config"] == c]
        print(f"{c:<16}" + "".join(f"{r['area'] if r['area'] else '-':>16}" for r in row))
    print(f"(cells are the area = cores x (base {CORE_AREA['base']} + mac_array^2 "
          f"+ hbm_bytes_per_cycle + {CORE_AREA['noc']} x noc_bytes_per_cycle))\n")
    print(f"{'config':<16}" + "".join(f"{'B' + str(b):>16}" for b in batches))
    for c in configs:
        row = [r for r in results if r["config"] == c]
        cells = [f"{r['metric']:.4e}" if r["status"] == "PASS" else "FAIL" for r in row]
        print(f"{c:<16}" + "".join(f"{x:>16}" for x in cells))
    print("(cells are the metric = area x latency^2, lower is better; exact values in score.json)\n")

    failed = [r for r in results if r["status"] != "PASS"]
    summary = {"timestamp": stamp, "inst_root": os.path.abspath(args.inst_root),
               "seed": seed, "inputs": list(INPUT_LABELS), "core_area": CORE_AREA, "cases": results}
    passed = len(results) - len(failed)
    if failed:
        print(f"RESULT: {passed} of {len(results)} cases PASS, {len(failed)} failed "
              f"(a failed case has no metric):")
        for r in failed:
            print(f"  {r['config']} B={r['batch']}: {r['reason']}")
        exit_code = 1
    else:
        what = f"all {len(results)} cases PASS" if len(results) > 1 else "the case PASSES"
        print(f"RESULT: {what} (same latency on all 3 inputs); each case's metric is in the "
              f"last table")
        exit_code = 0

    with open(os.path.join(log_dir, "score.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {os.path.join(log_dir, 'score.json')}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
