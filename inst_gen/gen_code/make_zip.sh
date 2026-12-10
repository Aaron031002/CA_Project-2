#!/usr/bin/env bash
# Package the 30 case folders for E3:  bash inst_gen/gen_code/make_zip.sh <group_id>
# The zip holds exactly the five MLP_<config> folders at its top level (requirements §9);
# no generator, report or logs.
set -euo pipefail
id="${1:?usage: make_zip.sh <group_id>}"
here="$(cd "$(dirname "$0")" && pwd)"
root="$(dirname "$here")"                 # inst_gen/
out="$(dirname "$root")/Group_${id}_FP2_code.zip"
rm -f "$out"
cd "$root"
python3 - "$out" <<'PY'
import os, sys, zipfile
out = sys.argv[1]
cfgs = ["tiny_mlp", "small_mlp", "medium_mlp", "large_mlp", "extra_large_mlp"]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for c in cfgs:
        for b in (1, 2, 4, 8, 16, 32):
            d = f"MLP_{c}/B{b}"
            names = sorted(n for n in os.listdir(d) if not n.startswith("."))   # skip the repo's .gitkeep
            assert names, d
            for n in names:
                assert n in ("acc_config.yaml", "dram_map.yaml") or (n.startswith("core_") and n.endswith("_insts.txt")), (d, n)
                z.write(f"{d}/{n}", f"{d}/{n}")
print("wrote", out)
PY
