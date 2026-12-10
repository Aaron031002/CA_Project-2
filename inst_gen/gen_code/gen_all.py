"""Generate all 30 MLP cases into inst_gen/MLP_<config>/B<batch>/.

Layout: B/M independent groups, each running the whole MLP on its own M images
(chain.build_core).  A group is one core, or (Q = 2) a pair of neighbouring cores that
split layer 0's columns / layer 1's rows and meet over the NoC.  Per-case M, knobs and chain options come from choices.json,
which was produced by simulation search (see README in this folder).
Usage: python3 inst_gen/gen_code/gen_all.py [--root inst_gen]
"""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prog import CONFIGS
import chain

BATCHES = (1, 2, 4, 8, 16, 32)


def mesh(n, Q=1):
    """Near-square W x H with W*H == n and W % Q == 0, so that the Q cores of a group
    (consecutive row-major ids) are horizontal neighbours."""
    best = (n, 1)
    for h in range(1, n + 1):
        if n % h == 0 and (n // h) % Q == 0 and (n // h) >= h:
            best = (n // h, h)
    return best


def build_case(cfg, B, ch):
    M, Q = ch["M"], ch.get("Q", 1)
    W, H = mesh(B // M * Q, Q)
    return chain.build(cfg, B, M, W, H, ch["mac"], ch["hbm"], ch.get("noc", 8), ch["opts"], Q=Q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(HERE))
    ap.add_argument("--choices", default=os.path.join(HERE, "choices.json"))
    a = ap.parse_args()
    choices = json.load(open(a.choices))
    for cfg in CONFIGS:
        for B in BATCHES:
            ch = choices[f"{cfg}/{B}"]
            p = build_case(cfg, B, ch)
            d = os.path.join(a.root, f"MLP_{cfg}", f"B{B}")
            p.save(d)
            print(f"{cfg:16s} B{B:<3d} cores={p.n:2d} ({p.W}x{p.H}) mac={p.mac} hbm={p.hbm} "
                  f"noc={p.noc} area={p.area()}")


if __name__ == "__main__":
    main()
