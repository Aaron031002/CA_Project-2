"""Low-level program builder: per-core instruction lists, ID allocation, DRAM ownership."""
import os, json, posixpath
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = "new_code/DRAM_sim/DRAM_data"
CONFIGS = ["tiny_mlp", "small_mlp", "medium_mlp", "large_mlp", "extra_large_mlp"]


def layer_dims(cfg):
    p = os.path.join(ROOT, DATA, "model_weight", "5mlp_weight", cfg, "config.json")
    with open(p) as f:
        h = json.load(f)[cfg]["hidden_layers_dims"]
    return [784] + list(h) + [10]


def in_path(B):
    return posixpath.join(DATA, "in_tensor", "mlp", f"in_B{B}.bin")


def out_path(cfg, B):
    return posixpath.join(DATA, "out_tensor", "mlp", f"{cfg}_out_B{B}.bin")


def w_path(cfg, n):
    return posixpath.join(DATA, "model_weight", "mlp_bin", cfg, f"layer{n}_weight.bin")


def b_path(cfg, n):
    return posixpath.join(DATA, "model_weight", "mlp_bin", cfg, f"layer{n}_bias.bin")


class Prog:
    def __init__(self, W, H, mac=16, hbm=256, noc=8):
        self.W, self.H = W, H
        self.n = W * H
        self.mac, self.hbm, self.noc = mac, hbm, noc
        self.insts = [[] for _ in range(self.n)]
        self._id = [1] * self.n
        self._pkt = 1
        self.owners = defaultdict(set)
        self.outputs = set()

    # ---- helpers -------------------------------------------------------
    def xy(self, c):
        return c % self.W, c // self.W

    def cid(self, x, y):
        return y * self.W + x

    def hops(self, a, b):
        ax, ay = self.xy(a)
        bx, by = self.xy(b)
        return abs(ax - bx) + abs(ay - by)

    def new_id(self, c):
        i = self._id[c]
        self._id[c] += 1
        return i

    def new_pkt(self):
        p = self._pkt
        self._pkt += 1
        return p

    def emit(self, c, line, comment=None):
        self.insts[c].append(line + (f"  # {comment}" if comment else ""))

    def note(self, c, text):
        self.insts[c].append(f"# {text}")

    # ---- instructions --------------------------------------------------
    def dram_read(self, c, path, r0, r1, c0, c1, stride=None, pad=None, comment=None):
        o = self.new_id(c)
        s = f" stride {stride}" if stride is not None and stride != c1 else ""
        p = f" pad {pad}" if pad else ""
        self.emit(c, f"DMA DRAM read {path} index {r0} {r1} {c0} {c1}{s} {o}{p}", comment)
        self.owners[path].add(c)
        return o

    def dram_write(self, c, path, r0, r1, c0, c1, data, free=1, stride=None):
        s = f" stride {stride}" if stride is not None and stride != c1 else ""
        self.emit(c, f"DMA DRAM write {path} index {r0} {r1} {c0} {c1}{s} {data} {free}")
        self.owners[path].add(c)
        self.outputs.add(path)

    def array(self, c, wpath, r0, r1, c0, c1, x, free_x, stride=None, wsrc=None, df=None, comment=None):
        """out = x . W[r0:r1, c0:c1]. wsrc=(w_id, free_w) takes W from the cache; df "OS" selects
        the output-stationary dataflow (default WS)."""
        o = self.new_id(c)
        s = f" stride {stride}" if stride is not None and stride != c1 else ""
        tail = (f" df {df}" if df else "") + (f" wsrc cache {wsrc[0]} {wsrc[1]}" if wsrc else "")
        self.emit(c, f"Array NORMAL {wpath} index {r0} {r1} {c0} {c1}{s} {x} {o} {int(free_x)}{tail}", comment)
        if not wsrc:
            self.owners[wpath].add(c)
        return o

    def vec(self, c, mode, dim, x, w=0, free_x=1, free_w=0, all_=None, comment=None):
        o = self.new_id(c)
        a = f" {all_}" if all_ is not None else ""
        self.emit(c, f"Vector {mode} {dim} {x} {w} {o} {int(free_x)} {int(free_w)}{a}", comment)
        return o

    def tmu(self, c, mode, ins, nouts, size=None, comment=None):
        """ins = [(id, free), ...]; returns list of output ids."""
        outs = [self.new_id(c) for _ in range(nouts)]
        s = " size " + " ".join(map(str, size)) if size is not None else ""
        i = " ".join(f"{a} {int(b)}" for a, b in ins)
        self.emit(c, f"TMU {mode} in {i} out {' '.join(map(str, outs))}{s}", comment)
        return outs

    def copy(self, c, src):
        o = self.new_id(c)
        self.emit(c, f"DMA Cache copy {src} {o}")
        return o

    def send(self, c, data, dests, free=0, pkt=None):
        dests = list(dests)
        assert dests and c not in dests
        pkt = pkt if pkt is not None else self.new_pkt()
        if len(dests) == 1:
            tail = f" {dests[0]}" + (" 1" if free else "")
        else:
            tail = " " + " ".join(map(str, dests)) + f" {int(free)}"
        self.emit(c, f"DMA NoC send {pkt} {data}{tail}")
        return pkt

    def recv(self, c, pkt, shape):
        o = self.new_id(c)
        self.emit(c, f"DMA NoC recv {pkt} {o} {' '.join(map(str, shape))}")
        return o

    # ---- output --------------------------------------------------------
    def save(self, d, comment_header=None):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            if f.startswith("core_") or f in ("dram_map.yaml", "acc_config.yaml"):
                os.remove(os.path.join(d, f))
        for c in range(self.n):
            with open(os.path.join(d, f"core_{c}_insts.txt"), "w", newline="\n") as f:
                if comment_header:
                    f.write(f"# {comment_header} -- core {c}\n")
                f.write("\n".join(self.insts[c]) + "\n")
        with open(os.path.join(d, "dram_map.yaml"), "w", newline="\n") as f:
            f.write(f"version: 1\nnum_cores: {self.n}\nentries:\n")
            for p in sorted(self.owners):
                own = sorted(self.owners[p])
                f.write(f'  - path: "{p}"\n    owners: [{", ".join(map(str, own))}]\n')
                if p in self.outputs:
                    f.write("    kind: output\n")
        with open(os.path.join(d, "acc_config.yaml"), "w", newline="\n") as f:
            f.write(f"width: {self.W}\nheight: {self.H}\nmac_array: {self.mac}\n"
                    f"hbm_bytes_per_cycle: {self.hbm}\nnoc_bytes_per_cycle: {self.noc}\n")

    def area(self):
        return self.n * (256 + self.mac ** 2 + self.hbm + 4 * self.noc)
