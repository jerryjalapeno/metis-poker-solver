#!/usr/bin/env python3
"""Write a deep-sets or set-attention value net (tools/value3.py) for the engine, and optionally a cross-check file.
  export_net3.py NET.pt OUT.bin [DATA.npz RESULTS_DIR CHECK.json]   (torch needed)
Weights are written transposed ([in][out]); 18-feature boards (no folded flags) get zero columns."""
import sys, struct, json, os
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ck = torch.load(sys.argv[1], map_location="cpu")
sd = ck["state"]; D = int(ck["opt"]["--dim"]); depth = int(ck["opt"]["--depth"])
w0 = sd["inp.0.weight"].numpy()  # (D, nfeat)
pad = 37 - w0.shape[1]
w0 = np.concatenate([w0, np.zeros((D, pad))], 1)
g = lambda k: sd[k].float().numpy()
lin = lambda k: [g(k + ".weight").T, g(k + ".bias")]
norm = lambda k: [g(k + ".weight"), g(k + ".bias")]
out = [w0.T, g("inp.0.bias")] + lin("inp.2")
if ck["opt"].get("--arch") == "set":
    head = b"MN3S" + struct.pack("<IIIII", D, depth, 37, int(ck["opt"]["--heads"]), g("blocks.0.pts").shape[0])
    for b in range(depth):
        k = f"blocks.{b}."
        out += [g(k + "pts")] + norm(k + "nx") + norm(k + "np") + norm(k + "nf")
        out += lin(k + "q1") + lin(k + "kv1") + lin(k + "q2") + lin(k + "kv2") + lin(k + "o1") + lin(k + "o2")
        out += [g(k + "seats")] + lin(k + "ff.0") + lin(k + "ff.2")
    out += norm("out.0") + lin("out.1")
else:
    head = b"MN3D" + struct.pack("<III", D, depth, 37)
    for b in range(depth):
        k = f"blocks.{b}."
        out += norm(k + "0") + lin(k + "1") + lin(k + "3")
    out += lin("out")
with open(sys.argv[2], "wb") as f:
    f.write(head)
    for a in out:
        f.write(np.ascontiguousarray(a, dtype="<f4").tobytes())
print("wrote", sys.argv[2], sum(a.size for a in out), "values")
