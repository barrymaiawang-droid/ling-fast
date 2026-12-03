#!/usr/bin/env python3
"""qcmp.py A.bin B.bin VOCAB : compare two --dump-decode-logits files (float32 [steps][vocab])."""
import sys, numpy as np
a = np.fromfile(sys.argv[1], dtype=np.float32); b = np.fromfile(sys.argv[2], dtype=np.float32)
V = int(sys.argv[3]); n = min(len(a), len(b)) // V
a = a[:n * V].reshape(n, V); b = b[:n * V].reshape(n, V)
ta, tb = a.argmax(1), b.argmax(1)
same = 0
while same < n and ta[same] == tb[same]: same += 1
def lsm(x):
    x = x - x.max(); return x - np.log(np.exp(x).sum())
d0 = np.abs(a[0] - b[0]); la, lb = lsm(a[0].astype(np.float64)), lsm(b[0].astype(np.float64))
kl = float((np.exp(la) * (la - lb)).sum())
top = np.sort(a[0])[-2:]
print(f"steps {n}  first-step max|d| {d0.max():.5f} mean|d| {d0.mean():.6f} KL {kl:.2e} top1-margin {top[1]-top[0]:.3f}  "
      f"same greedy tokens {same}/{n}")
