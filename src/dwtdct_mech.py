import cv2, numpy as np, pywt, pandas as pd
from common import *
d = pd.read_csv("results/dwtdct_diagnostic.csv")
def blocks(path):
    u = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2YUV)[..., 1]
    ca = pywt.dwt2(u, 'haar')[0]
    return [cv2.dct(ca[i:i+4, j:j+4]) for i in range(0, 256, 4) for j in range(0, 256, 4)]
def pos(b): return int(np.argmax(np.abs(b.flatten()[1:])))
for tag, row in [("worst", d.sort_values("bit_acc").iloc[0]), ("best", d.sort_values("bit_acc").iloc[-1])]:
    n = row.image; bo, bw = blocks(f"data/original/{n}"), blocks(f"data/watermarked/dwtDct/{n}")
    moved = np.array([pos(a) != pos(b) for a, b in zip(bo, bw)])
    bit = np.arange(len(bo)) % NBITS; pl = np.array(PAYLOAD)[bit]
    print(tag, n, "bit_acc=%.2f" % row.bit_acc, "argmax moved: payload0 blocks %.1f%%, payload1 blocks %.1f%%" % (100*moved[pl==0].mean(), 100*moved[pl==1].mean()))
