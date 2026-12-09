import glob, os, cv2, numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from imwatermark import WatermarkDecoder
from common import *

rows, errs = [], []
for f in sorted(glob.glob("data/original/*.png")):
    n = os.path.basename(f)
    o = cv2.imread(f)  # features from ORIGINAL image
    hsv = cv2.cvtColor(o, cv2.COLOR_BGR2HSV); yuv = cv2.cvtColor(o, cv2.COLOR_BGR2YUV)
    g = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY)
    w = cv2.imread(f"data/watermarked/dwtDct/{n}")
    bits = np.array(WatermarkDecoder("bits", NBITS).decode(w, "dwtDct"))
    e = (bits != np.array(PAYLOAD)).astype(int); errs.append(e)
    # also: how much does the 8-bit round trip matter? decode the un-rounded float output is not available; skip
    rows.append(dict(image=n, sat=hsv[..., 1].mean(), brightness=hsv[..., 2].mean(),
                     clipped=float(((o == 0) | (o == 255)).any(axis=2).mean()),
                     lap_var=cv2.Laplacian(g, cv2.CV_64F).var(), u_std=yuv[..., 1].std(), v_std=yuv[..., 2].std(),
                     bit_acc=1 - e.mean()))
df = pd.DataFrame(rows); df.to_csv("results/dwtdct_diagnostic.csv", index=False)
feats = ["sat", "brightness", "clipped", "lap_var", "u_std", "v_std"]
cors = {k: spearmanr(df[k], df.bit_acc) for k in feats}
for k, r in cors.items(): print(f"{k:11s} rho={r[0]:+.3f} p={r[1]:.2g}")
E = np.array(errs); print("per-bit error rate:", np.round(E.mean(0), 2).tolist())
print("bits sorted by err:", np.argsort(-E.mean(0))[:8].tolist(), "payload bit values of worst:", [PAYLOAD[i] for i in np.argsort(-E.mean(0))[:8]])
print("err rate for payload=1 bits: %.3f, payload=0 bits: %.3f" % (E[:, np.array(PAYLOAD) == 1].mean(), E[:, np.array(PAYLOAD) == 0].mean()))
best = max(feats, key=lambda k: abs(cors[k][0]))
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(df[best], df.bit_acc, s=12); ax[0].set_xlabel(best); ax[0].set_ylabel("dwtDct no-attack bit acc")
ax[0].set_title(f"Spearman rho={cors[best][0]:+.2f}")
ax[1].bar(range(NBITS), E.mean(0)); ax[1].set_xlabel("bit index"); ax[1].set_ylabel("error rate")
plt.tight_layout(); plt.savefig("figures/dwtdct_diagnostic.png", dpi=150)
print("best feature:", best)
