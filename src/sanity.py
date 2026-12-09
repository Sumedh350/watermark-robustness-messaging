import os, time, glob, cv2, numpy as np, pandas as pd
from tqdm import tqdm
from imwatermark import WatermarkDecoder
from common import *

WatermarkDecoder.loadModel() if hasattr(WatermarkDecoder, "loadModel") else None
rows, times = [], {}
for m in METHODS:
    t0 = time.time()
    for f in tqdm(sorted(glob.glob(f"data/watermarked/{m}/*.png")), desc=m):
        bits = WatermarkDecoder("bits", NBITS).decode(cv2.imread(f), m)
        rows.append(dict(image=os.path.basename(f), method=m, bit_acc=float(np.mean(np.array(bits) == np.array(PAYLOAD)))))
    times[m] = time.time() - t0
    print(f"{m}: {times[m]:.1f}s")
df = pd.DataFrame(rows); df.to_csv("results/sanity_check.csv", index=False)
pd.DataFrame([dict(step="decode", method=m, seconds=s) for m, s in times.items()]).to_csv("results/timing_sanity.csv", index=False)
print(df.groupby("method").bit_acc.agg(["mean", lambda x: (x >= .9).mean()]))
