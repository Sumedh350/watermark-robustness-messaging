import os, time, glob, cv2, numpy as np, pandas as pd
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from imwatermark import WatermarkEncoder
from common import *

t0 = time.time()
WatermarkEncoder.loadModel()  # rivaGan model loaded once
print(f"rivaGan model load: {time.time()-t0:.1f}s")
files = sorted(glob.glob("data/original/*.png"))
rows, times = [], {}
for m in METHODS:
    os.makedirs(f"data/watermarked/{m}", exist_ok=True)
    t0 = time.time()
    for f in tqdm(files, desc=m):
        name = os.path.basename(f)
        img = cv2.imread(f)  # BGR
        enc = WatermarkEncoder(); enc.set_watermark("bits", PAYLOAD)
        out = enc.encode(img, m)
        cv2.imwrite(f"data/watermarked/{m}/{name}", out)
        rows.append(dict(image=name, method=m, psnr=psnr(img, out, data_range=255),
                         ssim=ssim(img, out, channel_axis=2, data_range=255)))
    times[m] = time.time() - t0
    print(f"{m}: {times[m]:.1f}s")
pd.DataFrame(rows).to_csv("results/embed_metrics.csv", index=False)
pd.DataFrame([dict(step="embed", method=m, seconds=s) for m, s in times.items()]).to_csv("results/timing_embed.csv", index=False)
