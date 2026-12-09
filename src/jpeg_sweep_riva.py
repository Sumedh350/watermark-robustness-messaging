import io, glob, os, time, cv2, numpy as np, pandas as pd
from PIL import Image
from imwatermark import WatermarkDecoder
from common import *
def jpeg(bgr, q, sub):
    b = io.BytesIO(); Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(b, "JPEG", quality=q, subsampling=sub); b.seek(0)
    return cv2.cvtColor(np.array(Image.open(b).convert("RGB")), cv2.COLOR_RGB2BGR)
names = sorted(os.path.basename(f) for f in glob.glob("data/original/*.png"))
sub50 = sorted(np.random.RandomState(SEED).choice(names, 50, replace=False))
WatermarkDecoder.loadModel(); dec = WatermarkDecoder("bits", NBITS); rows = []; t = time.time()
for n in sub50:
    img = cv2.imread(f"data/watermarked/rivaGan/{n}")
    for q in [90, 70, 50, 40, 30]:
        for sub, sn in [(2, "4:2:0"), (0, "4:4:4")]:
            a = float(np.mean(np.array(dec.decode(jpeg(img, q, sub), "rivaGan")) == np.array(PAYLOAD)))
            rows.append(dict(image=n, quality=q, subsampling=sn, bit_acc=a, success=a >= 29/32))
d = pd.DataFrame(rows); d.to_csv("results/jpeg_sweep_rivagan.csv", index=False); print(f"{time.time()-t:.0f}s")
print(d.groupby(["quality", "subsampling"]).agg(success_pct=("success", lambda x: 100*x.mean()), mean_bit_acc=("bit_acc", "mean")).round(3).unstack("subsampling").sort_index(ascending=False).to_string())
