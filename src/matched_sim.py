import io, time, cv2, numpy as np, pandas as pd
from PIL import Image
from imwatermark import WatermarkDecoder
from common import *
SET = {"q82_444": (82, 0), "q92_420": (92, 2), "q80_444": (80, 0), "q80_420": (80, 2), "q90_444": (90, 0), "q90_420": (90, 2)}
def jpeg(bgr, q, sub):
    b = io.BytesIO(); Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(b, "JPEG", quality=q, subsampling=sub); b.seek(0)
    return cv2.cvtColor(np.array(Image.open(b).convert("RGB")), cv2.COLOR_RGB2BGR)
WatermarkDecoder.loadModel(); rows = []
for m in METHODS:
    t = time.time()
    for i in range(1, 21):
        img = cv2.imread(f"platform_test/send/{m}/{i:02d}.png")
        for s, (q, sub) in SET.items():
            a = float(np.mean(np.array(WatermarkDecoder("bits", NBITS).decode(jpeg(img, q, sub), m)) == np.array(PAYLOAD)))
            rows.append(dict(method=m, setting=s, image_idx=i, bit_acc=a, success=a >= 29/32))
    print(f"{m}: {time.time()-t:.0f}s", flush=True)
d = pd.DataFrame(rows); d.to_csv("results/matched_sim.csv", index=False)
t = d.groupby(["method", "setting"]).agg(mean_bit_acc=("bit_acc", "mean"), n_success=("success", "sum")).round(3)
print(t.unstack("setting").to_string())
