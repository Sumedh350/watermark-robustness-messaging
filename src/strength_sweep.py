import os, glob, cv2, numpy as np, pandas as pd, multiprocessing as mp
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from imwatermark import WatermarkEncoder, WatermarkDecoder
from common import *
from attacks import pil_roundtrip, resize_ud

DEFAULT = {"dwtDct": [0, 36, 36], "dwtDctSvd": [0, 36, 0]}
STRENGTHS = [0.5, 1.0, 2.0]
ATTACKS = [("none", 0, lambda b: b), ("jpeg", 50, lambda b: pil_roundtrip(b, "JPEG", 50)), ("resize", 50, lambda b: resize_ud(b, 50))]

def work(f):
    cv2.setNumThreads(1)
    n = os.path.basename(f); img = cv2.imread(f); rows = []
    for m, base in DEFAULT.items():
        for s in STRENGTHS:
            sc = [v * s for v in base]
            enc = WatermarkEncoder(); enc.set_watermark("bits", PAYLOAD)
            out = enc.encode(img, m, scales=sc)
            d = f"data/strength_sweep/{m}_{s}"; os.makedirs(d, exist_ok=True); cv2.imwrite(f"{d}/{n}", out)
            p, q = psnr(img, out, data_range=255), ssim(img, out, channel_axis=2, data_range=255)
            for a, l, fn in ATTACKS:
                bits = WatermarkDecoder("bits", NBITS).decode(np.ascontiguousarray(fn(out)), m, scales=sc)
                rows.append(dict(method=m, strength=s, image=n, psnr=p, ssim=q, attack=a, level=l,
                                 bit_acc=float(np.mean(np.array(bits) == np.array(PAYLOAD)))))
    return rows

if __name__ == "__main__":
    with mp.Pool(8) as pool:
        rows = [r for rs in pool.imap_unordered(work, sorted(glob.glob("data/original/*.png"))) for r in rs]
    df = pd.DataFrame(rows); df.to_csv("results/strength_sweep.csv", index=False)
    d = df.assign(a=df.attack + df.level.astype(str))
    t = d.pivot_table(index=["method", "strength"], columns="a", values="bit_acc", aggfunc="mean")
    t["psnr"] = d.groupby(["method", "strength"]).psnr.mean(); t["ssim"] = d.groupby(["method", "strength"]).ssim.mean()
    print(t.round(3).to_string())
