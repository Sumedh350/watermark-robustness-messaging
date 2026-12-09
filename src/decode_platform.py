import os, glob, cv2, numpy as np, pandas as pd
from PIL import Image, JpegImagePlugin
from imwatermark import WatermarkDecoder
from common import *

def est_quality(im):
    q = getattr(im, "quantization", None)
    if not q or 0 not in q: return None
    t = np.array(q[0]); std = np.array([16,11,10,16,24,40,51,61,12,12,14,19,26,58,60,55,14,13,16,24,40,57,69,56,14,17,22,29,51,87,80,62,18,22,37,56,68,109,103,77,24,35,55,64,81,104,113,92,49,64,78,87,103,121,120,101,72,92,95,98,112,100,103,99])
    best = min(range(1, 101), key=lambda Q: np.abs(np.clip(((std * (5000 / Q if Q < 50 else 200 - 2 * Q) + 50) // 100), 1, 255) - t).sum())
    return best

if __name__ == "__main__":
    WatermarkDecoder.loadModel()
    rows = []
    for d in sorted(glob.glob("platform_test/returned/*/*")):
        platform, method = d.replace("\\", "/").split("/")[-2:]
        for f in sorted(x for x in glob.glob(d + "/*") if os.path.isfile(x)):
            try:
                im = Image.open(f); fmt = im.format; w, h = im.size
                sub = est = None
                if fmt == "JPEG":
                    sub = JpegImagePlugin.get_sampling(im); est = est_quality(im)
                rgb = np.array(im.convert("RGB")); bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                resized = (w, h) != (512, 512)
                if resized: bgr = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_LINEAR)
                bits = WatermarkDecoder("bits", NBITS).decode(bgr, method)
                acc = float(np.mean(np.array(bits) == np.array(PAYLOAD)))
                rows.append(dict(platform=platform, method=method, file=os.path.basename(f), w=w, h=h, kb=round(os.path.getsize(f)/1024, 1),
                                 format=fmt, subsampling=sub, est_quality=est, resized=resized, bit_acc=acc))
            except Exception as e:
                print("skip", f, e)
    cols = ["platform","method","file","w","h","kb","format","subsampling","est_quality","resized","bit_acc"]
    df = pd.DataFrame(rows, columns=cols); df.to_csv("results/platform_results.csv", index=False)
    print(df.groupby(["platform","method"]).bit_acc.agg(["count","mean"]) if len(df) else "no returned files yet")
