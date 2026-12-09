import os, io, glob, sys, time, cv2, numpy as np, pandas as pd, multiprocessing as mp
from PIL import Image
from imwatermark import WatermarkEncoder, WatermarkDecoder
from common import *
METH2 = ["dwtDct", "dwtDctSvd"]
PAYLOADS = {"ones": [1]*32, "zeros": [0]*32, **{f"rand{s}": np.random.RandomState(s).randint(0, 2, 32).tolist() for s in (1, 2, 3)}}
QS = [95, 90, 80, 70, 65, 60, 55, 50, 45, 40, 30]

def jpeg(bgr, q, sub):
    b = io.BytesIO(); Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(b, "JPEG", quality=q, subsampling=sub); b.seek(0)
    return cv2.cvtColor(np.array(Image.open(b).convert("RGB")), cv2.COLOR_RGB2BGR)

def acc(bits, p): return float(np.mean(np.array(bits) == np.array(p)))

def payload_job(f):
    cv2.setNumThreads(1); n = os.path.basename(f); img = cv2.imread(f); rows = []
    for m in METH2:
        for pid, p in PAYLOADS.items():
            e = WatermarkEncoder(); e.set_watermark("bits", p); out = e.encode(img, m)
            d = f"data/payload_sweep/{m}/{pid}"; os.makedirs(d, exist_ok=True); cv2.imwrite(f"{d}/{n}", out)
            for a, fn in [("none", lambda b: b), ("jpeg70", lambda b: jpeg(b, 70, 2))]:
                rows.append(dict(method=m, payload_id=pid, image=n, attack=a, bit_acc=acc(WatermarkDecoder("bits", 32).decode(np.ascontiguousarray(fn(out)), m), p)))
    return rows

def jpeg_job(n):
    cv2.setNumThreads(1); rows = []
    for m in METH2:
        img = cv2.imread(f"data/watermarked/{m}/{n}")
        for q in QS:
            for sub, sname in [(2, "4:2:0"), (0, "4:4:4")]:
                a = acc(WatermarkDecoder("bits", 32).decode(jpeg(img, q, sub), m), PAYLOAD)
                rows.append(dict(image=n, method=m, quality=q, subsampling=sname, bit_acc=a, success=a >= 29/32))
    return rows

def size_job(f):
    img = Image.open(f).convert("RGB"); res = {}
    def sz(fmt, **kw): b = io.BytesIO(); img.save(b, fmt, **kw); return b.tell()
    for q in [90, 70, 50, 30]:
        res[("jpeg_420", q)] = sz("JPEG", quality=q, subsampling=2); res[("jpeg_444", q)] = sz("JPEG", quality=q, subsampling=0)
        res[("webp", q)] = sz("WEBP", quality=q); res[("avif", q)] = sz("AVIF", quality=q)
    for q in QS:
        for k, s in [("jpeg_420", 2), ("jpeg_444", 0)]: res[(k, q)] = sz("JPEG", quality=q, subsampling=s)
    return res

if __name__ == "__main__":
    t = time.time()
    with mp.Pool(2) as pool:
        r = [x for rs in pool.imap_unordered(payload_job, sorted(glob.glob("data/original/*.png"))) for x in rs]
        pd.DataFrame(r).to_csv("results/payload_sensitivity.csv", index=False); print("payload", time.time() - t, flush=True)
        r = [x for rs in pool.imap_unordered(jpeg_job, [os.path.basename(f) for f in sorted(glob.glob("data/original/*.png"))]) for x in rs]
        pd.DataFrame(r).to_csv("results/jpeg_sweep.csv", index=False); print("jpeg", time.time() - t, flush=True)
        ss = list(pool.imap_unordered(size_job, sorted(glob.glob("data/original/*.png"))))
    rows = []
    for k in ss[0]:
        v = np.array([s[k] for s in ss]); rows.append(dict(codec=k[0], quality=k[1], mean_bytes=v.mean(), mean_bpp=v.mean() * 8 / (512 * 512)))
    pd.DataFrame(rows).to_csv("results/codec_sizes.csv", index=False); print("sizes", time.time() - t)
