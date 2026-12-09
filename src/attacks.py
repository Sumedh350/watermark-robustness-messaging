import os, io, glob, sys, time, csv, logging, multiprocessing as mp
import numpy as np, cv2, pandas as pd
from PIL import Image
# AVIF: Pillow 13 native (libavif); pillow-avif-plugin import breaks decoding
from imwatermark import WatermarkDecoder
from common import *

OUT = "results/attacks.csv"
EX_DIR = "figures/examples"
EX_IMGS = 3

def pil_roundtrip(bgr, fmt, q):
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(buf, format=fmt, quality=q)
    buf.seek(0)
    return cv2.cvtColor(np.array(Image.open(buf).convert("RGB")), cv2.COLOR_RGB2BGR)

def resize_ud(b, s):
    n = int(round(512 * s / 100))
    return cv2.resize(cv2.resize(b, (n, n), interpolation=cv2.INTER_AREA), (512, 512), interpolation=cv2.INTER_LINEAR)

def crop(b, p):
    n = int(round(512 * p / 100)); o = (512 - n) // 2
    return cv2.resize(b[o:o+n, o:o+n], (512, 512), interpolation=cv2.INTER_LINEAR)

def noise(b, sigma, seed):
    r = np.random.RandomState(seed).normal(0, sigma, b.shape)
    return np.clip(b.astype(np.float64) + r, 0, 255).round().astype(np.uint8)

def attack_list(seed):
    L = [("none", 0, lambda b: b)]
    for f in ["JPEG", "WEBP", "AVIF"]:
        for q in [90, 70, 50, 30]:
            L.append((f.lower() if f != "WEBP" else "webp", q, lambda b, f=f, q=q: pil_roundtrip(b, f, q)))
    for s in [75, 50, 25]: L.append(("resize", s, lambda b, s=s: resize_ud(b, s)))
    for p in [90, 70]: L.append(("crop", p, lambda b, p=p: crop(b, p)))
    for s in [2, 5]: L.append(("noise", s, lambda b, s=s: noise(b, s, seed)))
    for s in [1.0, 2.0]: L.append(("blur", s, lambda b, s=s: cv2.GaussianBlur(b, (0, 0), s)))
    return L

def process(args):
    method, f, todo, idx = args  # todo: set of (attack, level) still to do
    name = os.path.basename(f)
    img = cv2.imread(f)
    dec = WatermarkDecoder("bits", NBITS)
    rows = []
    for att, lvl, fn in attack_list(SEED + idx):
        if idx < EX_IMGS and method == "dwtDctSvd":  # example images for the paper figure
            os.makedirs(EX_DIR, exist_ok=True)
            cv2.imwrite(f"{EX_DIR}/{name[:-4]}_{att}_{lvl}.png", fn(img))
        if (att, lvl) not in todo: continue
        a = np.clip(fn(img), 0, 255).astype(np.uint8)
        bits = dec.decode(np.ascontiguousarray(a), method)
        acc = float(np.mean(np.array(bits) == np.array(PAYLOAD)))
        rows.append(dict(image=name, method=method, attack=att, level=lvl, bit_acc=acc, exact_match=acc == 1.0, success=acc >= 29/32))
    return rows

def init_worker():
    cv2.setNumThreads(1)

if __name__ == "__main__":
    logging.basicConfig(filename="results/attacks.log", level=logging.INFO, format="%(asctime)s %(message)s")
    files = sorted(glob.glob("data/watermarked/dwtDct/*.png"))
    allk = {(a, l) for a, l, _ in attack_list(0)}
    done = set()
    if os.path.exists(OUT):
        d = pd.read_csv(OUT)
        done = set(zip(d.image, d.method, d.attack, d.level.astype(float)))
    cols = ["image", "method", "attack", "level", "bit_acc", "exact_match", "success"]
    new = not os.path.exists(OUT)
    fh = open(OUT, "a", newline=""); w = csv.DictWriter(fh, cols)
    if new: w.writeheader()
    def jobs(method):
        for i, f in enumerate(files):
            n = os.path.basename(f)
            todo = {k for k in allk if (n, method, k[0], float(k[1])) not in done}
            if todo or i < EX_IMGS and method == "dwtDctSvd":
                yield (method, os.path.join("data/watermarked", method, n), todo, i)
    t0 = time.time()
    for method in METHODS:
        js = list(jobs(method)); tm = time.time()
        logging.info(f"{method}: {len(js)} images to do")
        if method == "rivaGan":
            WatermarkDecoder.loadModel()
            it = map(process, js)
        else:
            pool = mp.Pool(max(1, mp.cpu_count() - 2), initializer=init_worker)
            it = pool.imap_unordered(process, js)
        for k, rows in enumerate(it, 1):
            w.writerows(rows); fh.flush()
            logging.info(f"{method} {k}/{len(js)} elapsed {time.time()-tm:.0f}s")
        if method != "rivaGan": pool.close(); pool.join()
        logging.info(f"{method} DONE in {time.time()-tm:.0f}s")
    logging.info(f"ALL DONE in {time.time()-t0:.0f}s")
