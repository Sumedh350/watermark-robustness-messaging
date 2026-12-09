import io, glob, collections, cv2, numpy as np, pandas as pd
from PIL import Image
from imwatermark import WatermarkDecoder
from common import *

def dht(raw):  # concatenated Huffman table segments, to detect optimized tables
    i, out = 2, b""
    while i < len(raw) - 4:
        if raw[i] != 0xFF: break
        mk, ln = raw[i+1], int.from_bytes(raw[i+2:i+4], "big")
        if mk == 0xC4: out += raw[i+4:i+2+ln]
        if mk == 0xDA: break
        i += 2 + ln
    return out
def pil_jpeg(img, **kw):
    b = io.BytesIO(); img.save(b, "JPEG", **kw); return b.getvalue()
ref_img = Image.open("platform_test/send/dwtDct/01.png").convert("RGB")
std_dht = dht(pil_jpeg(ref_img, quality=82, subsampling=0))
def tables(raw):
    q = Image.open(io.BytesIO(raw)).quantization; return [list(q[0]), list(q[1])] if 1 in q else [list(q[0])]
ref = {"Pillow q82 4:4:4": tables(pil_jpeg(ref_img, quality=82, subsampling=0)), "Pillow q92 4:2:0": tables(pil_jpeg(ref_img, quality=92, subsampling=2))}
rows, src = [], {}
for pl in ["telegram", "whatsapp"]:
    cnt = collections.Counter(); prog = opt = n = 0
    for f in glob.glob(f"platform_test/returned/{pl}/*/*"):
        raw = open(f, "rb").read(); im = Image.open(f)
        if im.format != "JPEG": continue
        t = tuple(map(tuple, tables(raw))); cnt[t] += 1; n += 1
        prog += int("progressive" in im.info or "progression" in im.info); opt += int(dht(raw) != std_dht)
    src[pl] = cnt; (t, c), = cnt.most_common(1); src[pl + "_top"] = [list(x) for x in t]
    print(f"{pl}: {n} JPEG files, {len(cnt)} distinct table sets (top used by {c}); progressive={prog}/{n}; Huffman differs from Pillow default (optimized?)={opt}/{n}")
    ref[f"{pl} returned"] = src[pl + "_top"]
print()
for k, t in ref.items():
    l, c = np.array(t[0]), np.array(t[1])
    print(f"{k:18s} luma[:8]={t[0][:8]} chroma[:8]={t[1][:8]} mean chroma/luma={c.mean()/l.mean():.3f}")
    rows.append(dict(kind="table", source=k, luma8=str(t[0][:8]), chroma8=str(t[1][:8]), chroma_luma_ratio=c.mean()/l.mean()))
print("telegram == Pillow q82 tables:", ref["telegram returned"] == ref["Pillow q82 4:4:4"], "| whatsapp == Pillow q92 tables:", ref["whatsapp returned"] == ref["Pillow q92 4:2:0"])
# re-encode with the Telegram tables, decode dwtDct
dec = WatermarkDecoder("bits", NBITS)
def run(label, method, **kw):
    acc = []
    for i in range(1, 21):
        img = Image.open(f"platform_test/send/{method}/{i:02d}.png").convert("RGB")
        o = cv2.cvtColor(np.array(Image.open(io.BytesIO(pil_jpeg(img, **kw))).convert("RGB")), cv2.COLOR_RGB2BGR)
        acc.append(float(np.mean(np.array(dec.decode(o, method)) == np.array(PAYLOAD))))
    a = np.array(acc); print(f"{label:46s} {method}: success {(a >= 29/32).sum()}/20, mean bit_acc {a.mean():.3f}")
    rows.append(dict(kind="reencode", source=label, method=method, n_success=int((a >= 29/32).sum()), mean_bit_acc=a.mean()))
print()
run("Telegram qtables, 4:4:4", "dwtDct", qtables=ref["telegram returned"], subsampling=0)
run("Pillow q82, 4:4:4 (reference)", "dwtDct", quality=82, subsampling=0)
run("Telegram qtables, 4:2:0 (control)", "dwtDct", qtables=ref["telegram returned"], subsampling=2)
run("WhatsApp qtables, 4:2:0", "dwtDct", qtables=ref["whatsapp returned"], subsampling=2)
pd.DataFrame(rows).to_csv("results/quant_diag.csv", index=False)
