import os, shutil, numpy as np, pandas as pd
from common import *
s = pd.read_csv("results/sanity_check.csv").pivot(index="image", columns="method", values="bit_acc")
s["min"] = s[METHODS].min(axis=1)
ok = s[s["min"] >= 0.9]
print("qualifying:", len(ok))
if len(ok) >= 20:
    pick = sorted(np.random.RandomState(SEED).choice(ok.index, 20, replace=False))
else:
    pick = list(s.sort_values("min", ascending=False).index[:20])
pick = [str(p) for p in pick]
pd.DataFrame(dict(idx=range(1, 21), original=pick)).to_csv("platform_test/send/manifest.csv", index=False)
for m in METHODS:
    os.makedirs(f"platform_test/send/{m}", exist_ok=True)
    for i, p in enumerate(pick, 1):
        shutil.copy(f"data/watermarked/{m}/{p}", f"platform_test/send/{m}/{i:02d}.png")
    for pl in ["whatsapp", "whatsapp_hd", "telegram", "instagram"]:
        os.makedirs(f"platform_test/returned/{pl}/{m}", exist_ok=True)
print(s.loc[pick].round(3))
