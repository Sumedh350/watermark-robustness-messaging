# Regenerates all figures/tables from results/*.csv. No decoding except F7 (cheap: reads existing PNGs, no decoding).
import os, numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "figure.dpi": 100})
COL = {"dwtDct": "#0072B2", "dwtDctSvd": "#E69F00", "rivaGan": "#009E73"}  # Okabe-Ito
SUCC = 29 / 32
rng = np.random.RandomState(SEED)
md = []  # markdown chunks

def rd(p, need=True):
    if not os.path.exists(p) or os.path.getsize(p) < 5: print(f"[skip] {p} missing/empty"); return None
    d = pd.read_csv(p); 
    if len(d) == 0: print(f"[skip] {p} empty"); return None
    return d

def save(fig, name):
    os.makedirs("figures", exist_ok=True)
    fig.savefig(f"figures/{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(f"figures/{name}.pdf", bbox_inches="tight"); plt.close(fig); print("[fig]", name)

def boot_ci(x, n=1000):
    x = np.asarray(x, float)
    if len(x) == 0: return (np.nan, np.nan)
    m = x[np.random.RandomState(SEED).randint(0, len(x), (n, len(x)))].mean(1)  # fixed seed per call -> identical CIs in every table
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return max(0, c-h), min(1, c+h)

def fmt_m(x): lo, hi = boot_ci(x); return f"{np.mean(x):.3f} [{lo:.3f}, {hi:.3f}]"
def fmt_s(x): k, n = int(np.sum(np.asarray(x) >= SUCC)), len(x); lo, hi = wilson(k, n); return f"{100*k/n:.1f}% [{100*lo:.0f}, {100*hi:.0f}]"
def addtab(title, df, index=True): md.append(f"### {title}\n\n" + df.to_markdown(index=index) + "\n")
def mlabel(m, d): return f"{m}" + (f" (n={d[d.method==m].image.nunique()})" if d[d.method == m].image.nunique() < 150 else "")

A = rd("results/attacks.csv"); J = rd("results/jpeg_sweep.csv"); C = rd("results/codec_sizes.csv"); S = rd("results/strength_sweep.csv")
RJ = rd("results/jpeg_sweep_rivagan.csv"); P = rd("results/payload_sensitivity.csv"); PL = rd("results/platform_results.csv"); E = rd("results/embed_metrics.csv")
if RJ is not None: RJ["succ"] = RJ.bit_acc >= SUCC; addtab("rivaGan JPEG sweep (n=50 subset): success % / mean bit_acc", RJ.groupby(["quality", "subsampling"]).agg(success_pct=("succ", lambda x: 100*x.mean()), mean_bit_acc=("bit_acc", "mean")).round(3).reset_index(), index=False)
if A is not None:
    A["key"] = A.attack + "_" + A.level.map(lambda v: f"{v:g}"); order = list(dict.fromkeys(A.key)); ms = [m for m in METHODS if m in set(A.method)]
    A["succ"] = A.bit_acc >= SUCC
    # ---- tables
    t1 = pd.DataFrame({m: {k: fmt_m(g.bit_acc) for k, g in A[A.method == m].groupby("key")} for m in ms}).reindex(order)
    t2 = pd.DataFrame({m: {k: fmt_s(g.bit_acc) for k, g in A[A.method == m].groupby("key")} for m in ms}).reindex(order)
    addtab("Mean bit accuracy, bootstrap 95% CI (1000 resamples over images)", t1); addtab("Success rate (bit_acc >= 29/32), Wilson 95% CI [%]", t2)
    addtab("Images per method in attacks.csv", A.groupby("method").image.nunique().to_frame("n_images"))
    # dwtDct conditional on clean decode
    cl = A[(A.method == "dwtDct") & (A.key == "none_0")]; good = set(cl[cl.bit_acc >= SUCC].image)
    d1 = A[A.method == "dwtDct"]; d2 = d1[d1.image.isin(good)]
    t3 = pd.DataFrame({"all images mean": {k: fmt_m(g.bit_acc) for k, g in d1.groupby("key")}, "all succ%": {k: fmt_s(g.bit_acc) for k, g in d1.groupby("key")},
                       f"clean-decode only (n={len(good)}) mean": {k: fmt_m(g.bit_acc) for k, g in d2.groupby("key")}, "clean-only succ%": {k: fmt_s(g.bit_acc) for k, g in d2.groupby("key")}}).reindex(order)
    addtab("dwtDct: all images vs images with clean no-attack decode (bit_acc >= 29/32)", t3)
    # ---- F1/F2 heatmaps
    for name, val, lab in [("F1_heatmap_bitacc", A.pivot_table(index="key", columns="method", values="bit_acc"), "mean bit accuracy"),
                           ("F2_heatmap_success", 100 * A.pivot_table(index="key", columns="method", values="succ"), "success rate (%)")]:
        v = val.reindex(order)[ms]; fig, ax = plt.subplots(figsize=(3.6, 7.2))
        im = ax.imshow(v.values, cmap="viridis", vmin=0.5 if "bit" in name else 0, vmax=1 if "bit" in name else 100, aspect="auto")
        ax.set_xticks(range(len(ms))); ax.set_xticklabels([mlabel(m, A) for m in ms], rotation=30, ha="right"); ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                x = v.values[i, j]; f = (x - (0.5 if "bit" in name else 0)) / ((0.5) if "bit" in name else 100)
                ax.text(j, i, f"{x:.2f}" if "bit" in name else f"{x:.0f}", ha="center", va="center", color="white" if f < 0.6 else "black", fontsize=9)
        fig.colorbar(im, ax=ax, label=lab, fraction=0.05); save(fig, name)

# ---- F3 success vs JPEG quality
if J is not None:
    J["succ"] = J.bit_acc >= SUCC
    tj = J.groupby(["method", "subsampling", "quality"]).succ.mean().mul(100).unstack("quality").sort_index(axis=1, ascending=False).round(1)
    tj.index = [f"{m} {s}" for m, s in tj.index]; addtab("JPEG fine sweep: success rate % by quality (150 images)", tj)
    cross = {}
    for (m, s), g in J.groupby(["method", "subsampling"]):
        r = g.groupby("quality").succ.mean().sort_index(ascending=False); below = r[r < 0.5]
        cross[f"{m} {s}"] = f"q={below.index[0]}" if len(below) else "never below 50%"
    addtab("First quality (descending) where success < 50%", pd.Series(cross).to_frame("first q below 50%"))
    fig, ax = plt.subplots(figsize=(3.6, 3.0)); mk = {"4:2:0": "o", "4:4:4": "s"}; ls = {"4:2:0": "-", "4:4:4": "--"}
    for (m, s), g in J.groupby(["method", "subsampling"]):
        r = g.groupby("quality").succ.agg(["mean", "sum", "count"]).sort_index()
        ci = np.array([wilson(k, n) for k, n in zip(r["sum"], r["count"])]); ax.plot(r.index, 100*r["mean"], ls[s], marker=mk[s], color=COL[m], label=f"{m} {s}", ms=4)
        ax.fill_between(r.index, 100*ci[:, 0], 100*ci[:, 1], color=COL[m], alpha=0.12, lw=0)
    if RJ is not None:  # rivaGan: 50-image random subset (seed 42)
        RJ["succ"] = RJ.bit_acc >= SUCC
        for sname in ["4:2:0", "4:4:4"]:
            r = RJ[RJ.subsampling == sname].groupby("quality").succ.agg(["mean", "sum", "count"]).sort_index()
            ci = np.array([wilson(k, n) for k, n in zip(r["sum"], r["count"])])
            ax.plot(r.index, 100*r["mean"], ls[sname], marker="^" if sname == "4:2:0" else "v", color=COL["rivaGan"], label=f"rivaGan {sname} (n=50 subset)", ms=4)
            ax.fill_between(r.index, 100*ci[:, 0], 100*ci[:, 1], color=COL["rivaGan"], alpha=0.12, lw=0)
    ax.axhline(0, color="gray", lw=1, ls=":", label="chance (~0%)")
    if PL is not None and PL.est_quality.notna().any():
        qs = PL[PL.est_quality.notna()].groupby("platform").est_quality.median()
        for q in qs.values: ax.axvline(q, color="k", lw=0.8, alpha=0.5, ls="-")
        sec = ax.secondary_xaxis("top"); sec.set_xticks(qs.values); sec.set_xticklabels([f"{p} (q~{q:.0f})" for p, q in qs.items()], fontsize=9, rotation=90)
    ax.set_xlabel("JPEG quality"); ax.set_ylabel("success rate (%)"); ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1)); ax.set_ylim(-3, 103); save(fig, "F3_success_vs_jpeg_quality")

# ---- F4 success vs bpp
if A is not None and C is not None:
    fig, ax = plt.subplots(figsize=(3.6, 3.0)); cm = {"jpeg": "o", "webp": "s", "avif": "^"}; cmap = {"jpeg": "jpeg_420", "webp": "webp", "avif": "avif"}
    for m in ms:
        for cdc in ["jpeg", "webp", "avif"]:
            g = A[(A.method == m) & (A.attack == cdc)].groupby("level").succ.mean() * 100
            b = C[C.codec == cmap[cdc]].set_index("quality").mean_bpp.reindex(g.index)
            ax.plot(b.values, g.values, marker=cm[cdc], color=COL[m], ls="-", ms=4, alpha=0.9, lw=1)
    if RJ is not None:
        for sname, key, mkr in [("4:2:0", "jpeg_420", "^"), ("4:4:4", "jpeg_444", "v")]:
            g = RJ[RJ.subsampling == sname].groupby("quality").succ.mean() * 100; b = C[C.codec == key].set_index("quality").mean_bpp.reindex(g.index)
            ax.plot(b.values, g.values, marker=mkr, color=COL["rivaGan"], ls=":", ms=4, lw=1)
    h = [plt.Line2D([], [], color=COL[m], label=mlabel(m, A)) for m in ms] + [plt.Line2D([], [], color="k", marker=cm[c], ls="", label=c.upper()) for c in cm]
    if RJ is not None: h.append(plt.Line2D([], [], color=COL["rivaGan"], ls=":", marker="^", label="rivaGan JPEG, n=50 subset"))
    ax.legend(handles=h, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1)); ax.set_xlabel("bits per pixel (mean, 150 originals)"); ax.set_ylabel("success rate (%)"); ax.set_title("n=150 images (JPEG 4:2:0, WebP, AVIF)", fontsize=9); ax.set_xscale("log"); ax.set_xticks([0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3]); ax.set_xticklabels(["0.2", "0.3", "0.5", "0.7", "1", "1.5", "2", "3"]); ax.minorticks_off(); save(fig, "F4_success_vs_bpp")

# ---- F5 invisibility vs robustness
if S is not None:
    S["succ"] = S.bit_acc >= SUCC
    g = S[S.attack.isin(["jpeg", "resize"])].groupby(["method", "strength", "attack"]).agg(psnr=("psnr", "mean"), succ=("succ", "mean")).reset_index()
    tS = S.assign(a="success% " + S.attack + S.level.astype(str)).pivot_table(index=["method", "strength"], columns="a", values="succ", aggfunc="mean").mul(100).round(1).join(S.groupby(["method", "strength"])[["psnr", "ssim"]].mean().round(3)).reset_index()
    addtab("Strength sweep (scales x strength): success % (bit_acc >= 29/32) per attack, mean PSNR/SSIM; 150 images", tS, index=False)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, att, ttl in zip(axs, ["jpeg", "resize"], ["JPEG q50", "resize 50%"]):
        for m in ["dwtDct", "dwtDctSvd"]:
            q = g[(g.method == m) & (g.attack == att)].sort_values("strength"); ax.plot(q.psnr, 100*q.succ, "-o", color=COL[m], label=m, ms=4)
            for _, r in q.iterrows(): ax.annotate(f"x{r.strength:g}", (r.psnr, 100*r.succ), fontsize=9, xytext=(3, 3), textcoords="offset points")
        if A is not None and E is not None and "rivaGan" in set(A.method):
            lv = {"jpeg": 50, "resize": 50}[att]; r = A[(A.method == "rivaGan") & (A.attack == att) & (A.level == lv)]
            if len(r): ax.plot(E[E.method == "rivaGan"].psnr.mean(), 100*r.succ.mean(), "^", color=COL["rivaGan"], ms=8, label=f"rivaGan (n={len(r)})")
        ax.set_title(ttl); ax.set_xlabel("PSNR (dB), higher = less visible"); ax.invert_xaxis()
    axs[0].set_ylabel("success rate (%)"); axs[0].set_ylim(-5, 115); h_, l_ = axs[1].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.12)); save(fig, "F5_invisibility_vs_robustness")

# ---- platform (F6 + table)
if PL is not None:
    PL["succ"] = PL.bit_acc >= SUCC
    addtab("Platform round trip", PL.groupby(["platform", "method"]).agg(n=("file", "count"), mean_bit_acc=("bit_acc", "mean"), success_pct=("succ", lambda x: 100*x.mean()), median_kb=("kb", "median"),
                                                                         format=("format", lambda x: x.mode()[0]), subsampling=("subsampling", lambda x: {0: "4:4:4", 1: "4:4:0", 2: "4:2:0"}.get(x.mode()[0], "?") if x.notna().any() else None),
                                                                         est_quality=("est_quality", "median"), resized_frac=("resized", "mean")).round(3).reset_index(), index=False)
    pls = sorted(PL.platform.unique()); fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
    w = 0.25; MS = rd("results/matched_sim.csv"); MATCH = {"telegram": "q82_444", "whatsapp": "q92_420"}; lab_done = {"succ": False, "bit_acc": False}
    for ax, metric, lab in [(axs[0], "succ", "success rate (%)"), (axs[1], "bit_acc", "mean bit accuracy")]:
        for k, m in enumerate(METHODS):
            ys, xs, sim = [], [], []
            for i, pl in enumerate(pls):
                g = PL[(PL.platform == pl) & (PL.method == m)]
                if len(g) == 0: continue
                y = 100*g.succ.mean() if metric == "succ" else g.bit_acc.mean(); ax.bar(i + (k-1)*w, y, w, color=COL[m], label=m if i == 0 else None)
                st = MATCH.get(pl)
                if MS is not None and st:  # matched simulation: same 20 images, JPEG at platform-matched quality/subsampling
                    s_ = MS[(MS.method == m) & (MS.setting == st)]
                    if len(s_): ax.plot(i + (k-1)*w, 100*s_.success.mean() if metric == "succ" else s_.bit_acc.mean(), "k_", ms=14, mew=2, label="matched JPEG simulation" if not lab_done[metric] else None); lab_done[metric] = True
        ax.set_xticks(range(len(pls))); ax.set_xticklabels(pls, rotation=20); ax.set_ylabel(lab)
    axs[0].legend(fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2); save(fig, "F6_simulated_vs_real")
else: md.append("### Platform round trip\n\n_no platform results yet_\n")

# ---- F7 qualitative
try:
    n = "img_0000.png"; o = cv2.imread(f"data/original/{n}"); fig, axs = plt.subplots(3, 3, figsize=(5.4, 5.6))
    for r, m in enumerate(METHODS):
        w = cv2.imread(f"data/watermarked/{m}/{n}"); df = np.clip(128 + 10*(w.astype(int) - o.astype(int)), 0, 255).astype(np.uint8)
        for c, (im, t) in enumerate([(o, "original"), (w, "watermarked"), (df, "difference x10")]):
            axs[r, c].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); axs[r, c].set_xticks([]); axs[r, c].set_yticks([]); [sp.set_visible(False) for sp in axs[r, c].spines.values()]
            if r == 0: axs[r, c].set_title(t, fontsize=9)
            if c == 0: axs[r, c].set_ylabel(m, fontsize=9)
    fig.tight_layout(); save(fig, "F7_qualitative")
except Exception as e: print("[F7 failed]", e)

# ---- F8 payload
if P is not None:
    t = P.pivot_table(index=["method", "attack"], columns="payload_id", values="bit_acc").round(3)[["ones", "zeros", "rand1", "rand2", "rand3"]]; addtab("Payload sensitivity: mean bit_acc", t.reset_index(), index=False)
    pid = list(P.payload_id.unique()); fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, att in zip(axs, ["none", "jpeg70"]):
        for k, m in enumerate(["dwtDct", "dwtDctSvd"]):
            v = P[(P.method == m) & (P.attack == att)].groupby("payload_id").bit_acc.mean().reindex(pid); ax.bar(np.arange(len(pid)) + (k-0.5)*0.38, v.values, 0.38, color=COL[m], label=m)
        ax.set_xticks(range(len(pid))); ax.set_xticklabels(pid, rotation=20); ax.set_title("no attack" if att == "none" else "JPEG q70"); ax.axhline(0.5, color="gray", ls=":")
    axs[0].set_ylabel("mean bit accuracy"); h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.1)); save(fig, "F8_payload_sensitivity")

# ---- misc tables
if E is not None: addtab("Embedding quality (mean over images)", E.groupby("method")[["psnr", "ssim"]].mean().round(3))
if C is not None: addtab("Codec sizes: mean bits per pixel", C.pivot_table(index="quality", columns="codec", values="mean_bpp").round(3).sort_index(ascending=False).fillna("-"))
open("results/summary_tables.md", "w").write("# Summary tables (generated by src/analyze.py)\n\n" + "\n".join(md)); print("[md] results/summary_tables.md")
