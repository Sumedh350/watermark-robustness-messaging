# Invisible watermark robustness: simulated vs real platform compression
Goal: measure bit accuracy of invisible watermarks under (a) simulated attacks and (b) real WhatsApp/Instagram/Telegram round trips (manual, ~20 imgs), and compare.

- Methods (`invisible-watermark`): dwtDct, dwtDctSvd, rivaGan. Payload: fixed 32 bits (seed 42, src/common.py).
- Metrics: bit accuracy; PSNR/SSIM (watermarked vs original).
- Attacks (stage 2+): JPEG/WebP/AVIF q90/70/50/30; resize down-up 75/50/25%; center crop 90/70%; Gaussian noise; blur.
- Layout: src/, data/original/, data/watermarked/<method>/, results/*.csv, figures/. Run from project root with `.venv\Scripts\python.exe src\x.py`.
- Conventions: seed 42; results appended to results/*.csv; watermarked images PNG only.
- Data: 150 Lorem Picsum photos (ids 0-~155, Unsplash-licensed) via src/download.py, resized 512x512 PNG (Picsum originals are already JPEG-compressed).
- Env: Python 3.11.9 (installed via winget), pandas pinned to 2.3.3 (3.x had a DLL blocked by Windows Application Control). torch is CPU-only.

## Status
Stage 1 done: embed.py -> results/embed_metrics.csv; sanity.py -> results/sanity_check.csv.
Note: dwtDct no-attack bit acc is only ~0.85 (known weak method), others ~0.997+.

## Stage 2 (what exists / how to rerun) -- all from project root, `.venv\Scripts\python.exe src\<x>.py`
- Platform kit: `make_kit.py` -> platform_test/send/<method>/01..20.png + manifest.csv (20 imgs, seed 42, all 3 methods no-attack bit_acc>=0.9; 90 qualified).
  Send each method's 20 PNGs via WhatsApp (standard), WhatsApp "HD", Telegram (as photo, not file), Instagram (DM/post). Save what comes back, same order, in
  platform_test/returned/<whatsapp|whatsapp_hd|telegram|instagram>/<method>/ (sorted filename order is irrelevant for decoding). Then run `decode_platform.py` -> results/platform_results.csv.
- Simulated attacks: `attacks.py` (resumable, appends results/attacks.csv, log results/attacks.log, examples in figures/examples/). `summarize.py` prints pivot tables.
  AVIF uses Pillow 13's native AVIF; importing pillow-avif-plugin breaks AVIF *decoding* here so it is not imported.
  Pitfall fixed: on Windows glob returns backslashes (don't string-replace "/" in paths). rivaGan decode ~1-2 s/image on CPU (~40 s per image for 22 attacks).
- dwtDct diagnostic: `dwtdct_diag.py`, `dwtdct_mech.py` -> results/dwtdct_diagnostic.csv, figures/dwtdct_diagnostic.png.
  Both dwtDct and dwtDctSvd embed ONLY in the U (chroma) channel of YUV (default scales [0,36,36]/[0,36,0], loop range(2)); dwtDct = max-|AC| coefficient of 4x4 DCT blocks of the LL band, dwtDctSvd = SVD of blocks.
- Strength sweep: `strength_sweep.py` -> results/strength_sweep.csv, images in data/strength_sweep/<method>_<strength>/ (never in data/watermarked).

## Stage 3
- `t1_resize25.py`: verified resize_25 (INTER_AREA -> 128x128, up -> 512x512, dwtDctSvd bit_acc 1.0 on 3 imgs; matches attacks.resize_ud). No bug, no rerun needed.
- `t234.py` (2 worker procs): payload_sensitivity.csv (data/payload_sweep/<method>/<payload_id>/), jpeg_sweep.csv (q 95..30 x 4:2:0/4:4:4, classical only; rivaGan to be run later on a 50-image subset), codec_sizes.csv (mean bytes/bpp over data/original).
- `analyze.py`: regenerates figures/F1..F8 (png 300dpi + pdf) and results/summary_tables.md from results/*.csv; no decoding; tolerates partial rivaGan rows and missing/empty platform_results.csv. Needs `tabulate`. Rerun after rivaGan finishes and after each decode_platform.py run.
- Codec settings: Pillow 13.0.0; JPEG via PIL (optimize off, subsampling 2=4:2:0 / 0=4:4:4); WebP lossy PIL defaults (method 4); AVIF = Pillow native, libaom 3.14.1 encoder (rav1e/svt absent), decode dav1d, speed=6 (default), subsampling 4:2:0 (default), range full, codec "auto". Images converted to RGB first.
- Findings so far: dwtDct errors depend on payload bit VALUE (all-ones 0.993 vs all-zeros 0.696 no-attack); under JPEG q70 dwtDct decodes biased toward 0.
- Platform test is in progress (user running manually; telegram returns JPEG 4:4:4, est q~82).
- `matched_sim.py` -> results/matched_sim.csv (20 platform images, JPEG q82/4:4:4 = Telegram, q92/4:2:0 = WhatsApp, plus q80/q90 both subsamplings); F6 uses it (telegram->q82_444, whatsapp->q92_420; no matched setting for whatsapp_hd/instagram yet).
- `quant_diag.py` -> results/quant_diag.csv. Telegram JPEGs: progressive, 4:4:4, ONE table set where chroma table == luma table (ratio 1.0, luma[:8]=4,4,4,5,7,10,15,22) -- NOT Pillow's q82 tables (chroma/luma 1.5). WhatsApp JPEGs: baseline, tables identical to Pillow q92, 4:2:0. Re-encoding with Telegram's exact tables gives dwtDct 20/20 (real Telegram: 12/20), so tables explain the direction of the sim/real gap but over-correct; q82-matched sim (7/20) was too pessimistic. Some other Telegram processing remains unexplained.

## Stage 4
- `jpeg_sweep_riva.py` -> results/jpeg_sweep_rivagan.csv (50-image random subset, seed 42; q 90/70/50/40/30 x 4:2:0/4:4:4); F3/F4 show it labelled "n=50 subset".
- `decode_platform.py` rerun: results/platform_results.csv = 120 rows (telegram, whatsapp x 3 methods x 20). WhatsApp HD / Instagram NOT done yet.
- analyze.py now: fixed-seed bootstrap (identical CIs across tables), F3 platform markers on a secondary top axis, F4 plain log ticks, F5/F8 legends below plots, F7 row labels; all figures checked visually. All outputs: figures/F1..F8 (.png 300 dpi + .pdf), results/summary_tables.md.
- Pitfall: when editing analyze.py, check the exit code of the run before viewing figures (a syntax error leaves stale PNGs).
