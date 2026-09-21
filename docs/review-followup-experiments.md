# Review follow-up experiments (2026-08-10)

Exploratory runs after the WACV round-1 reviews (`paper/REVIEW.md`). Not yet
wired into the paper.

## 1. Smallholder qualitative maps (PRUE vs FTP)

Figure: `logs/figs/qualitative_smallholder.pdf` (rendered by
`paper/scripts/qualitative_main.py`, rows picked by top Planet-over-S2
per-patch object-F1 gain from `logs/per_patch/{planet_b3,s2_b7}_smallholder.csv`,
jobs 139693/139702).

- vietnam `g1_0000000000-0000000000`: obj F1 0.27 -> 0.65 (n_gt=320)
- vietnam `g0_0000002048-0000000000`: 0.12 -> 0.51
- rwanda `1592657`: 0.23 -> 0.62 (S2 mask floods the whole patch as field)
- cambodia `g59_0000001024-0000001024`: 0.01 -> 0.31

Mean per-patch obj-F1 gain: vietnam +0.127 (n=21), rwanda +0.100 (n=6).
Kenya (presence-only) and India (partial Planet coverage) produce ~0 object F1
for both sensors — unusable for object metrics, dropped from the figure.
Caveat: patches are top-gain selected (best case), same style as
`fig:improvement`.

## 2. DelineateAnything v2 zero-shot on FTP

Protocol: `scripts/eval/eval_delineate_anything.py`, true FTW polygons
(`data/ftw_polygons_clipped`), native GSD 3 m, dense-10 macro — same as the
paper's DA v1 rows. Weights `MykolaL/DelineateAnything/DelineateAnythingv2.pt`
(ECCV 2026, FBIS-73M, claims +103% mAP over v1 on their benchmark).

Macro PQ over dense-10 (CSV in `logs/polygon_metrics/`):

| setting                             | macro PQ | file                          |
| ----------------------------------- | -------- | ----------------------------- |
| DA v1 (paper: sz512, conf .005)     | 9.5      | `da_x_truegt_d10.csv`         |
| DA v2, same settings                | 3.9      | `da_v2_truegt_d10.csv`        |
| DA v2, sz1024 conf .05 (best macro) | 7.5      | `da_v2_conf05_truegt_d10.csv` |
| DA v2, sz1024 conf .25              | 5.8      | `da_v2_tuned_truegt_d10.csv`  |
| FTP-PRUE+ B3 (supervised, paper)    | 35.5     | —                             |

Belgium sensitivity sweep (`da_v2_sens_belgium_*.csv`): PQ rises 0.5 -> 13.4
going sz512 -> sz1024 and conf .005 -> .25; sz1536+ degrades. v1-weights
control from the authors' HF repo reproduces the torchgeo-mirror paper row
(6.3 vs 6.4).

Findings:

- v2 requires ~2x input upsampling to work at 3 m at all (trained mostly
    sub-meter).
- Confidence calibration is strongly region-dependent: at conf .25 v2 triples
    v1 in small-field EU countries (belgium 13.4, lithuania 12.4, croatia 10.7)
    but collapses in large-field regions (south_africa 24.9 -> 0.7, germany
    22.1 -> 0.8, near-zero predictions). No single operating point wins
    everywhere; best single point (conf .05) still trails v1's macro.
- Pooled size bins at conf .05: v2 beats v1 on small (PQ 4.4 vs 1.7) and
    medium (11.4 vs 7.1) fields, loses on large (14.8 vs 16.3).
- Even best-effort v2 sits at ~1/5 of the supervised FTP baseline (7.5 vs
    35.5) — supports the "FTP exposes real challenges for foundation models"
    response to reviewer MKFD.

Not pursued: FBIS-22M `PL_3m` cross-eval — our model needs RGBN x two
seasonal windows (8ch) and FBIS patches are single-window RGB, so our
checkpoint can't run on their data; the reverse direction (DA on FTP) is the
comparison above. PASTIS transfer rejected (10 m S2 time series, crop-type
task — sensor/task mismatch).

Ops note: the venv had a stale non-editable `ftw_planet` install (missing
`metrics.py`) — fixed with `uv sync --all-extras`; that sync also pruned
ad-hoc packages, so figure scripts now need `uv run --with colorcet`.
