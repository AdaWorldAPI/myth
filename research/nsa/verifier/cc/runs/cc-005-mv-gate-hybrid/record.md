# cc-005 — MV escalation gate and MV + LK-fallback hybrid

## Specification (fixed before each run)

**Gate** (`gate/`): transport each landmark by the median per-frame decoder-MV
velocity of its 16 screen-space nearest neighbours (neighbourhood fixed at
the last inference). Re-infer when 8 frames passed, or (a) the share of
landmarks without MV evidence, or (b) the median neighbourhood velocity MAD,
exceeds its running mean + kσ (k = 2, 3; active after 8 observations).
Compared against fixed stride R ∈ {2, 3, 4, 6, 8} with the same transport.

**Hybrid** (`hybrid/`, open falsifier #2 of `research/nsa/README.md`):
per landmark, flag when it has no MV evidence or its neighbourhood MAD
exceeds the running mean + 2σ; flagged landmarks get translation LK on a
31×31 patch, pre-shifted by the landmark's last velocity, plus one IT1;
fail-closed on low texture / singular / ill-conditioned. Re-infer after 8
frames or when the LK refusal share exceeds its running mean + 2σ. Frames
stream one at a time (only the previous gray frame kept). Research harness
solves in f64 (numpy); the production path is the integer fold.

## Results (p95 / blinks caught / inference rate)

| Clip | stride, nearest rate | MV gate k=2 | Hybrid |
|---|---|---|---|
| c0 blink | 1.83 px · 2/2 · 17 % | 1.90 · 2/2 · 19 % | 2.42 · 2/2 · 17 % |
| c1 head turn | 3.80 · 1/6 · 17 % | 3.35 · 5/6 · 20 % | 3.75 · 3/6 · 17 % |
| c2 tilt + blinks | 3.21 · 4/9 · 17 % | 3.36 · 8/9 · 17 % | 3.76 · 8/9 · 14 % |
| c3 lighting | 1.60 (max 135) · 5/7 · 17 % | 1.36 (max 42) · 6/7 · 19 % | 1.79 (max 42) · 1/7 · 15 % |
| c4 expressions | 7.15 · 6/11 · 25 % | 7.81 · 9/11 · 24 % | 8.03 · 7/11 · 25 % |
| c5 talking | 9.30 · 4/9 · 17 % | 9.31 · 4/9 · 16 % | 9.32 · 2/9 · 16 % |
| c6 fast glance | 100.5 · 3/5 · 25 % | 38.4 · 2/5 · 24 % | 67.1 · 2/5 · 17 % |
| c7 occlusion | 15.05 · 4/9 · 17 % | 15.45 · 6/9 · 17 % | 16.62 · 5/9 · 17 % |

LK patches per frame: 13–143; refused 8–47 %. c3 and c6 are from the rerun
after the anchor-gap correction (see cc-004); before it, c6 read 48.9 px
(gate) and 61.3 px (hybrid). The stated rates differ between columns, so
the hybrid comparison on c6 is not rate-matched.

## Reading

- The MV gate beats stride on blink recall on 5/8 clips at equal rate
  (missing evidence and neighbourhood dispersion are honest escalation
  signals; they cut the lighting outlier 135 → 42 px).
- **Hybrid falsifier fired**: on c6 it does not beat both pure paths
  (67.1 px vs MV gate 38.4 px; the LK gate + MC of EXO-631 `470fe853`
  reached 10.2 px at 37 %). Per-landmark translation LK on 31×31 patches
  is refused 35 % of the time there and does not replace a re-inference.
  It also loses blink recall vs the plain MV gate (fewer re-inferences).
- Conclusion carried to EXO-631: keep the MV gate for compressed video;
  fast motion needs re-inference (or region-level LK refresh), not
  per-landmark patch LK.

Inputs: local clips (hashes `../../clip_hashes.json`), myth G4 dumps.
Command: `python -I mvgate.py CLIP.mp4 DUMP_DIR`.
