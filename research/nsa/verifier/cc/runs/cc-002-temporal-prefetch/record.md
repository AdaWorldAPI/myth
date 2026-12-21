# cc-002 — temporal accumulation (C) and curve prefetch (D)

Specification (fixed before the run): A single pass; B IT1 everywhere;
C per-cell ring of K = 4 single-pass vectors, consistency |Σu|/Σ|u|,
confident if ≥ 0.8 and |S| ≥ 2 px, truth over the same 4 frames;
D pre-shift = rounded previous final estimate of the cell, one pass, IT1
only if E_res/E_t > 0.6; "prediction alone" = previous estimate, no fold.

Results (median |u|/|v| · EPE p90): D 0.69–0.99 vs B 0.58–0.86 with IT1 on
37–76 % of cells; prediction alone nearly matches D (upper bound:
MediaPipe VIDEO landmarks are One-Euro smoothed, Grok motion is smooth).
C recall of 4-frame motion 53–90 % on motion clips, but precision 24 % on
c3 (lighting) and 64 % on c0 (blink): accumulation needs an illumination
gate. Full aggregates: `cN.out`. EXO-631 `cfc19c8b`.
