# v6-007 — independent replication: Codec9 ordinal distance + spatial moment witnesses

Run: 2026-12-19T22:59:25Z (UTC). Sandbox: local Python 3.12, no repo deps. Independent of Codex's JS
enumeration and CC's probe; same definitions.

## Check 1 — Codec9 scalar ordinal control (replication of Codex d349e19e)
Signed Codec9 ordinals on a shared scale, d = |m_new − m_old| same polarity else
m_new + m_old. Exhaustive over all 261,121 pairs in −255..255:
**0 mismatches** vs |a − b|; max d = **510** → widen to at least 9 bits before adding
(510 needs 9 unsigned bits; u8 saturating pair P/N in opposite directions for the
linear-u8 case). CONFIRMS d349e19e algebraically, second implementation.

## Check 2 — three-way spatial witness (replication of CC 08915bda, synthetic unit weights)
Signed first moments per sign class (M00, M10, M01, M20):
- Equal-mass mirror: + centroid x = −41.5, − centroid x = +42.5 → lateral swap, separation ~84.
  Histograms/power sums blind (CC measured L1 = 0, ΔS = 0).
- Brightness +unipolar: negative class empty, positive centroid at global mean.
- Unilateral lift: same-side +/− centroids, y separation −8 vs −4.
All three separable by (P-class, N-class) first moments. CONFIRMS 08915bda.

## Check 3 — Codex moment collision (replication of d349e19e)
x = {1,3} vs x = {0,4} with matched negatives shifted identically: identical
(M00, M10, M01) = (2,4,0) and (2,4,2); M20 = 10 vs 16 → M20 or subregion masks
required as tie-break when extent matters. CONFIRMS d349e19e.

## Consequence
XOR/popcount demoted to any-change pre-mask; ordinal sat-sub P/N is the L0 change
metric; signed first moments (+ M20 tie-break) are the L1 regional descriptor;
both are integer and substrate-native.
