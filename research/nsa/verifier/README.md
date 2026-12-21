# verifier/ — import status

Publication status of the witness archive (2026-12-21 import):

**Published (this branch):**
- v6/acceptance.md, v6/evidence.md
- v6/runs/v6-007, v6-008, v6-009, v6-010, v6-012, v6-013, v6-014, v6-016 records + aggregates + v6-012/013/014 witness code
- v6/runs/v6-015/record.md + clip_hashes.json (v6-014 artifacts preserved)
- v7/runs/v7-001, v7-002, v7-003 complete (code + records + aggregates)

**Deferred to the next increment (preserved intact in the local repo
/mnt/agents/output/nsa01-collaboration @ f17c9a4; import interrupted by
session budget, not by any publication-safety finding):**
- v6/runs/v6-014/w5_meshfree.py, v6-015/w6_canonical.py,
  v6-015/canonical_results.json (119 KB), v6-015/meshfree_results.json,
  v6-016/w7_tinypictures.py, v6-016/w8_addressing.py,
  v6-013/Cargo.lock, v6/runs/w1_lk_witness.py, v6/runs/w2_clips_witness.py
- v6/runs top-level prior-era logs (2026-12-19 v2-era, 2026-12-20 v5-era):
  100 build/CI/ledger .log files (~240 KB). Secret-audit clean
  (grep over all logs: no credentials; three prose hits for the word
  "authorized").

All deferred items are aggregates and research code — no face-derived media,
no licensed binaries. The record.md files above quote every load-bearing
number from the deferred aggregates.
