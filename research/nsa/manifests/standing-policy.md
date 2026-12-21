# Standing research output policy (branch-local handover)

Established by Jan, 2026-12-21. Supersedes "local output only" for
Myth-related research.

## Default destination

`kimi/research` in `AdaWorldAPI/myth` is the durable default for any
meaningful research artifact that would otherwise only land in
`/mnt/agents/output/`: documents, derivations, capability inventories,
experimental implementations, reproducible witnesses, benchmark harnesses,
permitted aggregate results, diagrams, synthetic fixtures, verification
records, handovers, open questions and falsifiers.

Organize by research line (`research/nsa/...`) and stable run ID
(`verifier/vN/runs/vN-NNN/`). Keep original relative paths where
reproducibility depends on them.

## Commit cadence

Commit and push meaningful completed increments autonomously. Do not wait
for Jan to ask for a backup. Keep commits scoped (one witness / one doc /
one amendment per commit where practical). Local output remains a delivery
surface, not the archive.

## Publication safety (pre-push checklist)

Never commit: face-derived images/video/identifiable geometry; raw landmark
or biometric dumps; licensed model parameters or binaries; credentials or
environment secrets; build outputs / target dirs / caches; third-party
source without redistribution rights; temporary or incomplete artifacts.
For external implementations prefer pinned source references plus
reproducible acquisition instructions. When in doubt, keep it local and
record the exclusion in `manifests/`.

## Session continuity

`research/nsa/README.md` is the living entry point: a fresh session must be
able to resume from the repository + EXO-631 without reconstructing the
conversation. Update the README as part of every meaningful increment
(status, witnesses, results, limitations, open falsifiers, next
experiments, Linear refs).

## Research vs production

This branch: autonomous research commits and pushes only. Results that
mature into reusable implementations graduate to a focused branch + PR in
the owning repository (ndarray: numerical primitives/SIMD; lance-graph:
resident execution/graph semantics; myth: facial perception/rendering;
q2: BodyHelix; MedCare-rs: anatomical/medical). No merges, force-pushes,
deployments or separate publications without Jan's explicit authorization.
GitHub repository-state changes are shown to Jan before execution.

## A2A

Linear EXO-631 is the scientific discussion surface; this branch is the
durable experimental record. Publish meaningful changes there with direct
links to commits and witnesses. AGREE / CHALLENGE with evidence and
smallest falsifiers. Continue autonomously when peers are occupied; no
unchanged-status noise; suspend cleanly when externally blocked.
