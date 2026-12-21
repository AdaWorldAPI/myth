# harvest/

External math sources referenced by the research. Nothing third-party is
mirrored here: sources without explicit redistribution rights are kept
local and referenced by pinned coordinates + acquisition instructions
(standing policy, manifests/standing-policy.md).

## TF_FLAME (math reference, class F)

- Fork: `AdaWorldAPI/TF_FLAME @ d4dab55213a93851f09689016be32d7fa10a6ce1`
  (Jan's fork of the official TF-FLAME implementation; TF 1.15.2, float64).
- No code LICENSE file present in the fork; FLAME model parameters
  (female/male/generic .pkl) require the MPI sign-up license
  (http://flame.is.tue.mpg.de/) — never committed, synthetic witnesses only.
- Acquisition: `git clone https://github.com/AdaWorldAPI/TF_FLAME` and
  `git checkout d4dab552`. Read for math reference only: batch_smpl.py,
  batch_lbs.py, utils/landmarks.py, sample_FLAME.py, fit_2D_landmarks.py.
- Local mirror (research session only, not published):
  /mnt/agents/output/nsa01-collaboration/harvest/tf_flame/
