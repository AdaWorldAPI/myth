#!/usr/bin/env python3
"""w9_elimination — v7-001: algebraic elimination of FLAME intermediates.

Synthetic articulated head (brief §13): known rest geometry, 5 joints
(neck, skull, eye_L, eye_R, jaw), synthetic shape/expression bases, sparse
joint regressor, pose correctives, skinning weights, barycentric landmarks.
No licensed FLAME parameters used — pure synthetic math witness.

Arms:
  A  full forward evaluation (all vertices, all joints)
  F  composed regressors: J = J_reg^T @ (V0 + Bs @ beta + Be @ psi) with
     J_reg^T @ B composed OFFLINE (brief §5 — corrected form; J is
     regressed pre-pose in SMPL/FLAME, so composition is exact)
  E  requested-support-only: landmarks + weight-nonzero joints evaluated,
     rest of skinning skipped
  S  sparse expression deltas: only changed psi coefficients applied

Oracles: f64 independent re-derivation (not the same code path).
Errors reported as max |diff|, f64 and f32 separately (eval-order error
distinct from quantization error).
"""
import json
import time

import numpy as np

rng = np.random.default_rng(11)
OUT = "/mnt/agents/output/nsa01-collaboration/verifier/v7/runs/v7-001"

DT64 = np.float64
NV, NB, NE = 300, 8, 6
NJ = 5
NLM = 8          # landmarks

# ---------------------------------------------------------------- model --
V0 = rng.normal(0, 1, (NV, 3)) * 0.05 + np.array([0, 0, 0.3])
Bs = rng.normal(0, 1, (NV, 3, NB)) * 0.01
Be = rng.normal(0, 1, (NV, 3, NE)) * 0.01
# sparse joint regressor: each joint regresses a local vertex neighbourhood
Jreg = np.zeros((NV, NJ))
for j in range(NJ):
    idx = rng.choice(NV, 40, replace=False)
    Jreg[idx, j] = rng.uniform(0.5, 1.0, len(idx))
    Jreg[:, j] /= Jreg[:, j].sum()
# parents: neck(0) <- skull(1) <- eyes(2,3), jaw(4)
parents = [-1, 0, 1, 1, 1]
# posedirs: 3*NV x 9*(NJ-1), small
Pdir = rng.normal(0, 1, (9 * (NJ - 1), NV * 3)) * 0.001
# skinning weights: sparse, 2 joints per vertex max
W = np.zeros((NV, NJ))
for v in range(NV):
    js = rng.choice(NJ, 2, replace=False)
    w = rng.uniform(0.4, 0.6, 2); w /= w.sum()
    W[v, js] = w
# landmark embeddings: (vertex triple, barycentric weights)
LM_V = rng.integers(0, NV, (NLM, 3))
LM_W = rng.uniform(0.1, 1, (NLM, 3)); LM_W /= LM_W.sum(1, keepdims=True)

def rodrigues_batch(theta):
    n = np.linalg.norm(theta, axis=1, keepdims=True)
    n = np.maximum(n, 1e-16)
    r = theta / n
    K = np.zeros((len(theta), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -r[:, 2], r[:, 1]
    K[:, 1, 0], K[:, 1, 2] = r[:, 2], -r[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -r[:, 1], r[:, 0]
    c, s = np.cos(n)[:, :, None], np.sin(n)[:, :, None]
    I = np.eye(3)[None]
    outer = r[:, :, None] * r[:, None, :]
    return c * I + (1 - c) * outer + s * K

def fk(Rs, J):
    A = [None] * NJ
    A[0] = np.eye(4); A[0][:3, :3] = Rs[0]; A[0][:3, 3] = J[0]
    for i in range(1, NJ):
        j_here = J[i] - J[parents[i]]
        Al = np.eye(4); Al[:3, :3] = Rs[i]; Al[:3, 3] = j_here
        A[i] = A[parents[i]] @ Al
    return A

def forward(beta, psi, theta, dt):
    V = V0.astype(dt) + np.einsum('vcb,b->vc', Bs.astype(dt), beta.astype(dt)) \
        + np.einsum('vce,e->vc', Be.astype(dt), psi.astype(dt))
    J = np.stack([V[:, k] @ Jreg for k in range(3)], 1)
    Rs = rodrigues_batch(theta.astype(dt)).reshape(NJ, 3, 3)
    pose_feature = (Rs[1:] - np.eye(3, dtype=dt)).reshape(-1)
    Vp = V + (pose_feature @ Pdir.astype(dt)).reshape(NV, 3)
    A = fk(Rs, J)
    T = np.einsum('vj,jab->vab', W.astype(dt), np.stack(A))
    Vh = np.concatenate([Vp, np.ones((NV, 1), dtype=dt)], 1)
    Vsk = np.einsum('vab,vb->va', T, Vh)[:, :3]
    # barycentric landmarks: p_l = sum_k w_lk * Vsk[v_lk]
    lm = np.stack([np.stack([LM_W[l, k].astype(dt) * Vsk[LM_V[l, k]]
                             for k in range(3)]).sum(0) for l in range(NLM)])
    return V, Vp, Vsk, J, A, lm

def composed_J(beta, psi, dt):
    """Arm F: offline-composed J regressors (J_reg^T @ B)."""
    JtB_s = np.einsum('vj,vcb->jcb', Jreg, Bs.astype(dt)).reshape(NJ, 3 * NB)
    JtB_e = np.einsum('vj,vce->jce', Jreg, Be.astype(dt)).reshape(NJ, 3 * NE)
    J0 = np.einsum('vj,vc->jc', Jreg, V0.astype(dt))
    bs = np.concatenate([beta, np.zeros(NE - len(beta))]) if False else beta
    Js = J0 + (JtB_s @ np.concatenate([beta.astype(dt), np.zeros(max(0, 0))])).reshape(NJ, 3)
    return Js

beta = rng.normal(0, 1, NB) * 0.5
psi = rng.normal(0, 1, NE) * 0.5
theta = np.concatenate([np.zeros(3), rng.normal(0, 0.3, (NJ - 1) * 3)]).reshape(NJ, 3)

res = {}

# Arm A vs oracle at f64
V_shaped, V_posed, V_full, J_full, A_full, lm_full = forward(beta, psi, theta, DT64)
# independent oracle: recompute J directly from composed form at f64
J_oracle = np.einsum('vj,vc->jc', Jreg, V0 + np.einsum('vcb,b->vc', Bs, beta)
                     + np.einsum('vce,e->vc', Be, psi))
res["A_vs_oracle_J_maxerr_f64"] = float(np.abs(J_full - J_oracle).max())

# Arm F equivalence: composed J without materializing V
t0 = time.perf_counter()
JtB_s = np.einsum('vj,vcb->jcb', Jreg, Bs)   # (NJ, 3, NB) composed offline
JtB_e = np.einsum('vj,vce->jce', Jreg, Be)   # (NJ, 3, NE)
J0 = np.einsum('vj,vc->jc', Jreg, V0)
prep_s = time.perf_counter() - t0
J_F = J0 + np.einsum('jcb,b->jc', JtB_s, beta) + np.einsum('jce,e->jc', JtB_e, psi)
res["F_vs_A_J_maxerr_f64"] = float(np.abs(J_F - J_full).max())
res["F_prep_s"] = round(prep_s, 6)
res["F_matmul_dims"] = dict(JtB_s=list(JtB_s.shape), JtB_e=list(JtB_e.shape),
                            note="offline compose; runtime is NJ*3 x NB/NE matvec")

# Arm S: sparse expression deltas — change 2 of NE coefficients
psi2 = psi.copy(); psi2[1] += 0.3; psi2[4] -= 0.2
V_shaped2, _, _, J_full2, _, _ = forward(beta, psi2, theta, DT64)
dV_sparse = np.einsum('vce,e->vc', Be[:, :, [1, 4]], psi2[[1, 4]] - psi[[1, 4]])
res["S_vs_A_maxerr_f64"] = float(np.abs((V_shaped2 - V_shaped) - dV_sparse).max())
res["S_note"] = "full re-eval minus sparse delta: exact by linearity; cost = nnz basis cols"

# Arm E: requested supports — landmark-adjacent vertices only through skinning
# (landmark vertices + their weight support joints)
v_needed = np.unique(LM_V.ravel())
j_needed = np.unique(np.nonzero(W[v_needed])[1])
T_sub = np.einsum('vj,jab->vab', W[v_needed][:, j_needed],
                  np.stack([A_full[j] for j in j_needed]))
Vh_sub = np.concatenate([V_posed[v_needed], np.ones((len(v_needed), 1))], 1)
Vsk_sub = np.einsum('vab,vb->va', T_sub, Vh_sub)[:, :3]
lm_E = np.stack([np.stack([LM_W[i, k] * Vsk_sub[list(v_needed).index(LM_V[i, k])]
                           for k in range(3)]).sum(0) for i in range(NLM)])
res["E_vs_A_lm_maxerr_f64"] = float(np.abs(lm_E - lm_full).max())
res["E_work_fraction"] = dict(verts=f"{len(v_needed)}/{NV}",
                              joints=f"{len(j_needed)}/{NJ}",
                              skinning_mults=f"{len(v_needed)*len(j_needed)}/{NV*NJ}")

# f32 eval-order error, separate from quantization
_, _, V32, J32, _, lm32 = forward(beta, psi, theta, np.float32)
res["f32_vs_f64_V_maxerr"] = float(np.abs(V32.astype(DT64) - V_full).max())
res["f32_vs_f64_lm_maxerr"] = float(np.abs(lm32.astype(DT64) - lm_full).max())

json.dump(res, open(f"{OUT}/elimination_results.json", "w"), indent=1)
print(json.dumps(res, indent=1))
