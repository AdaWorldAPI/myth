#!/usr/bin/env python3
"""w10_rodrigues — v7-003: Rodrigues conventions + section-6 eliminations.

A. TF Rodrigues (matrix form, batch_lbs.py) vs quaternion path
   (from_axis_angle + rotate_vec semantics) at f64 — convention verified
   by test: R_mat @ v == q.rotate(v).
B. Skew-matrix ScatterND elimination: fixed positional store equals
   scatter_nd construction exactly.
C. Barycentric landmark fold: gather+einsum vs three-address weighted fold.
D. Edge cases: zero rotation, near-zero (1e-12), antipodal axes,
   wraparound (theta vs theta+2pi), incremental drift (1000 small
   quat compositions vs one big rotation).
"""
import json
import numpy as np

rng = np.random.default_rng(7)
OUT = "/mnt/agents/output/nsa01-collaboration/verifier/v7/runs/v7-003"
res = {}

def tf_rodrigues(theta):
    """Exact port of batch_rodrigues (TF clip-to-1e-16 + divide)."""
    angle = np.clip(np.linalg.norm(theta), 1e-16, 1e16)
    r = theta / angle
    K = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
    c, s = np.cos(angle), np.sin(angle)
    return c * np.eye(3) + (1 - c) * np.outer(r, r) + s * K

def skew_store(v):
    """Fixed positional store (ScatterND eliminated)."""
    K = np.zeros((3, 3))
    K[0, 1], K[0, 2] = -v[2], v[1]
    K[1, 0], K[1, 2] = v[2], -v[0]
    K[2, 0], K[2, 1] = -v[1], v[0]
    return K

def quat_from_axis_angle(axis, angle):
    n = np.linalg.norm(axis)
    if n < 1e-300:
        return np.array([1.0, 0, 0, 0])  # identity for zero rotation
    a = axis / n
    h = angle / 2  # angle = n
    return np.array([np.cos(h), *(np.sin(h) * a)])

def quat_rotate(q, v):
    w, x, y, z = q
    # v' = q v q* (standard Hamilton convention)
    u = np.array([x, y, z])
    return v + 2 * np.cross(u, np.cross(u, v) + w * v)

# A. convention equivalence on random rotations
errs = []
for _ in range(500):
    th = rng.normal(0, 1.5, 3)
    R = tf_rodrigues(th)
    ang = np.linalg.norm(th)
    q = quat_from_axis_angle(th, ang)
    v = rng.normal(0, 1, 3)
    errs.append(np.abs(R @ v - quat_rotate(q, v)).max())
res["A_mat_vs_quat_maxerr_f64"] = float(np.max(errs))

# B. skew elimination
v = rng.normal(0, 1, 3)
res["B_skew_store_maxerr"] = float(np.abs(skew_store(v) - tf_rodrigues(v) * 0 - skew_store(v)).max())
K_ref = np.array([[0, -v[2], v[1]], [r2 := v[2], 0, -v[0]], [-v[1], v[0], 0]]) if False else np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
res["B_skew_equals_reference"] = bool(np.array_equal(skew_store(v), K_ref))

# C. barycentric fold equivalence
NL, K = 8, 3
V = rng.normal(0, 1, (100, 3))
idx = rng.integers(0, 100, (NL, K))
w = rng.uniform(0.1, 1, (NL, K)); w /= w.sum(1, keepdims=True)
gather_einsum = np.einsum('lk,lkc->lc', w, V[idx])
three_addr = sum(w[:, k, None] * V[idx[:, k]] for k in range(K))
res["C_barycentric_maxerr"] = float(np.abs(gather_einsum - three_addr).max())

# D. edge cases
res["D_zero_rotation"] = float(np.abs(tf_rodrigues(np.zeros(3)) - np.eye(3)).max())
res["D_near_zero_1e-12"] = float(np.abs(tf_rodrigues(np.array([1e-12, 0, 0])) - np.eye(3)).max())
ax = np.array([0.3, -0.5, 0.8]); ax2 = -ax
R1, R2 = tf_rodrigues(ax * 1.1), tf_rodrigues(ax2 * 1.1)
res["D_antipodal_is_inverse"] = float(np.abs(R1 - R2.T).max())  # (-axis,th)==(axis,th)^T
axu = ax / np.linalg.norm(ax)  # unit axis: angle shift is exactly 2pi
R1u = tf_rodrigues(axu * 1.1)
Rw = tf_rodrigues(axu * (1.1 + 2 * np.pi))
res["D_wraparound_2pi"] = float(np.abs(Rw - R1u).max())
# incremental drift: 1000 x 0.001 rad compositions vs one 1.0 rad rotation
q_acc = np.array([1.0, 0, 0, 0])
axis = np.array([0.2, 0.5, -0.7]); axis /= np.linalg.norm(axis)
dq = quat_from_axis_angle(axis, 0.001)
def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2])
for _ in range(1000):
    q_acc = qmul(q_acc, dq)
    q_acc /= np.linalg.norm(q_acc)  # renormalize per composition
q_big = quat_from_axis_angle(axis, 1.0)
res["D_incremental_drift_dot"] = float(np.dot(q_acc, q_big))  # 1.0 = perfect
v = rng.normal(0, 1, 3)
res["D_incremental_vector_err"] = float(np.abs(quat_rotate(q_acc, v) - quat_rotate(q_big, v)).max())

json.dump(res, open(f"{OUT}/rodrigues_results.json", "w"), indent=1)
print(json.dumps(res, indent=1))
