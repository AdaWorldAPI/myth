"""P3, standalone: the #2421 exact-sums Codec9 coded Blendshape lane on a needle-dump directory.

The lane: every activation tensor is a Codec9 needle, c = round_ties_even(x / s_t), s_t = max|x_t| / 255
over the calibration rows; conv/depthwise and MEAN/SUM accumulate exactly and round ONCE into the output
needle; ADD/SUB/MUL/DIV/SQUARED_DIFFERENCE are one table read T[a, b]; unary ops one row read; positional
ops exact. The score output is read as the needle u = round(255 * score): the 1/255 scale is set on the
whole positional chain back to the score LOGISTIC (the 2026-12-17 fix).

usage: python -I p3_blendshape_coded.py ORACLE MODEL FIXTURE_INPUTS DUMP_DIR
  ORACLE          lance-graph main: crates/lance-graph-tflite/tools/face_models_oracle.py
  MODEL           MediaPipe face_blendshapes.tflite (SHA-256 pinned by the oracle)
  FIXTURE_INPUTS  myth: tests/fixtures/blendshape-v2-oracle/inputs_67x146x2.f32 (calibration rows 0..32)
  DUMP_DIR        the agreed contract: rows.tsv (present_myth, seg_myth) + inputs_myth.f32 [rows][1][146][2]
Writes into DUMP_DIR: p3_coded_<N>x52.i16, p3_ref_<N>x52.i16, p3_rows.npy, needles_coded.u8, and the
present_coded / seg_coded columns of rows.tsv (a row with a wide output needle is absent, counted).
Then: collab DUMP_DIR myth coded."""
import hashlib
import os
import sys
import types

import numpy as np

ORACLE, MODEL, FIXTURE, D = sys.argv[1:5]
_lit = types.ModuleType("ai_edge_litert")  # the oracle imports LiteRT; the truth path never uses it
_lit.interpreter = types.ModuleType("ai_edge_litert.interpreter")
sys.modules["ai_edge_litert"] = _lit
sys.modules["ai_edge_litert.interpreter"] = _lit.interpreter
O = {"__name__": "oracle"}
_text = open(ORACLE).read()
exec(_text, O)
_src = _text[_text.index("def run_f64(") : _text.index("class Codec9Sim")]
_src = _src.replace("def run_f64(", "def run_all(").replace(
    "return [v[g] for g in [gr.g.Outputs(j) for j in range(gr.g.OutputsLength())]]", "return v")
exec(_src, O)
raw = open(MODEL, "rb").read()
assert hashlib.sha256(raw).hexdigest() == O["SHA"]["blendshape"], "not the pinned blendshape model"


class harness:  # the names the lane code reads
    run_all = staticmethod(O["run_all"])


tfl, windows = O["tflite"], O["windows"]
GR = O["Graph"](raw)
KIND = "blendshape"
lines = open(os.path.join(D, "rows.tsv")).read().splitlines()
hd = lines[0].split("\t")
body = [l.split("\t") for l in lines[1:]]
pm = hd.index("present_myth")
present = [i for i, r in enumerate(body) if r[pm] == "1"]
VIDEO = np.fromfile(os.path.join(D, "inputs_myth.f32"), "<f4").reshape(len(body), 1, 146, 2)[present].astype(np.float64)
X = np.fromfile(FIXTURE, "<f4").reshape(67, 1, 146, 2).astype(np.float64)
X = np.concatenate([X, VIDEO])
CAL, HOLD, inp = list(range(33)), list(range(67, 67 + len(VIDEO))), (lambda i: X[i])


# ---- ablation hook (added): one rounding function for every site; counts per mode ----
import json as _json
MODE = os.environ["P3_ROUND"]  # "even" = np.round (as shipped); "away" = |x| half-up, then sign
POW2 = {"n": 0, "shifted": 0, "maxk": 0, "zero_div": 0}
POW2_PAIRS = []
RES = int(os.environ.get("P3_RES", "0"))  # residue bits: every tensor carried at needle scale / 2^RES
F = float(1 << RES)
STATS = {"calls": 0,"values": 0, "half_ties": 0, "neg_to_zero": 0, "tie_moves": 0}
def R(x):
    a = np.asarray(x, np.float64)
    STATS["calls"] += 1; STATS["values"] += a.size
    fin = np.isfinite(a)
    frac = np.abs(a) - np.floor(np.abs(a))
    tie = fin & (frac == 0.5)
    STATS["half_ties"] += int(tie.sum())
    even = np.round(a)
    away = np.sign(a) * np.floor(np.abs(a) + 0.5)
    STATS["tie_moves"] += int((tie & (even != away)).sum())
    r = even if MODE == "even" else away
    STATS["neg_to_zero"] += int((fin & (a < 0) & (r == 0)).sum())
    return r + 0.0  # no signed zero survives the later integer cast in either mode


class GuardRefusal(Exception):
    """The DIV guard refused an operand pair: the frame gets no coded result (fail closed)."""


def pow2_guard(p0, p1, lim, mode):
    """ndarray #466 `guard_div_operands_pow2`, elementwise, in integers.

    k is the smallest shift with max(|n|, |d|) / 2^k fitting `lim` (bit length of
    (peak - 1) // lim, as #466 computes it, no float logarithm); each magnitude is
    rounded once (ties to even, or half up for `away`), then the sign is applied, so
    a rounded zero is +0. Returns (n', d', k, refused): refused marks an original zero
    divisor or one the shift rounded to zero. A caller must not read a table for a
    refused element."""
    p0, p1 = np.broadcast_arrays(np.asarray(p0, np.int64), np.asarray(p1, np.int64))
    if lim <= 0:
        raise ValueError("guard limit must be positive")

    # -(p + 1) + 1 would also avoid signed overflow, but p + 1 itself overflows
    # at INT64_MAX under np.where's eager evaluation. Bitwise-not is total:
    # for negative p, ~p = |p| - 1, including INT64_MIN.
    def magnitude(p):
        return np.where(
            p >= 0,
            p.astype(np.uint64),
            (~p).astype(np.uint64) + np.uint64(1),
        )

    m0, m1 = magnitude(p0), magnitude(p1)
    peak = np.maximum(m0, m1)
    k = np.zeros(peak.shape, np.int64)
    threshold = np.uint64(lim)
    while True:
        over = peak > threshold
        if not over.any():
            break
        k += over
        threshold <<= 1

    def rnd(mag):
        shift = k.astype(np.uint64)
        q = mag >> shift
        r = mag & ((np.uint64(1) << shift) - 1)
        half_shift = np.maximum(k, 1).astype(np.uint64) - 1
        half = np.where(k > 0, np.uint64(1) << half_shift, np.uint64(0))
        if mode == "even":
            up = (k > 0) & ((r > half) | ((r == half) & ((q & 1) == 1)))
        else:
            up = (k > 0) & (r >= half)
        return q + up

    r0, r1 = rnd(m0).astype(np.int64), rnd(m1).astype(np.int64)
    q0 = np.where(p0 < 0, -r0, r0)
    q1 = np.where(p1 < 0, -r1, r1)
    refused = (p1 == 0) | (q1 == 0)
    return q0, q1, k, refused


def _guard_selftest():
    """The #466 witnesses (lim 255): both counterexamples refuse, safe pairs pass."""
    def g(n, d, mode):
        q0, q1, k, ref = pow2_guard(np.array([n]), np.array([d]), 255, mode)
        return (int(q0[0]), int(q1[0]), int(k[0]), bool(ref[0]))
    assert g(510, 1, "even")[3] and g(1024, 1, "away")[3], "rounded-zero divisors must refuse"
    assert g(512, 0, "away")[3], "an original zero divisor must refuse"
    assert g(510, 2, "even") == (255, 1, 1, False) and g(1020, 2, "away") == (255, 1, 2, False)
    assert g(-1020, -2, "away") == (-255, -1, 2, False) and g(300, -300, "away") == (150, -150, 1, False)
    assert g(255, -255, "even") == (255, -255, 0, False) and g(0, 7, "even") == (0, 7, 0, False)
    assert g(256, 1, "even") == (128, 0, 1, True) and g(256, 1, "away") == (128, 1, 1, False)
    assert g(2**63 - 1, 1, "even") == (128, 0, 56, True)
    assert g(-(2**63), 1, "away") == (-128, 0, 56, True)
    assert g(1, -(2**63), "even") == (0, -128, 56, False)
    assert g(-(2**63), -(2**63), "away") == (-128, -128, 56, False)


if os.environ.get("P3_POW2_DIV") == "1":
    _guard_selftest()
# ---- the lane, verbatim from codec9_e2e.py (lines 37..215) ----
L = 255
CODES = np.arange(-L, L + 1)
BUDGET = 1 - 178 / 65536
POS = ("RESHAPE", "TRANSPOSE", "STRIDED_SLICE", "PAD", "MAX_POOL_2D")

CV = {}
for name, o, ins, outs in GR.ops:
    if name == "DEQUANTIZE" and ins[0] in GR.consts:
        CV[outs[0]] = GR.consts[ins[0]].astype(np.float64)
for i, c in GR.consts.items():
    CV.setdefault(i, c)

amax = {}  # calibration: per-tensor max|x| over fixture rows 0..32 (CAL, set above)
for i in CAL:
    for t, x in harness.run_all(GR, inp(i)).items():
        if t in CV:
            continue
        a = np.asarray(x)
        if a.dtype.kind == "f" and a.size:
            amax[t] = max(amax.get(t, 0.0), float(np.abs(a).max()))
# Diagnostic arm (added): extend the calibration population with the EVEN held-out faces,
# for the entry chain only (the input and the first 7 coded ops) or for every tensor.
# Evaluate on the odd faces only (summarize.py ROWS=odd). Off unless P3_CAL_SCOPE is set.
CAL_SCOPE = os.environ.get("P3_CAL_SCOPE", "")
if CAL_SCOPE:
    first7 = [k for k, op in enumerate(GR.ops) if op[0] != "DEQUANTIZE"][:7]
    entry = {GR.g.Inputs(0)} | {GR.ops[k][3][0] for k in first7}
    for j, i in enumerate(range(67, 67 + len(VIDEO))):
        if j % 2:
            continue
        for t, x in harness.run_all(GR, inp(i)).items():
            if t in CV or (CAL_SCOPE == "entry" and t not in entry):
                continue
            a = np.asarray(x)
            if a.dtype.kind == "f" and a.size:
                amax[t] = max(amax.get(t, 0.0), float(np.abs(a).max()))
S = {t: (m / L if m > 0 else 1.0) for t, m in amax.items()}
IN = GR.g.Inputs(0)
for name, o, ins, outs in GR.ops:  # positional ops keep their input's scale
    if name in POS:
        S[outs[0]] = S[ins[0]]


def enc(x, s):
    """Codec9 needle, wide allowed (the checked encode); touched zero is +0."""
    return R(np.asarray(x, np.float64) / s).astype(np.int64) + 0


def sat(c):
    return np.clip(c, -L, L)


TAB = {}


def tables(k):
    if k in TAB:
        return TAB[k]
    name, o, ins, outs = GR.ops[k]
    so = S[outs[0]]
    t = {}
    if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        w, b = CV[ins[1]], CV[ins[2]]
        ax = 0 if name == "CONV_2D" else 3
        red = tuple(i for i in range(4) if i != ax)
        sw = np.abs(w).max(axis=red, keepdims=True) / L
        sw[sw == 0] = 1.0
        t["w"] = enc(w, sw).astype(np.float64)
        swv = sw.reshape(-1)
        t["mult"] = swv * S[ins[0]] / so
        t["bias"] = R(b / (swv * S[ins[0]]))
    elif name in ("ADD", "SUB", "MUL", "DIV", "SQUARED_DIFFERENCE"):
        f = {"ADD": np.add, "SUB": np.subtract, "MUL": np.multiply,
             "DIV": lambda p, r: p / np.where(r == 0, np.nan, r),
             "SQUARED_DIFFERENCE": lambda p, r: (p - r) ** 2}[name]
        sc = []
        for j in (0, 1):
            if ins[j] in CV:
                m = float(np.abs(CV[ins[j]]).max())
                s = m / L if m > 0 else 1.0
                t[f"c{j}"] = sat(enc(CV[ins[j]], s))
                sc.append(s)
            else:
                sc.append(S[ins[j]])
        with np.errstate(all="ignore"):
            v = f(CODES[:, None] * sc[0], CODES[None, :] * sc[1]) / so
        t["T"] = np.where(np.isfinite(v), R(v), 0).astype(np.int64)
    elif name == "PRELU":
        al = np.asarray(CV[ins[1]]).reshape(-1)
        rep = CODES * S[ins[0]]
        t["rows"] = np.stack([R(np.where(rep >= 0, rep, rep * a_) / so) for a_ in al]).astype(np.int64)
    elif name in ("RELU", "LOGISTIC", "SQRT", "RSQRT", "NEG"):
        f = {"RELU": lambda z: np.maximum(z, 0), "LOGISTIC": lambda z: 1 / (1 + np.exp(-z)),
             "SQRT": np.sqrt, "RSQRT": lambda z: 1 / np.sqrt(np.maximum(z, 1e-30)),
             "NEG": lambda z: -z}[name]
        t["row"] = R(f(CODES * S[ins[0]]) / so).astype(np.int64)
    elif name == "CONCATENATION":
        t["rows"] = [sat(enc(CV[i], so)) if i in CV else R(CODES * S[i] / so).astype(np.int64) for i in ins]
    TAB[k] = t
    return t


class Count:
    def __init__(self):
        self.wide = {}
        self.satread = {}
        self.cur = None  # "pos:OPNAME" of the op being executed (set by the run loop)
        self.frame = {}  # saturated table reads of the current frame, per op

    def saturated(self, tens, n):
        self.satread[tens] = self.satread.get(tens, 0) + n
        self.frame[self.cur] = self.frame.get(self.cur, 0) + n


def _split(c, tens, cnt):
    """Fine code -> (needle index i0 in [0, 2L-1], fraction t); counts saturated reads."""
    x = np.asarray(c, np.float64) / F
    over = np.abs(x) > L
    if over.any():
        cnt.saturated(tens, int(over.sum()))
    x = np.clip(x, -L, L)
    i0 = np.clip(np.floor(x), -L, L - 1)
    return (i0 + L).astype(np.int64), x - i0


def interp1(row, c, tens, cnt):
    i0, tt = _split(c, tens, cnt)
    return R((row[i0] * (1 - tt) + row[i0 + 1] * tt) * F).astype(np.int64)


def run_op(k, a, cnt):
    """Execute op k on needle inputs a (list aligned with ins; constants are skipped)."""
    name, o, ins, outs = GR.ops[k]
    so = S.get(outs[0])
    if name in POS:
        x = a[0]
        if name == "RESHAPE":
            return x.reshape(GR.shape(outs[0]))
        if name == "TRANSPOSE":
            return np.transpose(x, [int(i) for i in CV[ins[1]]])
        if name == "PAD":
            p = np.asarray(CV[ins[1]]).astype(int)
            sl = []
            for d in range(x.ndim):
                sl.append(slice(int(p[d, 0]), int(p[d, 1])))
            return np.pad(x, sl)
        if name == "STRIDED_SLICE":
            opt = GR.options(o, tfl.StridedSliceOptions)
            b_, e_, s_ = (np.asarray(CV[i]) for i in ins[1:4])
            sl = []
            for d in range(x.ndim):
                bb = None if opt.BeginMask() >> d & 1 else int(b_[d])
                ee = None if opt.EndMask() >> d & 1 else int(e_[d])
                sl.append(int(b_[d]) if opt.ShrinkAxisMask() >> d & 1 else slice(bb, ee, int(s_[d])))
            return x[tuple(sl)]
        opt = GR.options(o, tfl.Pool2DOptions)
        r = None
        for _, _, win in windows(x, opt.FilterHeight(), opt.FilterWidth(), opt.StrideH(), opt.StrideW(), opt.Padding(), -(1 << 40)):
            r = win if r is None else np.maximum(r, win)
        return np.maximum(r, 0) if opt.FusedActivationFunction() == 1 else r
    t = tables(k)
    if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        opt = GR.options(o, tfl.Conv2DOptions if name == "CONV_2D" else tfl.DepthwiseConv2DOptions)
        w = t["w"]
        x = a[0].astype(np.float64)
        acc = 0.0
        for ky, kx, win in windows(x, w.shape[1], w.shape[2], opt.StrideH(), opt.StrideW(), opt.Padding(), 0.0):
            if name == "CONV_2D":
                acc = acc + np.tensordot(win, w[:, ky, kx, :], axes=([3], [1]))
            else:
                acc = acc + win * w[0, ky, kx, :]
        acc = acc + t["bias"] * F  # exact integers (well inside 2^53); fine input scale
        c = R(acc * t["mult"]).astype(np.int64)  # ONE rounding into the output needle
        if opt.FusedActivationFunction() == 1:
            c = np.maximum(c, 0)
        cnt.wide[outs[0]] = cnt.wide.get(outs[0], 0) + int((np.abs(c) > L * F).sum())
        return c
    if name in ("MEAN", "SUM"):
        opt = GR.options(o, tfl.ReducerOptions)
        axes = tuple(int(i) for i in np.asarray(CV[ins[1]]).reshape(-1))
        n = int(np.prod([a[0].shape[d] for d in axes]))
        tot = a[0].astype(np.float64).sum(axis=axes, keepdims=bool(opt.KeepDims()))
        c = R(tot * S[ins[0]] / ((n if name == "MEAN" else 1) * so)).astype(np.int64)
        cnt.wide[outs[0]] = cnt.wide.get(outs[0], 0) + int((np.abs(c) > L).sum())
        return c

    def idx(c, tens):
        over = np.abs(c) > L
        if over.any():
            cnt.saturated(tens, int(over.sum()))
        return sat(c) + L

    if name in ("ADD", "SUB", "MUL", "DIV", "SQUARED_DIFFERENCE"):
        p0 = t["c0"] if "c0" in t else a[0]
        p1 = t["c1"] if "c1" in t else a[1]
        # Codex power-of-two arm (added, P3_POW2_DIV=1): before the DIV table read, shift numerator
        # and divisor codes right by the common k of ndarray #466 (`pow2_guard`), so both fit the
        # table; the real ratio is invariant, the shifted-out bits are lost. FAIL CLOSED: an original
        # or rounded zero divisor raises GuardRefusal; the frame then has no coded result.
        if name == "DIV" and os.environ.get("P3_POW2_DIV") == "1":
            p0, p1 = np.broadcast_arrays(np.asarray(p0, np.int64), np.asarray(p1, np.int64))
            q0, q1, kk, refused = pow2_guard(p0, p1, int(L * F), MODE)
            POW2["shifted"] += int((kk > 0).sum()); POW2["maxk"] = max(POW2["maxk"], int(kk.max()))
            POW2["zero_div"] += int(((q1 == 0) & (p1 != 0)).sum()); POW2["n"] += int(p0.size)
            POW2["orig_zero_div"] = POW2.get("orig_zero_div", 0) + int((p1 == 0).sum())
            POW2_PAIRS.append(np.stack([p0.ravel(), p1.ravel(), q0.ravel(), q1.ravel()], 1))
            if refused.any():
                raise GuardRefusal(f"{int(refused.sum())} refused DIV operand pairs")
            p0, p1 = q0, q1
        if RES:
            p0 = p0 * F if "c0" in t else p0  # a constant operand is an exact needle
            p1 = p1 * F if "c1" in t else p1
            i0, tx = _split(p0, ins[0], cnt)
            j0, ty = _split(p1, ins[1], cnt)
            T_ = t["T"].astype(np.float64)
            v = (T_[i0, j0] * (1 - tx) * (1 - ty) + T_[i0 + 1, j0] * tx * (1 - ty)
                 + T_[i0, j0 + 1] * (1 - tx) * ty + T_[i0 + 1, j0 + 1] * tx * ty)
            return R(v * F).astype(np.int64)
        return t["T"][idx(np.asarray(p0), ins[0]), idx(np.asarray(p1), ins[1])]
    if name == "PRELU":
        rows = t["rows"]
        if RES:
            i0, tt = _split(a[0], ins[0], cnt)
            ch = np.arange(i0.shape[-1]) if rows.shape[0] > 1 else np.zeros(i0.shape[-1], int)
            return R((rows[ch, i0] * (1 - tt) + rows[ch, i0 + 1] * tt) * F).astype(np.int64)
        ix = idx(a[0], ins[0])
        ch = np.arange(ix.shape[-1]) if rows.shape[0] > 1 else np.zeros(ix.shape[-1], int)
        return rows[ch, ix]
    if name in ("RELU", "LOGISTIC", "SQRT", "RSQRT", "NEG"):
        return interp1(t["row"], a[0], ins[0], cnt) if RES else t["row"][idx(a[0], ins[0])]
    if name == "CONCATENATION":
        opt = GR.options(o, tfl.ConcatenationOptions)
        parts = [(r * int(F) if i in CV else interp1(r, x, i, cnt)) if RES else (r if i in CV else r[idx(x, i)])
                 for r, x, i in zip(t["rows"], a, ins)]  # constant: its needle in the output scale
        return np.concatenate(parts, axis=opt.Axis())
    raise NotImplementedError(name)



# ---- run: needles end to end, the score scale on the whole chain ----
OPS = [k for k, op in enumerate(GR.ops) if op[0] != "DEQUANTIZE"]
OUT = GR.g.Outputs(0)
_prod = {GR.ops[k][3][0]: k for k in OPS}
_t = OUT
S[_t] = 1 / L
while GR.ops[_prod[_t]][0] in POS:
    _t = GR.ops[_prod[_t]][2][0]
    S[_t] = 1 / L
IN = GR.g.Inputs(0)
cnt = Count()
coded, ref = [], []
FIXK = int(os.environ.get("P3_FIX_BEFORE", "0"))
FIX_ONLY = {int(p) for p in os.environ.get("P3_FIX_ONLY", "").split(",") if p}
EXACT_OP = {int(p) for p in os.environ.get("P3_EXACT_OP", "").split(",") if p}
EXACT_SAT = os.environ.get("P3_EXACT_SAT", "1") == "1"
if os.environ.get("P3_LIST_OPS"):
    with open(os.environ["P3_LIST_OPS"], "w") as fh:
        for pos, k in enumerate(OPS):
            nm, o, ins_, outs_ = GR.ops[k]
            fh.write(f"{pos}\t{k}\t{nm}\t{GR.shape(outs_[0])}\n")
def _post_op(pos, k, name, ins, outs, cv, refv):
    # Oracle substitution (added): the first FIXK ops take the oracle's own value,
    # encoded at the same calibrated scale, so only ops from FIXK on are coded.
    if pos < FIXK or pos in FIX_ONLY:
        cv[outs[0]] = enc(refv[outs[0]], S[outs[0]])
    # Exact-op control (added): a binary op at position pos computed in f64 from its CODED
    # operands (decoded at their scales; saturated to ±255 as the table read would, or wide),
    # then encoded once. Separates the 511×511 table's rounding from operand saturation.
    if pos in EXACT_OP and name in ("DIV", "MUL", "ADD", "SUB"):
        ops_ = [(CV[i_] if i_ in CV else (sat(cv[i_]) if EXACT_SAT else cv[i_]) * S[i_]) for i_ in ins[:2]]
        p0, p1 = (np.asarray(v, np.float64) for v in ops_)
        f = {"DIV": np.divide, "MUL": np.multiply, "ADD": np.add, "SUB": np.subtract}[name]
        cv[outs[0]] = enc(f(p0, p1), S[outs[0]])


CENSUS, REFUSED = [], []  # per frame: saturated table reads per op; frames the guard refused
FORCE_REFUSE = {int(p) for p in os.environ.get("P3_FORCE_REFUSE", "").split(",") if p}  # can-fire check
for n_i, i in enumerate(HOLD):
    x = inp(i)
    refv = harness.run_all(GR, x)
    ref.append(np.round(np.asarray(refv[OUT]).reshape(-1) / S[OUT]).astype(np.int64) + 0)  # oracle: unchanged
    cv = {IN: enc(x, S[IN] / F)}
    cnt.frame = {}
    try:
        if n_i in FORCE_REFUSE:
            raise GuardRefusal("forced (P3_FORCE_REFUSE)")
        for pos, k in enumerate(OPS):
            name, o, ins, outs = GR.ops[k]
            cnt.cur = f"{pos}:{name}"
            cv[outs[0]] = run_op(k, [cv[i_] if i_ >= 0 and i_ not in CV else None for i_ in ins], cnt)
            _post_op(pos, k, name, ins, outs, cv, refv)
    except GuardRefusal as e:
        REFUSED.append(n_i)
        CENSUS.append({"row": n_i, "refused": str(e), "satread": dict(cnt.frame)})
        coded.append(np.full(52, -1, np.int64))  # no coded result: excluded downstream, never a value
        print(f"row {n_i + 1}/{len(HOLD)} REFUSED: {e}", file=sys.stderr, flush=True)
        continue
    CENSUS.append({"row": n_i, "refused": None, "satread": dict(cnt.frame)})
    coded.append(R(np.asarray(cv[OUT]).reshape(-1) / F).astype(np.int64))
    print(f"row {n_i + 1}/{len(HOLD)}", file=sys.stderr, flush=True)
coded, ref = np.stack(coded), np.stack(ref)
n = len(present)
np.save(os.path.join(D, "p3_refused.npy"), np.array(REFUSED, np.int64))
with open(os.path.join(D, "p3_frame_census.json"), "w") as fh:
    _json.dump(CENSUS, fh)
coded.astype("<i2").tofile(os.path.join(D, f"p3_coded_{n}x52.i16"))
ref.astype("<i2").tofile(os.path.join(D, f"p3_ref_{n}x52.i16"))
np.save(os.path.join(D, "p3_rows.npy"), np.array(present))
# collab inputs
for col in ("seg_coded", "present_coded"):
    if col not in hd:
        hd.append(col)
        for r in body:
            r.append("0")
sm, pc, sc = hd.index("seg_myth"), hd.index("present_coded"), hd.index("seg_coded")
out = np.zeros((len(body), 52), np.uint8)
for r in body:
    r[pc], r[sc] = "0", r[sm]
wide = 0
for j, i in enumerate(present):
    c = coded[j]
    if j in REFUSED:  # fail closed: absent, never a numeric row
        continue
    if c.min() < 0 or c.max() > 255:
        wide += 1
        continue
    out[i] = c.astype(np.uint8)
    body[i][pc] = "1"
out.tofile(os.path.join(D, "needles_coded.u8"))
text = "\n".join(["\t".join(hd)] + ["\t".join(r) for r in body]) + "\n"
with open(os.path.join(D, "rows.tsv.new"), "w") as fh:
    fh.write(text)
os.replace(os.path.join(D, "rows.tsv.new"), os.path.join(D, "rows.tsv"))
_ok = np.array([j not in REFUSED for j in range(n)], bool)
print(f"P3: {n} rows coded; {len(REFUSED)} refused by the DIV guard (absent); {wide} with a wide output needle (absent); "
      f"saturated table reads {sum(cnt.satread.values())}, wide escapes {sum(cnt.wide.values())}; "
      f"f64 reference vs coded needles differ on {int((coded != ref)[_ok].sum())} of {coded[_ok].size} (refused rows excluded)")

print("ROUNDING", MODE, _json.dumps(STATS))
print("POW2", _json.dumps(POW2))
if POW2_PAIRS and os.environ.get("P3_POW2_DUMP"):
    np.concatenate(POW2_PAIRS).astype("<i8").tofile(os.environ["P3_POW2_DUMP"])  # rows: n, d, n', d'
