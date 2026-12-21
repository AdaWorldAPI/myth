//! Scratch probe (EXO-631 858328c8 + Jan's six-fold ask, not committed). Four regional motion
//! estimators on resident luma codes, all integer folds, exact rational solve in i128; f64 is used
//! only to REPORT a result, never inside an estimate.
//!   TC   temporal centroid: per sign, c±(t-1,t) - c±(t-2,t-1), absolute frame coordinates (Codex).
//!   LK5  five gradient-product folds  Sxx Sxy Syy Sxt Syt, u = -2 adj(A) b / det  (G = raw central
//!        difference = 2·dI/dx, It = raw new - old; the factor 2 restores the derivative scale).
//!   LK6  LK5 + Stt = Σ It²; unexplained energy  E_res = Stt - bᵀA⁻¹b, exact as
//!        E_res·det = Stt·det - bᵀ adj(A) b (scale-free: G's factor 2 cancels), no residual image.
//!   IT1  one refinement: old warped by round(u0) (integer shift, still resident), LK6 again.
//! Fail-closed: det <= 0 (singular), 100·det < tr² (ill-conditioned: single edge), tr < 16·n
//! (low texture: mean |G|² < 16, i.e. under 2 codes/px).
//! Reference motion on the real clip: mean frame-to-frame displacement of the region's landmarks
//! in Myth's dump (an estimate, not ground truth); deformation reference: mean deviation of the
//! region's landmark displacements from that mean (non-rigid part).
//! usage: motionprobe FRAME_DIR LM_MYTH.f32
use std::path::PathBuf;
use std::time::Instant;

const LEFT_EYE: [usize; 16] = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
];
const RIGHT_EYE: [usize; 16] = [
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
];
const MOUTH: [usize; 20] = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
];

fn read_ppm(p: &PathBuf) -> (usize, usize, Vec<u8>) {
    let b = std::fs::read(p).unwrap();
    let parts: Vec<&[u8]> = b.splitn(4, |&c| c == b'\n').collect();
    let d: Vec<usize> = std::str::from_utf8(parts[1])
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    (d[0], d[1], parts[3].to_vec())
}

fn luma(rgb: &[u8]) -> Vec<u8> {
    rgb.chunks_exact(3)
        .map(|p| ((77 * u32::from(p[0]) + 150 * u32::from(p[1]) + 29 * u32::from(p[2])) >> 8) as u8)
        .collect()
}

#[derive(Clone, Copy)]
struct Rect {
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
}

fn region(lm: &[f32], idx: &[usize], w: usize, h: usize) -> Rect {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &i in idx {
        x0 = x0.min(lm[i * 2]);
        y0 = y0.min(lm[i * 2 + 1]);
        x1 = x1.max(lm[i * 2]);
        y1 = y1.max(lm[i * 2 + 1]);
    }
    let (gx, gy) = ((x1 - x0) * 0.15 + 2.0, (y1 - y0) * 0.15 + 2.0);
    let c = |v: f32, hi: usize| (v.max(0.0) as i64).min(hi as i64 - 1);
    Rect {
        x0: c(x0 - gx, w),
        y0: c(y0 - gy, h),
        x1: c(x1 + gx, w),
        y1: c(y1 + gy, h),
    }
}

/// The six folds over a box, old sampled at (x - sx, y - sy).
#[derive(Default, Clone, Copy)]
struct Folds {
    sxx: i64,
    sxy: i64,
    syy: i64,
    sxt: i64,
    syt: i64,
    stt: i64,
    n: i64,
}

fn folds(old: &[u8], new: &[u8], w: usize, h: usize, r: Rect, shift: (i64, i64), six: bool) -> Folds {
    let (w_, h_) = (w as i64, h as i64);
    let mut f = Folds::default();
    for y in r.y0 + 1..r.y1 {
        for x in r.x0 + 1..r.x1 {
            let (ox, oy) = (x - shift.0, y - shift.1);
            if ox < 1 || oy < 1 || ox + 1 >= w_ || oy + 1 >= h_ {
                continue;
            }
            let at = |xx: i64, yy: i64| i64::from(old[(yy * w_ + xx) as usize]);
            let gx = at(ox + 1, oy) - at(ox - 1, oy);
            let gy = at(ox, oy + 1) - at(ox, oy - 1);
            let it = i64::from(new[(y * w_ + x) as usize]) - at(ox, oy);
            f.sxx += gx * gx;
            f.sxy += gx * gy;
            f.syy += gy * gy;
            f.sxt += gx * it;
            f.syt += gy * it;
            if six {
                f.stt += it * it;
            }
            f.n += 1;
        }
    }
    f
}

/// Branch-free interior-only fold, no shift: per row, i16 differences and i32 products summed into
/// i32 row partials (|product| <= 65,025, so rows up to 33,000 px cannot overflow i32), widened to
/// i64 per row. Written for the auto-vectoriser (contiguous slices, no bounds checks in the loop).
fn folds_fast(old: &[u8], new: &[u8], w: usize, r: Rect) -> Folds {
    let mut f = Folds::default();
    let (x0, x1) = ((r.x0 + 1) as usize, r.x1 as usize); // interior columns x0..x1
    let len = x1 - x0;
    for y in (r.y0 + 1) as usize..r.y1 as usize {
        let row = &old[y * w..(y + 1) * w];
        let up = &old[(y - 1) * w..y * w];
        let dn = &old[(y + 1) * w..(y + 2) * w];
        let nw = &new[y * w..(y + 1) * w];
        let (l, c, rr) = (&row[x0 - 1..x0 - 1 + len], &row[x0..x0 + len], &row[x0 + 1..x0 + 1 + len]);
        let (u, d, n) = (&up[x0..x0 + len], &dn[x0..x0 + len], &nw[x0..x0 + len]);
        let (mut a, mut b, mut cc, mut p, mut q, mut t) = (0i32, 0i32, 0i32, 0i32, 0i32, 0i32);
        for i in 0..len {
            let gx = i32::from(rr[i]) - i32::from(l[i]);
            let gy = i32::from(d[i]) - i32::from(u[i]);
            let it = i32::from(n[i]) - i32::from(c[i]);
            a += gx * gx;
            b += gx * gy;
            cc += gy * gy;
            p += gx * it;
            q += gy * it;
            t += it * it;
        }
        f.sxx += i64::from(a);
        f.sxy += i64::from(b);
        f.syy += i64::from(cc);
        f.sxt += i64::from(p);
        f.syt += i64::from(q);
        f.stt += i64::from(t);
        f.n += len as i64;
    }
    f
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Refusal {
    Singular,
    IllConditioned,
    LowTexture,
}

/// Exact solve. Returns (u numerator x, y, denominator) with u = num / den, and the
/// unexplained-energy numerator E_res·det (same denominator), or a refusal.
struct Solve {
    ux: i128,
    uy: i128,
    den: i128,
    eres_num: i128,
}

fn solve(f: &Folds) -> Result<Solve, Refusal> {
    let (a, b, c) = (i128::from(f.sxx), i128::from(f.sxy), i128::from(f.syy));
    let (p, q) = (i128::from(f.sxt), i128::from(f.syt));
    let det = a * c - b * b;
    let tr = a + c;
    if tr < 16 * i128::from(f.n) {
        return Err(Refusal::LowTexture);
    }
    if det <= 0 {
        return Err(Refusal::Singular);
    }
    if 100 * det < tr * tr {
        return Err(Refusal::IllConditioned);
    }
    // u = -2 A_G^-1 b_G ; A^-1 = adj/det, adj = [[c,-b],[-b,a]]
    let ux = -2 * (c * p - b * q);
    let uy = -2 * (a * q - b * p);
    let quad = p * p * c - 2 * p * q * b + q * q * a; // bᵀ adj(A) b
    Ok(Solve {
        ux,
        uy,
        den: det,
        eres_num: i128::from(f.stt) * det - quad,
    })
}

fn bits(v: i128) -> u32 {
    128 - v.unsigned_abs().leading_zeros()
}

/// Signed-lobe first moments of the change map over a box, absolute coordinates:
/// (P, Σx·p, Σy·p, N, Σx·n, Σy·n).
fn lobes(old: &[u8], new: &[u8], w: usize, r: Rect) -> [i64; 6] {
    let mut s = [0i64; 6];
    for y in r.y0..=r.y1 {
        for x in r.x0..=r.x1 {
            let k = (y * w as i64 + x) as usize;
            let (o, n) = (old[k], new[k]);
            let (p, m) = (i64::from(n.saturating_sub(o)), i64::from(o.saturating_sub(n)));
            s[0] += p;
            s[1] += p * x;
            s[2] += p * y;
            s[3] += m;
            s[4] += m * x;
            s[5] += m * y;
        }
    }
    s
}

/// Eyelid-aperture proxy (specified before evaluation): |Σ (y − y_c)·(new − old)| / n over the
/// box, y_c the box centre row. A lid closing or opening moves a horizontal dark band vertically,
/// which leaves a vertically antisymmetric change map; brightness changes and horizontal motion
/// largely cancel in this moment. Integer fold (i64), f64 only for the ratio.
fn vmoment(old: &[u8], new: &[u8], w: usize, r: Rect) -> f64 {
    let yc = (r.y0 + r.y1) / 2;
    let (mut s, mut n) = (0i64, 0i64);
    for y in r.y0..=r.y1 {
        for x in r.x0..=r.x1 {
            let k = (y * w as i64 + x) as usize;
            s += (y - yc) * (i64::from(new[k]) - i64::from(old[k]));
            n += 1;
        }
    }
    (s.abs() as f64) / (n.max(1) as f64)
}

/// Temporal-centroid displacement from two consecutive pairs' lobes; None = abstain.
fn temporal_centroid(prev: &[i64; 6], cur: &[i64; 6]) -> Option<(f64, f64)> {
    let mut acc = (0.0, 0.0, 0);
    for (m, sx, sy) in [(0, 1, 2), (3, 4, 5)] {
        if prev[m] > 0 && cur[m] > 0 {
            let c = |v: &[i64; 6]| (v[sx] as f64 / v[m] as f64, v[sy] as f64 / v[m] as f64);
            let (a, b) = (c(prev), c(cur));
            acc.0 += b.0 - a.0;
            acc.1 += b.1 - a.1;
            acc.2 += 1;
        }
    }
    (acc.2 > 0).then(|| (acc.0 / f64::from(acc.2), acc.1 / f64::from(acc.2)))
}

fn as_f(s: &Solve) -> (f64, f64) {
    (s.ux as f64 / s.den as f64, s.uy as f64 / s.den as f64)
}

/// Rank-based AUC of `score` for the positive set.
fn auc(score: &[f64], pos: &[bool]) -> f64 {
    let mut idx: Vec<usize> = (0..score.len()).collect();
    idx.sort_by(|&i, &j| score[i].total_cmp(&score[j]));
    let mut rank_sum = 0.0;
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && score[idx[j + 1]] == score[idx[i]] {
            j += 1;
        }
        let r = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            if pos[k] {
                rank_sum += r;
            }
        }
        i = j + 1;
    }
    let np = pos.iter().filter(|&&p| p).count() as f64;
    let nn = pos.len() as f64 - np;
    (rank_sum - np * (np + 1.0) / 2.0) / (np * nn)
}

#[derive(Default)]
struct Stat {
    cos: Vec<f64>,
    epe: Vec<f64>,
    ratio: Vec<f64>,
    abstain: usize,
    ns: u128,
    px: u64,
}

impl Stat {
    fn push(&mut self, u: Option<(f64, f64)>, v: (f64, f64)) {
        match u {
            None => self.abstain += 1,
            Some(u) => {
                let nv = v.0.hypot(v.1);
                let nu = u.0.hypot(u.1);
                self.epe.push((u.0 - v.0).hypot(u.1 - v.1));
                if nv >= 1.0 {
                    self.cos.push(if nu == 0.0 { 0.0 } else { (u.0 * v.0 + u.1 * v.1) / (nu * nv) });
                    self.ratio.push(nu / nv);
                }
            }
        }
    }
    fn line(&mut self, name: &str) -> String {
        let med = |v: &mut Vec<f64>, q: f64| {
            if v.is_empty() {
                return f64::NAN;
            }
            v.sort_by(f64::total_cmp);
            v[((v.len() - 1) as f64 * q) as usize]
        };
        let pos7 = self.cos.iter().filter(|&&c| c > 0.7).count() as f64 / self.cos.len().max(1) as f64 * 100.0;
        format!(
            "{name:5} | moving: median cos {:+.3}, cos>0.7 {:5.1} %, |u|/|v| {:.2} | all: EPE median {:.2} p90 {:.2} px | abstain {} | {:.2} ns/px",
            med(&mut self.cos, 0.5),
            pos7,
            med(&mut self.ratio, 0.5),
            med(&mut self.epe, 0.5),
            med(&mut self.epe, 0.9),
            self.abstain,
            self.ns as f64 / self.px.max(1) as f64
        )
    }
}

/// Affine moment-form LK over a box: φ = [G_x, x·G_x, y·G_x, G_y, x·G_y, y·G_y] with (x, y)
/// relative to the box centre, old sampled at (x − sx, y − sy). Folds: A = Σφφᵀ (21 unique),
/// b = Σφ·It (6), Stt, n. All i64 (|φ| ≤ 510·2^9, φφ ≤ 2^36, n ≤ 2^20 → ≤ 2^56).
struct AffFolds {
    a: [[i64; 6]; 6],
    b: [i64; 6],
    stt: i64,
    n: i64,
    cx: i64,
    cy: i64,
}

fn folds_aff(old: &[u8], new: &[u8], w: usize, h: usize, r: Rect, shift: (i64, i64)) -> AffFolds {
    let (w_, h_) = (w as i64, h as i64);
    let (cx, cy) = ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2);
    let mut f = AffFolds { a: [[0; 6]; 6], b: [0; 6], stt: 0, n: 0, cx, cy };
    for y in r.y0 + 1..r.y1 {
        for x in r.x0 + 1..r.x1 {
            let (ox, oy) = (x - shift.0, y - shift.1);
            if ox < 1 || oy < 1 || ox + 1 >= w_ || oy + 1 >= h_ {
                continue;
            }
            let at = |xx: i64, yy: i64| i64::from(old[(yy * w_ + xx) as usize]);
            let gx = at(ox + 1, oy) - at(ox - 1, oy);
            let gy = at(ox, oy + 1) - at(ox, oy - 1);
            let it = i64::from(new[(y * w_ + x) as usize]) - at(ox, oy);
            let (dx, dy) = (x - cx, y - cy);
            let phi = [gx, dx * gx, dy * gx, gy, dx * gy, dy * gy];
            for i in 0..6 {
                for j in i..6 {
                    f.a[i][j] += phi[i] * phi[j];
                }
                f.b[i] += phi[i] * it;
            }
            f.stt += it * it;
            f.n += 1;
        }
    }
    for i in 0..6 {
        for j in 0..i {
            f.a[i][j] = f.a[j][i];
        }
    }
    f
}

/// Exact determinant (Bareiss, fraction-free) of a square BigInt matrix.
fn bareiss(mut m: Vec<Vec<num_bigint::BigInt>>) -> num_bigint::BigInt {
    use num_traits::{One, Zero};
    let n = m.len();
    let mut sign = 1i32;
    let mut prev = num_bigint::BigInt::one();
    for k in 0..n - 1 {
        if m[k][k].is_zero() {
            match (k + 1..n).find(|&i| !m[i][k].is_zero()) {
                Some(i) => {
                    m.swap(k, i);
                    sign = -sign;
                }
                None => return num_bigint::BigInt::zero(),
            }
        }
        for i in k + 1..n {
            for j in k + 1..n {
                m[i][j] = (&m[i][j] * &m[k][k] - &m[i][k] * &m[k][j]) / &prev;
            }
        }
        prev = m[k][k].clone();
    }
    let d = m[n - 1][n - 1].clone();
    if sign < 0 { -d } else { d }
}

/// Exact affine solve: p = −2·adj(A)·b / det (G = 2·derivative), and E_res·det = Stt·det − bᵀadj(A)b,
/// with adj(A)·b by Cramer (column i of A replaced by b). Refuses det ≤ 0. Returns p as f64 (report
/// and landmark application only) and E_res/n.
fn solve_aff(f: &AffFolds) -> Option<([f64; 6], f64)> {
    use num_bigint::BigInt;
    use num_traits::{Signed, ToPrimitive, Zero};
    let a: Vec<Vec<BigInt>> = f.a.iter().map(|r| r.iter().map(|&v| BigInt::from(v)).collect()).collect();
    let det = bareiss(a.clone());
    if det.is_zero() || det.is_negative() {
        return None;
    }
    let mut q = Vec::with_capacity(6);
    for i in 0..6 {
        let mut m = a.clone();
        for (r, row) in m.iter_mut().enumerate() {
            row[i] = BigInt::from(f.b[r]);
        }
        q.push(bareiss(m));
    }
    let quad: BigInt = q.iter().zip(f.b.iter()).map(|(qi, &bi)| qi * BigInt::from(bi)).sum();
    let eres_num = BigInt::from(f.stt) * &det - quad;
    let ratio = |num: &BigInt| {
        // num/det as f64 without overflow: scale both by the same power of two.
        let shift = det.bits().saturating_sub(60);
        let (nn, dd) = (num >> shift, &det >> shift);
        nn.to_f64().unwrap() / dd.to_f64().unwrap()
    };
    let mut p = [0.0; 6];
    for i in 0..6 {
        p[i] = -2.0 * ratio(&q[i]);
    }
    Some((p, ratio(&eres_num) / f.n as f64))
}

/// Translation pass (LK6, integer shift) then the affine fold on the shifted pair.
/// Returns (shift, affine params, centre, affine E_res/n, translation E_res/n).
fn motion_aff(
    reff: &[u8],
    cur: &[u8],
    w: usize,
    h: usize,
    r: Rect,
) -> Option<((i64, i64), [f64; 6], (i64, i64), f64, f64)> {
    let f0 = folds_fast(reff, cur, w, r);
    let s0 = solve(&f0).ok()?;
    let u0 = as_f(&s0);
    let sh = (u0.0.round() as i64, u0.1.round() as i64);
    let f1 = folds(reff, cur, w, h, r, sh, true);
    let s1 = solve(&f1).ok()?;
    let et = s1.eres_num as f64 / s1.den as f64 / f1.n as f64;
    let fa = folds_aff(reff, cur, w, h, r, sh);
    match solve_aff(&fa) {
        Some((p, ea)) => Some((sh, p, (fa.cx, fa.cy), ea, et)),
        None => {
            // Fail closed to translation: affine part zero, translation from LK6.
            let u1 = as_f(&s1);
            Some((sh, [u1.0, 0.0, 0.0, u1.1, 0.0, 0.0], (fa.cx, fa.cy), et, et))
        }
    }
}

/// Hybrid gate (refresh R or cons-floor fire) with affine MC; regions = both eyes, mouth, and the
/// whole-face box (for landmarks outside the three regions). Gate source: translation E_res ("t")
/// or affine E_res ("a"). Scored like `gate`.
fn gate_affine(frames: &[Vec<u8>], w: usize, h: usize, lm: &[f32], mp: &[f32], ndm: &[u8], events: &[(usize, usize)], refresh: usize) {
    use ndarray::hpc::rolling_floor::{RollingFloor, SigmaLevel};
    const C: u32 = 1 << 30;
    let n = frames.len();
    let lmf = |v: &[f32], f: usize| v[f * 956..(f + 1) * 956].to_vec();
    let all: Vec<usize> = (0..478).collect();
    // Non-expressive supports for the pose fit (MediaPipe mesh indices: nose bridge/dorsum,
    // forehead midline, left and right upper cheek).
    const NOSE: [usize; 6] = [6, 168, 197, 195, 5, 4];
    const FORE: [usize; 6] = [10, 151, 9, 108, 337, 8];
    const LCHEEK: [usize; 5] = [50, 101, 118, 117, 123];
    const RCHEEK: [usize; 5] = [280, 330, 347, 346, 352];
    let sets: [&[usize]; 8] = [&LEFT_EYE, &RIGHT_EYE, &MOUTH, &all, &NOSE, &FORE, &LCHEEK, &RCHEEK];
    let blink = |v: &[u8], f: usize| v[f * 52 + 9].max(v[f * 52 + 10]) >= 128;
    println!("  affine MC, cons floor, refresh {refresh}, regions eyes+mouth(+face box for the rest)");
    let (mut aff_ns, mut aff_px) = (0u128, 0u64);
    for (src_kind, k) in [(0u8, 4u8), (0, 10), (0, 16), (1, 4), (1, 10), (1, 16)] {
        let mut floors: Vec<RollingFloor> = (0..3).map(|_| RollingFloor::from_params(C, 1)).collect();
        let mut reff = 0usize;
        let mut src = vec![0usize; n];
        type D = ((i64, i64), [f64; 6], (i64, i64));
        let zero: D = ((0, 0), [0.0; 6], (0, 0));
        let mut disp: Vec<[D; 8]> = vec![[zero; 8]; n];
        let mut wres: Vec<[f64; 8]> = vec![[0.0; 8]; n];
        let mut refused = [0usize; 8];
        let mut sfloors: Vec<RollingFloor> = (0..8).map(|_| RollingFloor::from_params(C, 1)).collect();
        let mut admit: Vec<[bool; 8]> = vec![[false; 8]; n];
        let mut tried = [0usize; 8];
        let mut inferred = 0;
        for f in 0..n {
            let mut fire = f == 0 || f - reff >= refresh;
            let mut ds = [zero; 8];
            let mut es = [0.0f64; 8];
            let mut ad = [false; 8];
            if !fire {
                for (ri, idx) in sets.iter().enumerate() {
                    let r = region(&lmf(lm, reff), idx, w, h);
                    let t0 = Instant::now();
                    let m = motion_aff(&frames[reff], &frames[f], w, h, r);
                    if ri < 3 {
                        aff_ns += t0.elapsed().as_nanos();
                        aff_px += ((r.x1 - r.x0 - 1) * (r.y1 - r.y0 - 1)) as u64;
                    }
                    tried[ri] += 1;
                    if m.is_none() {
                        refused[ri] += 1;
                    }
                    match m {
                        Some((sh, p, c, ea, et)) => {
                            ds[ri] = (sh, p, c);
                            es[ri] = ea;
                            // Support reliability gate: admitted when its affine E_res/n is not above
                            // its own running floor at 1σ (SigmaLevel(4)); needs 2 observations first.
                            let xs = C - ((ea * 16.0) as u32).min(C / 2);
                            ad[ri] = sfloors[ri].observations() >= 2 && sfloors[ri].shade(xs, &[SigmaLevel(4)]) == 0;
                            if let Some(s) = sfloors[ri].observe(xs) {
                                sfloors[ri].recalibrate(&s);
                            }
                            if ri >= 3 {
                                continue;
                            }
                            let e = if src_kind == 0 { et } else { ea };
                            let x = C - ((e * 16.0) as u32).min(C / 2);
                            let obs = match motion_aff(&frames[f - 1], &frames[f], w, h, r) {
                                Some((_, _, _, ea1, et1)) => {
                                    C - (((if src_kind == 0 { et1 } else { ea1 }) * 16.0) as u32).min(C / 2)
                                }
                                None => {
                                    fire = true;
                                    x
                                }
                            };
                            if floors[ri].observations() < 2 || floors[ri].shade(x, &[SigmaLevel(k)]) == 1 {
                                fire = true;
                            }
                            if let Some(s) = floors[ri].observe(obs) {
                                floors[ri].recalibrate(&s);
                            }
                        }
                        None => {
                            if ri < 3 {
                                fire = true
                            }
                        }
                    }
                }
            }
            if fire {
                inferred += 1;
                reff = f;
                ds = [zero; 8];
            }
            src[f] = reff;
            disp[f] = ds;
            wres[f] = es;
            admit[f] = ad;
        }
        let caught = events.iter().filter(|&&(a0, b0)| (a0..=b0).any(|f| blink(ndm, src[f]))).count();
        let (mut e_t, mut e_a, mut e_s, mut e_st, mut e_h, mut e_g) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut admitted = [0usize; 8];
        let (mut e_sw, mut sw_on, mut sw_eval) = (Vec::new(), 0usize, 0usize);
        let mut spread = Vec::new();
        let mut sup_err: Vec<Vec<f64>> = vec![Vec::new(); 8];
        let mut sup_spread: Vec<Vec<f64>> = vec![Vec::new(); 2];
        // Codex e89cd952: similarity (translation + rotation + uniform scale) from regional centre
        // displacements d_i = shift + affine constant term at centre c_i. Leave-one-out: a landmark
        // in region i is transported by the fit over the other regions (incl. the face box).
        let sim = |ds: &[D; 8], sup: &[usize], skip: Option<usize>, x: f64, y: f64| -> (f64, f64) {
            let pts: Vec<(f64, f64, f64, f64)> = sup
                .iter()
                .copied()
                .filter(|&j| Some(j) != skip && ds[j].2 != (0, 0))
                .map(|j| {
                    let (sh, q, c) = ds[j];
                    (c.0 as f64, c.1 as f64, sh.0 as f64 + q[0], sh.1 as f64 + q[3])
                })
                .collect();
            let m = pts.len() as f64;
            let (mx, my, mu, mv) = pts.iter().fold((0.0, 0.0, 0.0, 0.0), |a, p| {
                (a.0 + p.0 / m, a.1 + p.1 / m, a.2 + p.2 / m, a.3 + p.3 / m)
            });
            let (mut dd, mut aa, mut bb) = (0.0, 0.0, 0.0);
            for p in &pts {
                let (xx, yy, uu, vv) = (p.0 - mx, p.1 - my, p.2 - mu, p.3 - mv);
                dd += xx * xx + yy * yy;
                aa += xx * uu + yy * vv;
                bb += xx * vv - yy * uu;
            }
            if dd < 1.0 {
                return (mu, mv);
            }
            let (xx, yy) = (x - mx, y - my);
            (mu + (aa * xx - bb * yy) / dd, mv + (bb * xx + aa * yy) / dd)
        };
        for f in 0..n {
            let g = lmf(lm, src[f]);
            let p = lmf(mp, f);
            if disp[f].iter().any(|d| d.2 != (0, 0)) {
                // Per-support evidence: each support's displacement (its own affine field at the
                // support's landmark centroid) against the mean MediaPipe displacement of those landmarks.
                let p0 = lmf(mp, src[f]);
                for j in 0..8 {
                    if disp[f][j].2 == (0, 0) {
                        continue;
                    }
                    let idx = sets[j];
                    let m = idx.len() as f64;
                    let (mut gx, mut gy, mut tx, mut ty) = (0.0, 0.0, 0.0, 0.0);
                    for &i in idx {
                        gx += f64::from(g[i * 2]) / m;
                        gy += f64::from(g[i * 2 + 1]) / m;
                        tx += f64::from(p[i * 2] - p0[i * 2]) / m;
                        ty += f64::from(p[i * 2 + 1] - p0[i * 2 + 1]) / m;
                    }
                    let (sh, q, c) = disp[f][j];
                    let (dx, dy) = (gx - c.0 as f64, gy - c.1 as f64);
                    let est = (sh.0 as f64 + q[0] + q[1] * dx + q[2] * dy, sh.1 as f64 + q[3] + q[4] * dx + q[5] * dy);
                    sup_err[j].push((est.0 - tx).hypot(est.1 - ty));
                }
                for (k, sup) in [&[3usize, 4, 5, 6, 7][..], &[0, 1, 2, 3][..]].iter().enumerate() {
                    let cs: Vec<(f64, f64)> = sup
                        .iter()
                        .filter(|&&j| disp[f][j].2 != (0, 0))
                        .map(|&j| (disp[f][j].2 .0 as f64, disp[f][j].2 .1 as f64))
                        .collect();
                    let m = cs.len() as f64;
                    let (mx, my) = cs.iter().fold((0.0, 0.0), |a, c| (a.0 + c.0 / m, a.1 + c.1 / m));
                    sup_spread[k].push((cs.iter().map(|c| (c.0 - mx).powi(2) + (c.1 - my).powi(2)).sum::<f64>() / m).sqrt());
                }
            }
            for i in 0..478 {
                let ri = (0..3).find(|&ri| sets[ri].contains(&i)).unwrap_or(3);
                {
                    let (gx, gy) = (f64::from(g[i * 2]), f64::from(g[i * 2 + 1]));
                    let still = disp[f].iter().all(|d| d.2 == (0, 0));
                    let (sx, sy) = if still { (0.0, 0.0) } else { sim(&disp[f], &[0, 1, 2, 3], (ri < 3).then_some(ri), gx, gy) };
                    let (qx, qy) = if still { (0.0, 0.0) } else { sim(&disp[f], &[3, 4, 5, 6, 7], None, gx, gy) };
                    let (px, py) = (f64::from(p[i * 2]), f64::from(p[i * 2 + 1]));
                    e_s.push((gx + sx - px).hypot(gy + sy - py));
                    e_st.push((gx + qx - px).hypot(gy + qy - py));
                    // GATED: affine in-region; outside, similarity over nose + face box always, plus any
                    // other support its own RollingFloor admits this frame.
                    let (gx2, gy2) = if still {
                        (0.0, 0.0)
                    } else if ri < 3 {
                        let (sh, q, c) = disp[f][ri];
                        let (dx, dy) = (gx - c.0 as f64, gy - c.1 as f64);
                        (sh.0 as f64 + q[0] + q[1] * dx + q[2] * dy, sh.1 as f64 + q[3] + q[4] * dx + q[5] * dy)
                    } else {
                        let sup: Vec<usize> = (0..8).filter(|&j| j == 3 || j == 4 || admit[f][j]).collect();
                        if i == 10 {
                            for &j in &sup {
                                admitted[j] += 1;
                            }
                        }
                        sim(&disp[f], &sup, None, gx, gy)
                    };
                    e_g.push((gx + gx2 - px).hypot(gy + gy2 - py));
                    // Hybrid: affine inside eye/mouth regions; outside, a weighted similarity over the
                    // three regions + face box, weight 1/(1 + E_res_affine/n) (a blinking region counts less).
                    let (hx, hy) = if still {
                        (0.0, 0.0)
                    } else if ri < 3 {
                        let (sh, q, c) = disp[f][ri];
                        let (dx, dy) = (gx - c.0 as f64, gy - c.1 as f64);
                        (sh.0 as f64 + q[0] + q[1] * dx + q[2] * dy, sh.1 as f64 + q[3] + q[4] * dx + q[5] * dy)
                    } else {
                        let pts: Vec<(f64, f64, f64, f64, f64)> = [0usize, 1, 2, 3]
                            .iter()
                            .filter(|&&j| disp[f][j].2 != (0, 0))
                            .map(|&j| {
                                let (sh, q, c) = disp[f][j];
                                (c.0 as f64, c.1 as f64, sh.0 as f64 + q[0], sh.1 as f64 + q[3], 1.0 / (1.0 + wres[f][j].max(0.0)))
                            })
                            .collect();
                        let wsum: f64 = pts.iter().map(|p| p.4).sum();
                        let (mx, my, mu, mv) = pts.iter().fold((0.0, 0.0, 0.0, 0.0), |a, p| {
                            (a.0 + p.4 * p.0 / wsum, a.1 + p.4 * p.1 / wsum, a.2 + p.4 * p.2 / wsum, a.3 + p.4 * p.3 / wsum)
                        });
                        let (mut dd, mut aa, mut bb) = (0.0, 0.0, 0.0);
                        for p in &pts {
                            let (xx, yy, uu, vv) = (p.0 - mx, p.1 - my, p.2 - mu, p.3 - mv);
                            dd += p.4 * (xx * xx + yy * yy);
                            aa += p.4 * (xx * uu + yy * vv);
                            bb += p.4 * (xx * vv - yy * uu);
                        }
                        if i == 0 {
                            spread.push(dd / wsum);
                        }
                        if dd < 1.0 {
                            (mu, mv)
                        } else {
                            let (xx, yy) = (gx - mx, gy - my);
                            (mu + (aa * xx - bb * yy) / dd, mv + (bb * xx + aa * yy) / dd)
                        }
                    };
                    e_h.push((gx + hx - px).hypot(gy + hy - py));
                    // SWITCH: plain affine (face box outside the regions) unless all three regions'
                    // rotation terms (q4 - q2)/2 agree in sign; then HYBRID's similarity outside.
                    let rot_agree = {
                        let r: Vec<f64> = (0..3).map(|j| (disp[f][j].1[4] - disp[f][j].1[2]) / 2.0).collect();
                        !still && (r.iter().all(|&v| v > 0.0) || r.iter().all(|&v| v < 0.0))
                    };
                    if i == 10 && !still {
                        sw_eval += 1;
                        if rot_agree {
                            sw_on += 1;
                        }
                    }
                    let (wx, wy) = if still {
                        (0.0, 0.0)
                    } else if ri < 3 || !rot_agree {
                        let (sh, q, c) = disp[f][ri];
                        let (dx, dy) = (gx - c.0 as f64, gy - c.1 as f64);
                        (sh.0 as f64 + q[0] + q[1] * dx + q[2] * dy, sh.1 as f64 + q[3] + q[4] * dx + q[5] * dy)
                    } else {
                        (hx, hy)
                    };
                    e_sw.push((gx + wx - px).hypot(gy + wy - py));
                }
                let (sh, q, c) = disp[f][ri];
                let (gx, gy) = (f64::from(g[i * 2]), f64::from(g[i * 2 + 1]));
                let (dx, dy) = (gx - c.0 as f64, gy - c.1 as f64);
                // translation-only MC: shift + affine constant term; affine MC: full field.
                let tx = (gx + sh.0 as f64 + q[0], gy + sh.1 as f64 + q[3]);
                let ax = (
                    gx + sh.0 as f64 + q[0] + q[1] * dx + q[2] * dy,
                    gy + sh.1 as f64 + q[3] + q[4] * dx + q[5] * dy,
                );
                let (px, py) = (f64::from(p[i * 2]), f64::from(p[i * 2 + 1]));
                e_t.push((tx.0 - px).hypot(tx.1 - py));
                e_a.push((ax.0 - px).hypot(ax.1 - py));
            }
        }
        e_t.sort_by(f64::total_cmp);
        e_a.sort_by(f64::total_cmp);
        e_s.sort_by(f64::total_cmp);
        e_st.sort_by(f64::total_cmp);
        e_h.sort_by(f64::total_cmp);
        e_g.sort_by(f64::total_cmp);
        e_sw.sort_by(f64::total_cmp);
        println!(
            "      SWITCH (affine; similarity outside only when all 3 regions' rotation terms agree in sign) {:6.3} / {:6.2} px | switched on {sw_on}/{sw_eval} non-inferred frames",
            e_sw[(e_sw.len() - 1) * 95 / 100],
            e_sw[e_sw.len() - 1]
        );
        println!(
            "      GATED (affine in-region; similarity outside over nose+face + floor-admitted supports) {:6.3} / {:6.2} px | admitted frames [LE RE M face nose fore lcheek rcheek] {:?}",
            e_g[(e_g.len() - 1) * 95 / 100],
            e_g[e_g.len() - 1],
            admitted
        );
        spread.sort_by(f64::total_cmp);
        let med = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
        };
        let p90 = |v: &Vec<f64>| v.get(v.len() * 9 / 10).copied().unwrap_or(f64::NAN);
        let mut line = String::from("      support displacement error vs MediaPipe, median/p90 px:");
        for (j, name) in ["LE", "RE", "M", "face", "nose", "fore", "lcheek", "rcheek"].iter().enumerate() {
            let m = med(&mut sup_err[j]);
            line += &format!(" {name} {m:.2}/{:.2}", p90(&sup_err[j]));
        }
        let (s_st, s_loo) = (med(&mut sup_spread[0]), med(&mut sup_spread[1]));
        println!("{line} | centre spread (rms) STABLE {s_st:.1} px, eyes+mouth+face {s_loo:.1} px");
        let q95 = |v: &[f64]| v[(v.len() - 1) * 95 / 100];
        println!(
            "      similarity-LOO MC {:6.3} / {:6.2} px | similarity-STABLE (nose, forehead, cheeks, face) {:6.3} / {:6.2} px",
            q95(&e_s),
            e_s[e_s.len() - 1],
            q95(&e_st),
            e_st[e_st.len() - 1]
        );
        println!(
            "      HYBRID (affine in-region, E_res-weighted similarity outside) {:6.3} / {:6.2} px | refused/tried per support [LE RE M face nose fore lcheek rcheek] {:?} / {:?} | weighted spread sqrt(D/W) median {:.1} px",
            q95(&e_h),
            e_h[e_h.len() - 1],
            refused,
            tried,
            spread.get(spread.len() / 2).copied().unwrap_or(0.0).sqrt()
        );
        println!(
            "  gate {} k={k:2} | {inferred:3}/{n} {:3.0}% | {caught}/{} | translation MC {:6.3} / {:6.2} px | affine MC {:6.3} / {:6.2} px",
            if src_kind == 0 { "E_res(t)" } else { "E_res(a)" },
            inferred as f64 / n as f64 * 100.0,
            events.len(),
            q95(&e_t),
            e_t[e_t.len() - 1],
            q95(&e_a),
            e_a[e_a.len() - 1]
        );
    }
    println!(
        "  motion_aff (LK6 + shifted LK6 + affine fold + BigInt solve, scalar) {:.2} ns/px over eye/mouth regions",
        aff_ns as f64 / aff_px.max(1) as f64
    );
}

/// LK6 + IT1 against a reference frame: (u, E_res/n) or None if refused.
fn motion(reff: &[u8], cur: &[u8], w: usize, h: usize, r: Rect) -> Option<((f64, f64), f64)> {
    let f0 = folds_fast(reff, cur, w, r);
    let s0 = solve(&f0).ok()?;
    let u0 = as_f(&s0);
    let sh = (u0.0.round() as i64, u0.1.round() as i64);
    let f1 = folds(reff, cur, w, h, r, sh, true);
    let s1 = solve(&f1).ok()?;
    let u1 = as_f(&s1);
    Some(((sh.0 as f64 + u1.0, sh.1 as f64 + u1.1), s1.eres_num as f64 / s1.den as f64 / f1.n as f64))
}

/// E_res-driven gate (Jan's sixth statistic) with optional motion-compensated reuse (Kimi arm D).
/// Reference = last inferred frame. Infer when any region's E_res/n vs the reference exceeds tau,
/// when a region is refused, or after a 24-frame refresh. Skipped frames reuse the reference
/// frame's Myth output; variant MC shifts each region's landmarks by that region's u (other
/// landmarks by the mean u). Scored against MediaPipe's landmarks and blink needles.
fn gate(frames: &[Vec<u8>], w: usize, h: usize, lm: &[f32], lm_mp: &str, nd_my: &str, nd_mp: &str) {
    let f32s = |p: &str| -> Vec<f32> {
        std::fs::read(p).unwrap().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
    };
    let (mut mp, ndm, ndp) = (f32s(lm_mp), std::fs::read(nd_my).unwrap(), std::fs::read(nd_mp).unwrap());
    let n = frames.len();
    // HEADMOVE: synthetic rigid head motion with a known trajectory, applied to the frames (edge
    // replicate) and to both landmark sets, so the reference stays exact up to MediaPipe's floor.
    let (moved_frames, moved_lm);
    let (rot_frames, rot_lm);
    let (frames, lm): (&[Vec<u8>], &[f32]) = if let Ok(a) = std::env::var("HEADROT") {
        // Sub-pixel translation + in-plane rotation about the face centre, bilinear resampling.
        // Inverse map per output pixel; landmarks get the forward map. Angles in degrees.
        let deg: f64 = a.parse().unwrap_or(6.0);
        let (cx, cy) = (640.0, 352.0);
        let traj = |f: usize| {
            let t = f as f64;
            (
                7.3 * (std::f64::consts::TAU * t / 48.0).sin(),
                3.7 * (std::f64::consts::TAU * t / 70.0).sin(),
                deg.to_radians() * (std::f64::consts::TAU * t / 60.0).sin(),
            )
        };
        rot_frames = frames
            .iter()
            .enumerate()
            .map(|(f, fr)| {
                let (dx, dy, th) = traj(f);
                let (s, c) = th.sin_cos();
                let mut o = vec![0u8; w * h];
                for y in 0..h {
                    for x in 0..w {
                        // inverse: p_src = R^-1 (p - c - d) + c
                        let (px, py) = (x as f64 - cx - dx, y as f64 - cy - dy);
                        let sx = (c * px + s * py + cx).clamp(0.0, (w - 2) as f64);
                        let sy = (-s * px + c * py + cy).clamp(0.0, (h - 2) as f64);
                        let (x0, y0) = (sx as usize, sy as usize);
                        let (fx, fy) = (sx - x0 as f64, sy - y0 as f64);
                        let g = |xx: usize, yy: usize| f64::from(fr[yy * w + xx]);
                        let v = g(x0, y0) * (1.0 - fx) * (1.0 - fy)
                            + g(x0 + 1, y0) * fx * (1.0 - fy)
                            + g(x0, y0 + 1) * (1.0 - fx) * fy
                            + g(x0 + 1, y0 + 1) * fx * fy;
                        o[y * w + x] = v.round() as u8;
                    }
                }
                o
            })
            .collect::<Vec<_>>();
        let mv = |v: &mut Vec<f32>| {
            for f in 0..n {
                let (dx, dy, th) = traj(f);
                let (s, c) = th.sin_cos();
                for i in 0..478 {
                    let (px, py) = (f64::from(v[f * 956 + i * 2]) - cx, f64::from(v[f * 956 + i * 2 + 1]) - cy);
                    v[f * 956 + i * 2] = (c * px - s * py + cx + dx) as f32;
                    v[f * 956 + i * 2 + 1] = (s * px + c * py + cy + dy) as f32;
                }
            }
        };
        let mut l = lm.to_vec();
        mv(&mut l);
        mv(&mut mp);
        rot_lm = l;
        println!("== HEADROT ±{deg}° (period 60) + sub-pixel translation 7.3 / 3.7 px, bilinear");
        (&rot_frames, &rot_lm)
    } else if let Ok(a) = std::env::var("HEADMOVE") {
        let amp: f64 = a.parse().unwrap_or(10.0);
        let traj = |f: usize| {
            let t = f as f64;
            (
                (amp * (std::f64::consts::TAU * t / 48.0).sin()).round() as i64,
                (amp * 0.5 * (std::f64::consts::TAU * t / 70.0).sin()).round() as i64,
            )
        };
        moved_frames = frames
            .iter()
            .enumerate()
            .map(|(f, fr)| {
                let (dx, dy) = traj(f);
                let mut o = vec![0u8; w * h];
                for y in 0..h {
                    let sy = (y as i64 - dy).clamp(0, h as i64 - 1) as usize;
                    for x in 0..w {
                        let sx = (x as i64 - dx).clamp(0, w as i64 - 1) as usize;
                        o[y * w + x] = fr[sy * w + sx];
                    }
                }
                o
            })
            .collect::<Vec<_>>();
        let mv = |v: &mut Vec<f32>| {
            for f in 0..n {
                let (dx, dy) = traj(f);
                for i in 0..478 {
                    v[f * 956 + i * 2] += dx as f32;
                    v[f * 956 + i * 2 + 1] += dy as f32;
                }
            }
        };
        let mut l = lm.to_vec();
        mv(&mut l);
        mv(&mut mp);
        moved_lm = l;
        println!("== HEADMOVE amplitude {amp} px (x period 48 frames, y half amplitude period 70)");
        (&moved_frames, &moved_lm)
    } else {
        (frames, lm)
    };
    let lmf = |v: &[f32], f: usize| v[f * 956..(f + 1) * 956].to_vec();
    let sets: [&[usize]; 3] = [&LEFT_EYE, &RIGHT_EYE, &MOUTH];
    let blink = |v: &[u8], f: usize| v[f * 52 + 9].max(v[f * 52 + 10]) >= 128;
    // MediaPipe blink events (runs of blink frames).
    let mut events = Vec::new();
    let mut s = None;
    for f in 0..n {
        match (blink(&ndp, f), s) {
            (true, None) => s = Some(f),
            (false, Some(a0)) => {
                events.push((a0, f - 1));
                s = None;
            }
            _ => {}
        }
    }
    if let Some(a0) = s {
        events.push((a0, n - 1));
    }
    if std::env::var_os("AFFINE").is_some() {
        let refresh: usize = std::env::var("REFRESH").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
        gate_affine(frames, w, h, lm, &mp, &ndm, &events, refresh);
        return;
    }
    // Calibrate tau from E_res/n between consecutive frames (max over regions).
    let mut cal = Vec::new();
    for f in 1..n {
        let mut m: f64 = 0.0;
        for idx in sets {
            let r = region(&lmf(lm, f - 1), idx, w, h);
            if let Some((_, e)) = motion(&frames[f - 1], &frames[f], w, h, r) {
                m = m.max(e);
            }
        }
        cal.push(m);
    }
    cal.sort_by(f64::total_cmp);
    println!(
        "== E_res gate: {} MediaPipe blink events; consecutive-frame max-region E_res/n quantiles p50 {:.2} p80 {:.2} p95 {:.2}",
        events.len(),
        cal[cal.len() / 2],
        cal[cal.len() * 8 / 10],
        cal[cal.len() * 95 / 100]
    );
    println!("  tau      | inferred      | blinks | reuse lm vs MP p95 / max | motion-compensated reuse p95 / max | gate ns/frame");
    for q in [0.5, 0.7, 0.8, 0.9, 0.95, 0.99] {
        let tau = cal[((cal.len() - 1) as f64 * q) as usize];
        let mut reff = 0usize;
        let mut src = vec![0usize; n];
        let mut shift = vec![[(0.0f64, 0.0f64); 3]; n];
        let mut inferred = 0;
        let mut ns = 0u128;
        for f in 0..n {
            let mut fire = f == 0 || f - reff >= 24;
            let mut us = [(0.0, 0.0); 3];
            if !fire {
                let t0 = Instant::now();
                for (ri, idx) in sets.iter().enumerate() {
                    let r = region(&lmf(lm, reff), idx, w, h);
                    match motion(&frames[reff], &frames[f], w, h, r) {
                        Some((u, e)) if e <= tau => us[ri] = u,
                        _ => fire = true,
                    }
                }
                ns += t0.elapsed().as_nanos();
            }
            if fire {
                inferred += 1;
                reff = f;
                us = [(0.0, 0.0); 3];
            }
            src[f] = reff;
            shift[f] = us;
        }
        let caught = events.iter().filter(|&&(a0, b0)| (a0..=b0).any(|f| blink(&ndm, src[f]))).count();
        let (mut e_plain, mut e_mc) = (Vec::new(), Vec::new());
        for f in 0..n {
            let g = lmf(lm, src[f]);
            let p = lmf(&mp, f);
            let mean_u = shift[f].iter().fold((0.0, 0.0), |a1, u| (a1.0 + u.0 / 3.0, a1.1 + u.1 / 3.0));
            for i in 0..478 {
                let mut su = mean_u;
                for (ri, idx) in sets.iter().enumerate() {
                    if idx.contains(&i) {
                        su = shift[f][ri];
                    }
                }
                let (gx, gy) = (f64::from(g[i * 2]), f64::from(g[i * 2 + 1]));
                let (px, py) = (f64::from(p[i * 2]), f64::from(p[i * 2 + 1]));
                e_plain.push((gx - px).hypot(gy - py));
                e_mc.push((gx + su.0 - px).hypot(gy + su.1 - py));
            }
        }
        let pq = |v: &mut Vec<f64>, q: f64| {
            v.sort_by(f64::total_cmp);
            v[((v.len() - 1) as f64 * q) as usize]
        };
        println!(
            "  p{:<3} {tau:6.2} | {inferred:3}/{n} {:3.0}% | {caught}/{} | {:6.3} / {:6.2} px          | {:6.3} / {:6.2} px                    | {}",
            (q * 100.0) as u32,
            inferred as f64 / n as f64 * 100.0,
            events.len(),
            pq(&mut e_plain, 0.95),
            pq(&mut e_plain, 1.0),
            pq(&mut e_mc, 0.95),
            pq(&mut e_mc, 1.0),
            ns / (n - inferred).max(1) as u128
        );
    }
    // Per-region RollingFloor (ndarray, lower-is-stronger): observe C − 16·E_res/n of the
    // reference-relative pair every frame; fire when the observation survives SigmaLevel(k),
    // i.e. E_res exceeds the region's running μ + k·σ/4. Causal, no clip-wide quantile.
    use ndarray::hpc::rolling_floor::{RollingFloor, SigmaLevel};
    const C: u32 = 1 << 30;
    let refresh: usize = std::env::var("REFRESH").ok().and_then(|s| s.parse().ok()).unwrap_or(24);
    println!("  per-region RollingFloor (k quarter-sigma, warm-up = first 2 observations always fire, refresh {refresh})");
    // mode 2/3: cons, plus a blink trigger: each eye region keeps a second floor on its own
    // consecutive-pair E_res and fires when the current step survives SigmaLevel(8) (mode 2) or
    // SigmaLevel(12) (mode 3) of that history (a sudden eye-only change, independent of the reference).
    let modes: Vec<(u8, u8)> = [4u8, 6, 8, 10, 12, 16]
        .iter()
        .flat_map(|&k| [(0u8, k), (1u8, k)])
        .chain([4u8, 10, 16].iter().flat_map(|&k| [(2u8, k), (3u8, k), (4u8, k), (5u8, k)]))
        .collect();
    for (mode, k) in modes {
        let mut floors: Vec<RollingFloor> = (0..3).map(|_| RollingFloor::from_params(C, 1)).collect();
        let mut eyefl: Vec<RollingFloor> = (0..2).map(|_| RollingFloor::from_params(C, 1)).collect();
        let eye_k = if mode == 3 { 12u8 } else { 8 };
        let mut reff = 0usize;
        let mut src = vec![0usize; n];
        let mut shift = vec![[(0.0f64, 0.0f64); 3]; n];
        let mut inferred = 0;
        let mut ndfl = RollingFloor::from_params(C, 1);
        let mut short = false;
        for f in 0..n {
            let r_eff = if short { (refresh / 2).max(1) } else { refresh };
            let mut fire = f == 0 || f - reff >= r_eff;
            let mut us = [(0.0, 0.0); 3];
            if !fire {
                for (ri, idx) in sets.iter().enumerate() {
                    let r = region(&lmf(lm, reff), idx, w, h);
                    match motion(&frames[reff], &frames[f], w, h, r) {
                        Some((u, e)) => {
                            let x = C - ((e * 16.0) as u32).min(C / 2);
                            // mode 0: floor learns the reference-relative E_res itself.
                            // mode 1: floor learns the consecutive-pair E_res (noise of one
                            // frame step); the reference-relative E_res is judged against it.
                            let obs = if mode == 0 {
                                x
                            } else {
                                match motion(&frames[f - 1], &frames[f], w, h, r) {
                                    Some((_, ec)) => C - ((ec * 16.0) as u32).min(C / 2),
                                    None => {
                                        fire = true;
                                        x
                                    }
                                }
                            };
                            let warm = floors[ri].observations() < 2;
                            if warm || floors[ri].shade(x, &[SigmaLevel(k)]) == 1 {
                                fire = true;
                            }
                            if mode >= 2 && ri < 2 {
                                // mode 4 (lid8): the eye floor watches the eyelid-aperture proxy of the
                                // consecutive pair instead of its E_res.
                                let eo = if mode >= 4 {
                                    C - ((vmoment(&frames[f - 1], &frames[f], w, r) * 16.0) as u32).min(C / 2)
                                } else {
                                    obs
                                };
                                if eyefl[ri].observations() >= 8 && eyefl[ri].shade(eo, &[SigmaLevel(eye_k)]) == 1 {
                                    fire = true;
                                }
                                if let Some(s) = eyefl[ri].observe(eo) {
                                    eyefl[ri].recalibrate(&s);
                                }
                            }
                            if let Some(s) = floors[ri].observe(obs) {
                                floors[ri].recalibrate(&s);
                            }
                            us[ri] = u;
                        }
                        None => fire = true,
                    }
                }
            }
            if fire {
                inferred += 1;
                // mode 5 (ndl8): Myth's own eyeBlink needles (9, 10) at this inference against the
                // previous inference; a change past 2σ of their own floor halves the refresh until an
                // inference shows no such change. Uses only the model's output already computed.
                if mode == 5 {
                    let nv = |g: usize, i: usize| i64::from(ndm[g * 52 + i]);
                    let d = (nv(f, 9) - nv(reff, 9)).abs().max((nv(f, 10) - nv(reff, 10)).abs()) as u32;
                    let xd = C - d.min(C / 32) * 16;
                    short = ndfl.observations() >= 4 && ndfl.shade(xd, &[SigmaLevel(8)]) == 1;
                    if let Some(s) = ndfl.observe(xd) {
                        ndfl.recalibrate(&s);
                    }
                }
                reff = f;
                us = [(0.0, 0.0); 3];
            }
            src[f] = reff;
            shift[f] = us;
        }
        let caught = events.iter().filter(|&&(a0, b0)| (a0..=b0).any(|f| blink(&ndm, src[f]))).count();
        let (mut e_plain, mut e_mc) = (Vec::new(), Vec::new());
        for f in 0..n {
            let g = lmf(lm, src[f]);
            let p = lmf(&mp, f);
            let mean_u = shift[f].iter().fold((0.0, 0.0), |a1, u| (a1.0 + u.0 / 3.0, a1.1 + u.1 / 3.0));
            for i in 0..478 {
                let mut su = mean_u;
                for (ri, idx) in sets.iter().enumerate() {
                    if idx.contains(&i) {
                        su = shift[f][ri];
                    }
                }
                let (gx, gy) = (f64::from(g[i * 2]), f64::from(g[i * 2 + 1]));
                let (px, py) = (f64::from(p[i * 2]), f64::from(p[i * 2 + 1]));
                e_plain.push((gx - px).hypot(gy - py));
                e_mc.push((gx + su.0 - px).hypot(gy + su.1 - py));
            }
        }
        e_plain.sort_by(f64::total_cmp);
        e_mc.sort_by(f64::total_cmp);
        let q95 = |v: &[f64]| v[(v.len() - 1) * 95 / 100];
        println!(
            "  {} k={k:2} | {inferred:3}/{n} {:3.0}% | {caught}/{} | {:6.3} / {:6.2} px | MC {:6.3} / {:6.2} px",
            ["ref ", "cons", "eye8", "ey12", "lid8", "ndl8"][mode as usize],
            inferred as f64 / n as f64 * 100.0,
            events.len(),
            q95(&e_plain),
            e_plain[e_plain.len() - 1],
            q95(&e_mc),
            e_mc[e_mc.len() - 1]
        );
    }
    println!("  baseline: fixed stride, no gate (same scoring)");
    for k in [2usize, 3, 5, 8, 16] {
        let src: Vec<usize> = (0..n).map(|f| f / k * k).collect();
        let inferred = (0..n).filter(|&f| src[f] == f).count();
        let caught = events.iter().filter(|&&(a0, b0)| (a0..=b0).any(|f| blink(&ndm, src[f]))).count();
        let mut e = Vec::new();
        for f in 0..n {
            let (g, p) = (lmf(lm, src[f]), lmf(&mp, f));
            for i in 0..478 {
                e.push((f64::from(g[i * 2]) - f64::from(p[i * 2])).hypot(f64::from(g[i * 2 + 1]) - f64::from(p[i * 2 + 1])));
            }
        }
        e.sort_by(f64::total_cmp);
        println!(
            "  stride {k:2} | {inferred:3}/{n} {:3.0}% | {caught}/{} | {:6.3} / {:6.2} px",
            inferred as f64 / n as f64 * 100.0,
            events.len(),
            e[(e.len() - 1) * 95 / 100],
            e[e.len() - 1]
        );
    }
}

/// Kimi W2 (`3e6adb1c`) ask (1): Kimi's region-grid composition (10 × 6 cells over the frame, six
/// folds, fail-closed adjugate LK, single pass, plus E_res/E_t) against MediaPipe landmark motion
/// per cell. Streaming: frames are decoded one at a time into a 2-slot ring buffer (luma only), so
/// peak memory is two frames (~1.8 MB) regardless of clip length. Truth for a cell: mean
/// displacement of the MediaPipe landmarks lying in the cell at frame f−1 (≥ 3 landmarks).
/// Aggregates only.
fn grid_vs_landmarks(files: &[PathBuf], w: usize, h: usize, mp_path: &str) {
    let mp: Vec<f32> = std::fs::read(mp_path)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let (cols, rows) = (10usize, 6usize);
    let (cw, ch) = (w / cols, h / rows);
    // Frame source: PPM files, or (GRID_RAW) a raw 8-bit gray stream on stdin, e.g.
    // `ffmpeg -i clip.mp4 -f rawvideo -pix_fmt gray -`, so no frame is ever written to disk.
    let raw = std::env::var_os("GRID_RAW").is_some();
    let n_frames = if raw { mp.len() / 956 } else { files.len() };
    let mut stdin = std::io::stdin().lock();
    let mut next = |i: usize| -> Vec<u8> {
        if raw {
            let mut b = vec![0u8; w * h];
            std::io::Read::read_exact(&mut stdin, &mut b).expect("short raw stream");
            b
        } else {
            luma(&read_ppm(&files[i]).2)
        }
    };
    let mut ring: [Vec<u8>; 2] = [next(0), Vec::new()];
    let (mut n_truth, mut refused) = (0usize, 0usize);
    let (mut cosv, mut epe, mut ratio) = (Vec::new(), Vec::new(), Vec::new());
    let (mut sx, mut sy) = (Vec::new(), Vec::new()); // (u, v) pairs per axis for Pearson
    let (mut conf, mut conf_moving, mut moving_cells, mut moving_conf) = (0usize, 0usize, 0usize, 0usize);
    // After one integer-shift refinement (IT1): same rule, refined u and E_res/E_t.
    let (mut cos1, mut epe1, mut ratio1) = (Vec::new(), Vec::new(), Vec::new());
    let (mut conf1, mut conf1_moving, mut moving_conf1) = (0usize, 0usize, 0usize);
    // Arm C (temporal directional accumulation, K = 4): per-cell ring of single-pass u and of truth v.
    const K: usize = 4;
    let ncell = cols * rows;
    let mut uh: Vec<[Option<(f64, f64)>; K]> = vec![[None; K]; ncell];
    let mut vh: Vec<[Option<(f64, f64)>; K]> = vec![[None; K]; ncell];
    let (mut c_conf, mut c_conf_mov, mut c_mov, mut c_mov_conf) = (0usize, 0usize, 0usize, 0usize);
    let (mut c_cos, mut c_ratio, mut c_cancel, mut c_active) = (Vec::new(), Vec::new(), 0usize, 0usize);
    let (mut rev, mut rev_n) = (0usize, 0usize);
    // Arm D (curve prefetch): per-cell previous final estimate -> integer pre-shift; selective IT1.
    let mut pred: Vec<Option<(f64, f64)>> = vec![None; ncell];
    let (mut d_cos, mut d_ratio, mut d_epe) = (Vec::new(), Vec::new(), Vec::new());
    let (mut p_cos, mut p_ratio, mut p_epe) = (Vec::new(), Vec::new(), Vec::new()); // prediction alone
    let (mut d_solved, mut d_it1) = (0usize, 0usize);
    let (mut d_conf, mut d_conf_mov, mut d_mov_conf) = (0usize, 0usize, 0usize);
    let t0 = Instant::now();
    let mut px_total = 0u64;
    for f in 1..n_frames {
        let cur = f % 2;
        ring[cur] = next(f);
        let (old, new) = (&ring[1 - cur], &ring[cur]);
        let p0 = &mp[(f - 1) * 956..f * 956];
        let p1 = &mp[f * 956..(f + 1) * 956];
        for gy in 0..rows {
            for gx in 0..cols {
                let r = Rect {
                    x0: (gx * cw) as i64,
                    y0: (gy * ch) as i64,
                    x1: (((gx + 1) * cw) as i64).min(w as i64 - 2),
                    y1: (((gy + 1) * ch) as i64).min(h as i64 - 2),
                };
                let fo = folds_fast(old, new, w, r);
                px_total += fo.n as u64;
                let s = solve(&fo);
                // truth
                let (mut vx, mut vy, mut k) = (0.0f64, 0.0f64, 0usize);
                for i in 0..478 {
                    let (x, y) = (f64::from(p0[i * 2]), f64::from(p0[i * 2 + 1]));
                    if x >= r.x0 as f64 && x < (r.x0 + cw as i64) as f64 && y >= r.y0 as f64 && y < (r.y0 + ch as i64) as f64 {
                        vx += f64::from(p1[i * 2]) - x;
                        vy += f64::from(p1[i * 2 + 1]) - y;
                        k += 1;
                    }
                }
                let u = s.as_ref().ok().map(as_f);
                let er = s.as_ref().ok().map(|s| {
                    if fo.stt > 0 { s.eres_num as f64 / s.den as f64 / fo.stt as f64 } else { 0.0 }
                });
                // Kimi's confident-motion rule: er_ratio <= 0.6 and speed >= 2 px.
                let confident = matches!((u, er), (Some(u), Some(e)) if e <= 0.6 && u.0.hypot(u.1) >= 2.0);
                let cell = gy * cols + gx;
                let tv = (k >= 3).then(|| (vx / k as f64, vy / k as f64));
                // ---- arm C: push this step, evaluate the K-window when complete ----
                uh[cell].rotate_left(1);
                vh[cell].rotate_left(1);
                uh[cell][K - 1] = u;
                vh[cell][K - 1] = tv;
                if let (Some(a), Some(b)) = (uh[cell][K - 2], uh[cell][K - 1]) {
                    if a.0.hypot(a.1) >= 0.5 && b.0.hypot(b.1) >= 0.5 {
                        rev_n += 1;
                        if a.0 * b.0 + a.1 * b.1 < 0.0 {
                            rev += 1;
                        }
                    }
                }
                if uh[cell].iter().all(Option::is_some) && vh[cell].iter().all(Option::is_some) {
                    let (sx_, sy_, sabs) = uh[cell].iter().flatten().fold((0.0, 0.0, 0.0), |a, u| (a.0 + u.0, a.1 + u.1, a.2 + u.0.hypot(u.1)));
                    let (wx, wy) = vh[cell].iter().flatten().fold((0.0, 0.0), |a, v| (a.0 + v.0, a.1 + v.1));
                    let s_n = sx_.hypot(sy_);
                    let consistency = if sabs > 0.0 { s_n / sabs } else { 0.0 };
                    if sabs >= 2.0 {
                        c_active += 1;
                        if consistency < 0.3 {
                            c_cancel += 1;
                        }
                    }
                    let confc = consistency >= 0.8 && s_n >= 2.0;
                    let wn = wx.hypot(wy);
                    let mov4 = wn >= 2.0;
                    if mov4 {
                        c_mov += 1;
                        if confc {
                            c_mov_conf += 1;
                        }
                        c_cos.push(if s_n == 0.0 { 0.0 } else { (sx_ * wx + sy_ * wy) / (s_n * wn) });
                        c_ratio.push(s_n / wn);
                    }
                    if confc {
                        c_conf += 1;
                        if mov4 {
                            c_conf_mov += 1;
                        }
                    }
                }
                // ---- arm D: prefetch shift from the previous final estimate, then LK, selective IT1 ----
                let sh = pred[cell].map_or((0, 0), |p| (p.0.round() as i64, p.1.round() as i64));
                let fd = folds(old, new, w, h, r, sh, true);
                let ud = solve(&fd).ok().map(|s| {
                    let u1 = as_f(&s);
                    let e = if fd.stt > 0 { s.eres_num as f64 / s.den as f64 / fd.stt as f64 } else { 0.0 };
                    ((sh.0 as f64 + u1.0, sh.1 as f64 + u1.1), e)
                });
                let ud = ud.map(|(u0, e0)| {
                    if e0 > 0.6 {
                        d_it1 += 1;
                        let sh2 = (u0.0.round() as i64, u0.1.round() as i64);
                        let f2 = folds(old, new, w, h, r, sh2, true);
                        match solve(&f2) {
                            Ok(s2) => {
                                let u2 = as_f(&s2);
                                let e2 = if f2.stt > 0 { s2.eres_num as f64 / s2.den as f64 / f2.stt as f64 } else { 0.0 };
                                ((sh2.0 as f64 + u2.0, sh2.1 as f64 + u2.1), e2)
                            }
                            Err(_) => (u0, e0),
                        }
                    } else {
                        (u0, e0)
                    }
                });
                let prev_pred = pred[cell];
                pred[cell] = ud.map(|x| x.0);
                if ud.is_some() {
                    d_solved += 1;
                }
                if let (Some((uu, ee)), Some(v)) = (ud, tv) {
                    let vn = v.0.hypot(v.1);
                    let confd = ee <= 0.6 && uu.0.hypot(uu.1) >= 2.0;
                    if confd {
                        d_conf += 1;
                        if vn >= 1.0 {
                            d_conf_mov += 1;
                            d_mov_conf += 1;
                        }
                    }
                    d_epe.push((uu.0 - v.0).hypot(uu.1 - v.1));
                    if vn >= 1.0 {
                        let un = uu.0.hypot(uu.1);
                        d_cos.push(if un == 0.0 { 0.0 } else { (uu.0 * v.0 + uu.1 * v.1) / (un * vn) });
                        d_ratio.push(un / vn);
                    }
                }
                if let (Some(p), Some(v)) = (prev_pred, tv) {
                    let vn = v.0.hypot(v.1);
                    p_epe.push((p.0 - v.0).hypot(p.1 - v.1));
                    if vn >= 1.0 {
                        let pn = p.0.hypot(p.1);
                        p_cos.push(if pn == 0.0 { 0.0 } else { (p.0 * v.0 + p.1 * v.1) / (pn * vn) });
                        p_ratio.push(pn / vn);
                    }
                }
                if k < 3 {
                    continue;
                }
                // IT1: shift by round(u0), refold the shifted pair, solve again (fail-closed).
                let it1 = u.and_then(|u0| {
                    let sh = (u0.0.round() as i64, u0.1.round() as i64);
                    let f1 = folds(old, new, w, h, r, sh, true);
                    let s1 = solve(&f1).ok()?;
                    let u1 = as_f(&s1);
                    let e1 = if f1.stt > 0 { s1.eres_num as f64 / s1.den as f64 / f1.stt as f64 } else { 0.0 };
                    Some(((sh.0 as f64 + u1.0, sh.1 as f64 + u1.1), e1))
                });
                let confident1 = matches!(it1, Some((u1, e1)) if e1 <= 0.6 && u1.0.hypot(u1.1) >= 2.0);
                n_truth += 1;
                let (vx, vy) = (vx / k as f64, vy / k as f64);
                let vn = vx.hypot(vy);
                if let Some((u1, _)) = it1 {
                    epe1.push((u1.0 - vx).hypot(u1.1 - vy));
                    if vn >= 1.0 {
                        let un = u1.0.hypot(u1.1);
                        cos1.push(if un == 0.0 { 0.0 } else { (u1.0 * vx + u1.1 * vy) / (un * vn) });
                        ratio1.push(un / vn);
                    }
                }
                if confident1 {
                    conf1 += 1;
                    if vn >= 1.0 {
                        conf1_moving += 1;
                        moving_conf1 += 1;
                    }
                }
                if vn >= 1.0 {
                    moving_cells += 1;
                    if confident {
                        moving_conf += 1;
                    }
                }
                if confident {
                    conf += 1;
                    if vn >= 1.0 {
                        conf_moving += 1;
                    }
                }
                match u {
                    None => refused += 1,
                    Some(u) => {
                        epe.push((u.0 - vx).hypot(u.1 - vy));
                        sx.push((u.0, vx));
                        sy.push((u.1, vy));
                        if vn >= 1.0 {
                            let un = u.0.hypot(u.1);
                            cosv.push(if un == 0.0 { 0.0 } else { (u.0 * vx + u.1 * vy) / (un * vn) });
                            ratio.push(un / vn);
                        }
                    }
                }
            }
        }
    }
    let ns = t0.elapsed().as_nanos();
    let q = |v: &mut Vec<f64>, p: f64| {
        if v.is_empty() {
            return f64::NAN;
        }
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * p) as usize]
    };
    let pearson = |v: &[(f64, f64)]| {
        let n = v.len() as f64;
        let (ma, mb) = v.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0 / n, a.1 + p.1 / n));
        let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
        for p in v {
            sab += (p.0 - ma) * (p.1 - mb);
            saa += (p.0 - ma).powi(2);
            sbb += (p.1 - mb).powi(2);
        }
        sab / (saa * sbb).sqrt()
    };
    println!(
        "GRID 10x6 single-pass LK vs MediaPipe landmark motion | face cells with truth {n_truth} | refused {refused} ({:.1}%) | Pearson r: x {:.3}, y {:.3} | moving cells (|v|>=1px) {}: median cos {:+.3}, cos>0.7 {:.1}%, median |u|/|v| {:.2} | EPE median {:.2} p90 {:.2} px | Kimi confident-motion: {conf} cells, precision (|v|>=1) {:.1}%, recall of moving {:.1}% | stream {:.2} ns/px incl. decode",
        refused as f64 / n_truth.max(1) as f64 * 100.0,
        pearson(&sx),
        pearson(&sy),
        moving_cells,
        q(&mut cosv.clone(), 0.5),
        cosv.iter().filter(|&&c| c > 0.7).count() as f64 / cosv.len().max(1) as f64 * 100.0,
        q(&mut ratio, 0.5),
        q(&mut epe.clone(), 0.5),
        q(&mut epe, 0.9),
        conf_moving as f64 / conf.max(1) as f64 * 100.0,
        moving_conf as f64 / moving_cells.max(1) as f64 * 100.0,
        ns as f64 / px_total.max(1) as f64
    );
    println!(
        "  after IT1 | moving cells: median cos {:+.3}, cos>0.7 {:.1}%, median |u|/|v| {:.2} | EPE median {:.2} p90 {:.2} px | Kimi confident-motion: {conf1} cells, precision (|v|>=1) {:.1}%, recall of moving {:.1}%",
        q(&mut cos1.clone(), 0.5),
        cos1.iter().filter(|&&c| c > 0.7).count() as f64 / cos1.len().max(1) as f64 * 100.0,
        q(&mut ratio1, 0.5),
        q(&mut epe1.clone(), 0.5),
        q(&mut epe1, 0.9),
        conf1_moving as f64 / conf1.max(1) as f64 * 100.0,
        moving_conf1 as f64 / moving_cells.max(1) as f64 * 100.0
    );
    println!(
        "  arm C (K={K} accumulation) | windows moving over 4 frames (|V|>=2px) {c_mov}: median cos {:+.3}, median |S|/|V| {:.2} | confident (consistency>=0.8, |S|>=2px): {c_conf}, precision {:.1}%, recall {:.1}% | cancelling windows (consistency<0.3 among sum|u|>=2px) {:.1}% | step reversals {:.1}%",
        q(&mut c_cos.clone(), 0.5),
        q(&mut c_ratio, 0.5),
        c_conf_mov as f64 / c_conf.max(1) as f64 * 100.0,
        c_mov_conf as f64 / c_mov.max(1) as f64 * 100.0,
        c_cancel as f64 / c_active.max(1) as f64 * 100.0,
        rev as f64 / rev_n.max(1) as f64 * 100.0
    );
    println!(
        "  arm D (prefetch + selective IT1) | moving cells: median cos {:+.3}, median |u|/|v| {:.2} | EPE median {:.2} p90 {:.2} px | IT1 run on {:.1}% of solved cells | Kimi confident: {d_conf}, precision {:.1}%, recall {:.1}% || prediction alone (no fold): median cos {:+.3}, |p|/|v| {:.2}, EPE median {:.2} p90 {:.2} px",
        q(&mut d_cos.clone(), 0.5),
        q(&mut d_ratio, 0.5),
        q(&mut d_epe.clone(), 0.5),
        q(&mut d_epe, 0.9),
        d_it1 as f64 / d_solved.max(1) as f64 * 100.0,
        d_conf_mov as f64 / d_conf.max(1) as f64 * 100.0,
        d_mov_conf as f64 / moving_cells.max(1) as f64 * 100.0,
        q(&mut p_cos.clone(), 0.5),
        q(&mut p_ratio, 0.5),
        q(&mut p_epe.clone(), 0.5),
        q(&mut p_epe, 0.9)
    );
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if std::env::var_os("GRID_RAW").is_some() {
        // a[1] unused (no frame directory); frames arrive on stdin. Size from GRID_W / GRID_H.
        let dim = |k: &str| std::env::var(k).ok().and_then(|s| s.parse().ok()).expect("GRID_W/GRID_H");
        grid_vs_landmarks(&[], dim("GRID_W"), dim("GRID_H"), &a[2]);
        return;
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(&a[1])
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "ppm"))
        .collect();
    files.sort();
    let (w, h, _) = read_ppm(&files[0]);
    if std::env::var_os("GRID").is_some() {
        grid_vs_landmarks(&files, w, h, &a[2]);
        return;
    }
    let frames: Vec<Vec<u8>> = files.iter().map(|f| luma(&read_ppm(f).2)).collect();
    let lm: Vec<f32> = std::fs::read(&a[2])
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let lmf = |f: usize| &lm[f * 956..(f + 1) * 956];
    let sets: [&[usize]; 3] = [&LEFT_EYE, &RIGHT_EYE, &MOUTH];
    if std::env::var_os("GATE").is_some() {
        gate(&frames, w, h, &lm, &a[3], &a[4], &a[5]);
        return;
    }

    // ---------------- real clip ----------------
    let (mut tc, mut lk5, mut lk6, mut it1) = (Stat::default(), Stat::default(), Stat::default(), Stat::default());
    let mut refusals = [0usize; 3];
    let (mut max_fold_bits, mut max_det_bits, mut max_eres_bits) = (0u32, 0u32, 0u32);
    let (mut rho, mut eres_n, mut et_n, mut deform, mut rho_it) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut moving = 0;
    for f in 2..frames.len() {
        for (ri, idx) in sets.iter().enumerate() {
            let r = region(lmf(f - 2), idx, w, h); // one box for both pairs: aligned coordinates
            let k = idx.len() as f64;
            let (mut vx, mut vy) = (0.0, 0.0);
            for &i in *idx {
                vx += f64::from(lmf(f)[i * 2] - lmf(f - 1)[i * 2]);
                vy += f64::from(lmf(f)[i * 2 + 1] - lmf(f - 1)[i * 2 + 1]);
            }
            let v = (vx / k, vy / k);
            let mut d = 0.0;
            for &i in *idx {
                let dx = f64::from(lmf(f)[i * 2] - lmf(f - 1)[i * 2]) - v.0;
                let dy = f64::from(lmf(f)[i * 2 + 1] - lmf(f - 1)[i * 2 + 1]) - v.1;
                d += dx.hypot(dy);
            }
            deform.push(d / k);
            if v.0.hypot(v.1) >= 1.0 {
                moving += 1;
            }
            let npx = ((r.x1 - r.x0 + 1) * (r.y1 - r.y0 + 1)) as u64;
            let _ = ri;
            // TC: two lobe folds (in a stream the previous pair's lobes are reused: bill one)
            let t0 = Instant::now();
            let lc = lobes(&frames[f - 1], &frames[f], w, r);
            tc.ns += t0.elapsed().as_nanos();
            tc.px += npx;
            let lp = lobes(&frames[f - 2], &frames[f - 1], w, r);
            tc.push(temporal_centroid(&lp, &lc), v);
            // LK5
            let t0 = Instant::now();
            let f5 = folds(&frames[f - 1], &frames[f], w, h, r, (0, 0), false);
            let s5 = solve(&f5);
            lk5.ns += t0.elapsed().as_nanos();
            lk5.px += npx;
            lk5.push(s5.as_ref().ok().map(as_f), v);
            // LK6
            let t0 = Instant::now();
            let f6 = folds(&frames[f - 1], &frames[f], w, h, r, (0, 0), true);
            let s6 = solve(&f6);
            lk6.ns += t0.elapsed().as_nanos();
            lk6.px += npx;
            lk6.push(s6.as_ref().ok().map(as_f), v);
            for x in [f6.sxx, f6.syy, f6.sxy.abs(), f6.sxt.abs(), f6.syt.abs(), f6.stt] {
                max_fold_bits = max_fold_bits.max(64 - x.unsigned_abs().leading_zeros());
            }
            match &s6 {
                Err(e) => {
                    refusals[*e as usize] += 1;
                }
                Ok(s) => {
                    max_det_bits = max_det_bits.max(bits(s.den));
                    max_eres_bits = max_eres_bits.max(bits(s.eres_num)).max(bits(i128::from(f6.stt) * s.den));
                    let et = f6.stt as f64;
                    let er = s.eres_num as f64 / s.den as f64;
                    rho.push(if et > 0.0 { er / et } else { 0.0 });
                    eres_n.push(er / f6.n as f64);
                    et_n.push(et / f6.n as f64);
                }
            }
            if s6.is_err() {
                rho.push(f64::NAN);
                eres_n.push(f64::NAN);
                et_n.push(f6.stt as f64 / f6.n as f64);
            }
            // IT1: one refinement from the rounded LK6 estimate
            let t0 = Instant::now();
            let r1 = s6.as_ref().ok().map(|s| {
                let u0 = as_f(s);
                let sh = (u0.0.round() as i64, u0.1.round() as i64);
                let f1 = folds(&frames[f - 1], &frames[f], w, h, r, sh, true);
                (sh, f1, solve(&f1))
            });
            it1.ns += lk6.ns.min(0) + t0.elapsed().as_nanos(); // refinement pass only
            it1.px += npx;
            match r1 {
                Some((sh, f1, Ok(s))) => {
                    let u1 = as_f(&s);
                    it1.push(Some((sh.0 as f64 + u1.0, sh.1 as f64 + u1.1)), v);
                    let et = f1.stt as f64;
                    rho_it.push(if et > 0.0 { s.eres_num as f64 / s.den as f64 / et } else { 0.0 });
                }
                _ => {
                    it1.push(None, v);
                    rho_it.push(f64::NAN);
                }
            }
        }
    }
    println!(
        "== real clip: {} (region, pair) samples, {moving} with |v| >= 1 px; LK6 refusals: singular {}, ill-conditioned {}, low-texture {}",
        deform.len(),
        refusals[0],
        refusals[1],
        refusals[2]
    );
    println!("{}", tc.line("TC"));
    println!("{}", lk5.line("LK5"));
    println!("{}", lk6.line("LK6"));
    println!("{} (cost = refinement pass only; total = LK6 + this)", it1.line("IT1"));
    println!(
        "  widths: max fold {max_fold_bits} bits (i64 holds 63), max det {max_det_bits} bits, max Stt·det / E_res·det {max_eres_bits} bits (i128 holds 127)"
    );
    // Escalation: does unexplained energy flag non-rigid deformation better than raw change energy?
    let mut thr = deform.clone();
    thr.sort_by(f64::total_cmp);
    let t90 = thr[thr.len() * 9 / 10];
    let keep: Vec<usize> = (0..deform.len()).filter(|&i| !rho[i].is_nan() && !rho_it[i].is_nan()).collect();
    let pos: Vec<bool> = keep.iter().map(|&i| deform[i] >= t90).collect();
    let pick = |v: &[f64]| keep.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    println!(
        "  escalation target: top-10 % landmark deformation (>= {t90:.3} px), {} positives of {} non-refused samples",
        pos.iter().filter(|&&p| p).count(),
        keep.len()
    );
    println!(
        "  AUC  E_t/n (raw change) {:.3} | E_res/n (unexplained after LK) {:.3} | rho = E_res/E_t {:.3} | rho after IT1 {:.3}",
        auc(&pick(&et_n), &pos),
        auc(&pick(&eres_n), &pos),
        auc(&pick(&rho), &pos),
        auc(&pick(&rho_it), &pos)
    );

    // ---------------- vectorised six-fold cost, bit-identity against the scalar fold ----------------
    {
        let (mut ns_s, mut ns_f, mut px, mut same, mut tot) = (0u128, 0u128, 0u64, 0usize, 0usize);
        for f in 1..frames.len() {
            for idx in sets {
                let r = region(lmf(f - 1), idx, w, h);
                let t0 = Instant::now();
                let a = folds(&frames[f - 1], &frames[f], w, h, r, (0, 0), true);
                ns_s += t0.elapsed().as_nanos();
                let t0 = Instant::now();
                let b = std::hint::black_box(folds_fast(&frames[f - 1], &frames[f], w, r));
                ns_f += t0.elapsed().as_nanos();
                px += b.n as u64;
                tot += 1;
                if (a.sxx, a.sxy, a.syy, a.sxt, a.syt, a.stt, a.n) == (b.sxx, b.sxy, b.syy, b.sxt, b.syt, b.stt, b.n) {
                    same += 1;
                }
            }
        }
        println!(
            "== six-fold cost over {tot} region-pairs, {px} interior px: scalar {:.3} ns/px | branch-free row kernel {:.3} ns/px | folds bit-identical in {same}/{tot}",
            ns_s as f64 / px as f64,
            ns_f as f64 / px as f64
        );
    }
    // ---------------- fail-closed control ----------------
    {
        let (cw, ch) = (64usize, 64usize);
        let rr = Rect { x0: 8, y0: 8, x1: 55, y1: 55 };
        let flat = vec![100u8; cw * ch];
        let vedge: Vec<u8> = (0..cw * ch).map(|i| if i % cw < 32 { 60 } else { 180 }).collect();
        let vedge2: Vec<u8> = (0..cw * ch).map(|i| if i % cw < 33 { 60 } else { 180 }).collect();
        let diag: Vec<u8> = (0..cw * ch).map(|i| if i % cw + i / cw < 64 { 60 } else { 180 }).collect();
        let diag2: Vec<u8> = (0..cw * ch).map(|i| if i % cw + i / cw < 65 { 60 } else { 180 }).collect();
        for (name, o, n) in [("flat", &flat, &flat), ("vertical edge moved 1 px", &vedge, &vedge2), ("diagonal edge moved 1 px", &diag, &diag2)] {
            let f = folds(o, n, cw, ch, rr, (0, 0), true);
            println!("== fail-closed control, {name}: {}", match solve(&f) { Ok(s) => format!("ACCEPTED u=({:+.2},{:+.2})", as_f(&s).0, as_f(&s).1), Err(e) => format!("refused {e:?}") });
        }
    }
    // ---------------- synthetic control (Codex): onset, constant, stop, reversal ----------------
    let f0 = frames.len() / 2;
    let r = region(lmf(f0), &MOUTH, w, h);
    let offs: [i64; 13] = [0, 0, 2, 4, 6, 8, 8, 8, 6, 4, 2, 2, 2];
    let make = |o: i64| -> Vec<u8> {
        let mut img = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let sx = (x as i64 - o).clamp(0, w as i64 - 1) as usize;
                img[y * w + x] = frames[f0][y * w + sx];
            }
        }
        img
    };
    let syn: Vec<Vec<u8>> = offs.iter().map(|&o| make(o)).collect();
    println!("== synthetic: real frame-{f0} texture, horizontal content offsets {offs:?}, mouth box fixed in frame coordinates");
    println!("  pair  truth dx | TC dx    | LK5 dx   | LK6 dx, rho      | IT1 dx, rho");
    for k in 2..syn.len() {
        let truth = offs[k] - offs[k - 1];
        let tcv = temporal_centroid(&lobes(&syn[k - 2], &syn[k - 1], w, r), &lobes(&syn[k - 1], &syn[k], w, r));
        let f5 = folds(&syn[k - 1], &syn[k], w, h, r, (0, 0), true);
        let s5 = solve(&f5);
        let fmt_s = |s: &Result<Solve, Refusal>, f: &Folds| match s {
            Ok(s) => format!("{:+.2}, {:.3}", as_f(s).0, if f.stt > 0 { s.eres_num as f64 / s.den as f64 / f.stt as f64 } else { 0.0 }),
            Err(e) => format!("refused {e:?}"),
        };
        let it = s5.as_ref().ok().map(|s| {
            let sh = (as_f(s).0.round() as i64, as_f(s).1.round() as i64);
            let f1 = folds(&syn[k - 1], &syn[k], w, h, r, sh, true);
            let s1 = solve(&f1);
            match &s1 {
                Ok(x) => format!("{:+.2}, {:.3}", sh.0 as f64 + as_f(x).0, if f1.stt > 0 { x.eres_num as f64 / x.den as f64 / f1.stt as f64 } else { 0.0 }),
                Err(e) => format!("refused {e:?}"),
            }
        });
        println!(
            "  {:>2}->{:<2} {truth:+3}      | {:8} | {:8} | {:16} | {}",
            k - 1,
            k,
            tcv.map_or("abstain".into(), |t| format!("{:+.2}", t.0)),
            s5.as_ref().map_or("refused".into(), |s| format!("{:+.2}", as_f(s).0)),
            fmt_s(&s5, &f5),
            it.unwrap_or_else(|| "refused".into())
        );
    }
}