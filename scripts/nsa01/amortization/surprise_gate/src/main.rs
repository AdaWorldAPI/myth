//! Scratch measurement (EXO-631 f7b7e919, not committed): Jan's frame-level surprise gate on the
//! blink clip. Per frame, the eye and mouth regions (boxes from the LAST INFERRED frame's
//! landmarks) are read as palette-256 luma codes; the high bitplanes are XORed against the last
//! inferred frame and popcounted. ndarray's RollingFloor (lower = stronger) holds the per-region
//! distribution of UNCHANGED weighted bits over skipped frames; a region whose value falls below
//! the floor's SigmaLevel(k) cut is a surprise and the frame is inferred. Inferred frames take
//! Myth's own output for that frame; skipped frames reuse the last inferred output.
//!
//! Lane provenance: the gate runs no model. "Myth's output" is whatever dump is passed in; the
//! published numbers used Myth's parity-oracle dump of the blink clip.
//! Timing (Kimi review, myth #22): the gate cost is reported per gate evaluation (every non-forced
//! frame, whether it then fires or not) and amortized per input frame.
//! usage: surprise_gate FRAME_DIR LM_MYTH.f32 NEEDLES_MYTH.u8 LM_MP.f32 NEEDLES_MP.u8
use ndarray::hpc::rolling_floor::{RollingFloor, SigmaLevel};
use std::path::PathBuf;

const LEFT_EYE: [usize; 16] = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
];
const RIGHT_EYE: [usize; 16] = [
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
];
const MOUTH: [usize; 20] = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
];
const BLINK_L: usize = 9;
const BLINK_R: usize = 10;
const SMILE_L: usize = 44;
const SMILE_R: usize = 45;
/// Bitplanes 7..=4 with weights 8, 4, 2, 1: codec noise lives in the low planes.
const PLANES: [(u32, u32); 4] = [(7, 8), (6, 4), (5, 2), (4, 1)];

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

fn f32s(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Region box (x0, y0, x1, y1) around landmark indices, grown by 30 %, clamped to the frame.
fn region(lm: &[f32], idx: &[usize], w: usize, h: usize) -> (usize, usize, usize, usize) {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &i in idx {
        let (x, y) = (lm[i * 2], lm[i * 2 + 1]);
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    let (gx, gy) = ((x1 - x0) * 0.15 + 2.0, (y1 - y0) * 0.15 + 2.0);
    let c = |v: f32, hi: usize| (v.max(0.0) as usize).min(hi - 1);
    (c(x0 - gx, w), c(y0 - gy, h), c(x1 + gx, w), c(y1 + gy, h))
}

/// Palette-256 codes of a region: BT.601 integer luma.
fn codes(rgb: &[u8], w: usize, r: (usize, usize, usize, usize)) -> Vec<u8> {
    let mut out = Vec::with_capacity((r.2 - r.0 + 1) * (r.3 - r.1 + 1));
    for y in r.1..=r.3 {
        for x in r.0..=r.2 {
            let o = (y * w + x) * 3;
            out.push(
                ((77 * u32::from(rgb[o])
                    + 150 * u32::from(rgb[o + 1])
                    + 29 * u32::from(rgb[o + 2]))
                    >> 8) as u8,
            );
        }
    }
    out
}

/// Weighted popcount of changed high bitplanes, packed 64 pixels per word.
fn change_energy(a: &[u8], b: &[u8]) -> u32 {
    let mut e = 0u32;
    for &(plane, weight) in &PLANES {
        let mut bits = 0u32;
        for (ca, cb) in a.chunks(64).zip(b.chunks(64)) {
            let (mut wa, mut wb) = (0u64, 0u64);
            for (k, (&x, &y)) in ca.iter().zip(cb).enumerate() {
                wa |= u64::from((x >> plane) & 1) << k;
                wb |= u64::from((y >> plane) & 1) << k;
            }
            bits += (wa ^ wb).count_ones();
        }
        e += bits * weight;
    }
    e
}

/// Runs of frames where `on(f)` holds: (start, end inclusive).
fn runs(n: usize, on: impl Fn(usize) -> bool) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut s = None;
    for f in 0..n {
        match (on(f), s) {
            (true, None) => s = Some(f),
            (false, Some(a)) => {
                v.push((a, f - 1));
                s = None;
            }
            _ => {}
        }
    }
    if let Some(a) = s {
        v.push((a, n - 1));
    }
    v
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&a[1])
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "ppm"))
        .collect();
    files.sort();
    let frames: Vec<_> = files.iter().map(read_ppm).collect();
    let (lm_my, nd_my, lm_mp, nd_mp) = (
        f32s(&a[2]),
        std::fs::read(&a[3]).unwrap(),
        f32s(&a[4]),
        std::fs::read(&a[5]).unwrap(),
    );
    let n = frames.len();
    let lm = |v: &[f32], f: usize| v[f * 956..(f + 1) * 956].to_vec();
    let nd = |v: &[u8], f: usize, k: usize| v[f * 52 + k];
    let blink = |v: &[u8], f: usize| nd(v, f, BLINK_L).max(nd(v, f, BLINK_R)) >= 128;
    let smile =
        |v: &[u8], f: usize| (u16::from(nd(v, f, SMILE_L)) + u16::from(nd(v, f, SMILE_R))) >= 256;
    let mp_blinks = runs(n, |f| blink(&nd_mp, f));
    let mp_smiles = runs(n, |f| smile(&nd_mp, f));
    let my_blinks_caught = mp_blinks
        .iter()
        .filter(|&&(s, e)| (s..=e).any(|f| blink(&nd_my, f)))
        .count();
    println!(
        "frames {n}; MediaPipe: {} blink events, {} smile events; Myth every-frame catches {my_blinks_caught} blinks",
        mp_blinks.len(),
        mp_smiles.len()
    );
    println!(
        "{:>3} {:>3} | {:>9} | {:>7} | {:>13} | {:>16} | {:>10} | {:>13} | {:>13}",
        "k",
        "M",
        "inferred",
        "blinks",
        "smile latency",
        "lm vs MP p95/max",
        "gate evals",
        "ns per eval",
        "ns per frame"
    );
    for k in [4u8, 8, 12] {
        for m in [6usize, 12, 24] {
            let (w, h) = (frames[0].0, frames[0].1);
            let mut last = 0usize; // last inferred frame
            let mut floors: Vec<RollingFloor> = Vec::new();
            let mut refcodes: Vec<Vec<u8>> = Vec::new();
            let mut regions = Vec::new();
            let mut src = vec![0usize; n]; // which inferred frame each output comes from
            let mut inferred = 0;
            let mut gate_ns = 0u128;
            let mut gate_evals = 0u128;
            for f in 0..n {
                let infer = if f == 0 || f - last >= m {
                    true
                } else {
                    gate_evals += 1;
                    let t0 = std::time::Instant::now();
                    let mut surprise = false;
                    for (ri, r) in regions.iter().enumerate() {
                        let c = codes(&frames[f].2, w, *r);
                        let total = 15 * c.len() as u32;
                        let unchanged = total - change_energy(&c, &refcodes[ri]);
                        let fl: &mut RollingFloor = &mut floors[ri];
                        // Needs two observations before σ means anything; until then observe only.
                        if fl.observations() >= 2 && unchanged < fl.threshold(SigmaLevel(k)) {
                            surprise = true;
                        }
                        fl.observe(unchanged);
                    }
                    gate_ns += t0.elapsed().as_nanos();
                    surprise
                };
                if infer {
                    inferred += 1;
                    last = f;
                    let l = lm(&lm_my, f);
                    regions = [&LEFT_EYE[..], &RIGHT_EYE[..], &MOUTH[..]]
                        .iter()
                        .map(|idx| region(&l, idx, w, h))
                        .collect();
                    refcodes = regions.iter().map(|r| codes(&frames[f].2, w, *r)).collect();
                    // Preheat: a fresh floor per inferred frame, anchored on "nothing changed".
                    floors = refcodes
                        .iter()
                        .map(|c| RollingFloor::from_params(15 * c.len() as u32, 1))
                        .collect();
                }
                src[f] = last;
            }
            let caught = mp_blinks
                .iter()
                .filter(|&&(s, e)| (s..=e).any(|f| blink(&nd_my, src[f])))
                .count();
            let lat: Vec<i64> = mp_smiles
                .iter()
                .filter_map(|&(s, e)| {
                    (s..=(e + 12).min(n - 1))
                        .find(|&f| smile(&nd_my, src[f]))
                        .map(|f| f as i64 - s as i64)
                })
                .collect();
            let mut err: Vec<f64> = (0..n)
                .flat_map(|f| {
                    let (g, p) = (lm(&lm_my, src[f]), lm(&lm_mp, f));
                    (0..478).map(move |i| {
                        f64::from(g[i * 2] - p[i * 2]).hypot(f64::from(g[i * 2 + 1] - p[i * 2 + 1]))
                    })
                })
                .collect();
            err.sort_by(|x, y| x.partial_cmp(y).unwrap());
            println!(
                "{k:>3} {m:>3} | {:>4}/{n} {:>3.0}% | {caught:>2}/{:<2}   | {:>13} | {:>7.3} / {:>6.2} | {gate_evals:>10} | {:>13} | {:>13}",
                inferred,
                inferred as f64 / n as f64 * 100.0,
                mp_blinks.len(),
                format!("{lat:?}"),
                err[(err.len() - 1) * 95 / 100],
                err[err.len() - 1],
                gate_ns / gate_evals.max(1),
                gate_ns / n as u128
            );
        }
    }
}
