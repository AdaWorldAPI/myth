//! Parity: ndarray PR #466 `guard_div_operands_pow2<R>` vs P3's numpy guard, on P3's own DIV operand pairs.
//! usage: guardparity even|away PAIRS.i64   (rows of 4 little-endian i64: n, d, n', d')
use ndarray::hpc::codec8::{TiesAway, TiesEven};
use ndarray::hpc::codec9::{guard_div_operands_pow2, Pow2DivGuardError};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[2]).unwrap();
    let v: Vec<i64> = raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
    let (mut n_ok, mut mism, mut refused, mut zero_num) = (0usize, 0usize, 0usize, 0usize);
    for r in v.chunks_exact(4) {
        let got = if a[1] == "even" { guard_div_operands_pow2::<TiesEven>(r[0], r[1]) } else { guard_div_operands_pow2::<TiesAway>(r[0], r[1]) };
        match got {
            Ok((n, d)) => {
                let (gn, gd) = (i64::from(n.value().unwrap()), i64::from(d.value().unwrap()));
                if (gn, gd) == (r[2], r[3]) { n_ok += 1 } else { mism += 1; if mism <= 5 { eprintln!("mismatch {r:?} -> ({gn},{gd})") } }
                if gn == 0 { zero_num += 1; assert_eq!(n.codeword(), 0x100, "rounded zero must be touched +0"); }
                assert!(!n.never_touched() && !d.never_touched());
            }
            Err(e) => { refused += 1; let _: Pow2DivGuardError = e; }
        }
    }
    println!("{}: pairs {}, identical {n_ok}, mismatched {mism}, refused {refused}, numerator rounded to +0 {zero_num}", a[1], v.len() / 4);
}
