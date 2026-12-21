//! NSA-02 W-quack-02 (verifier v6-013): prepared resident perception over
//! changing observations.
//!
//! Question: can the perception program (observed ∧ motion-needed ∧
//! valid-reference → terminal per-region fold) be prepared ONCE and
//! executed across thousands of frames whose only changes are runtime
//! data (presence bits, motion-needed bits, evidence values)?
//!
//! Arms: N ∈ {1, 10, 100, 1_000, 10_000} frames. Timed: lower() ns,
//! lower+compile (bind) ns, prepared execute ns/frame, oneshot
//! (lower-per-frame) ns/frame for comparison. Correctness: every frame's
//! sink equals the scalar oracle (byte equality). The rebinding trigger
//! (changed predicate operand) is exercised and accounted as binding cost.

use std::time::Instant;

use lance_graph_mask_risc::{
    execute_compiled, execute_into, CompiledProgram, Foreign, LaneRef, Out, Planes, Scratch,
};
use lance_graph_quack::{lower, Agg, Cmp, Col, Filter, GroupAddr, GroupAgg, Mask, Query};
use quack_mult_lab::Gen;

const ROWS: usize = 4_096;
const REGIONS: usize = 64;

fn query() -> Query {
    Query {
        filter: Filter::and([
            Filter::plane(Mask(0)),             // observed ∧ valid-reference
            Filter::plane(Mask(1)),             // motion-needed (this frame)
            Filter::cmp(Col(1), Cmp::EqU32(1)), // evidence kind == motion
        ]),
        agg: Agg::GroupReduce {
            key: GroupAddr::Local(Col(0)),
            agg: GroupAgg::Count,
        },
    }
}

/// The perception question, lowered once.
fn perception_program() -> CompiledProgram {
    CompiledProgram::new(lower(&query()).expect("lower"))
}

struct Observations {
    region: Vec<u32>,   // Col(0)
    evidence: Vec<u32>, // Col(1): 0 none, 1 motion
    present: Vec<u64>,  // Mask(0)
    needed: Vec<u64>,   // Mask(1)
}

impl Observations {
    fn seeded(seed: u64) -> Self {
        let mut g = Gen::new(seed);
        let region = (0..ROWS).map(|_| g.below(REGIONS as u32)).collect();
        let evidence = (0..ROWS).map(|_| g.below(2)).collect();
        let present = (0..ROWS / 64).map(|_| g.below(u32::MAX) as u64).collect();
        let needed = (0..ROWS / 64).map(|_| g.below(u32::MAX) as u64).collect();
        Observations {
            region,
            evidence,
            present,
            needed,
        }
    }

    /// One frame of runtime change: presence and motion-needed bits and
    /// evidence values move; the table shape and the program do not.
    fn advance(&mut self, g: &mut Gen) {
        for w in self.present.iter_mut() {
            *w = (*w ^ (g.below(u32::MAX) as u64)) & (g.below(u32::MAX) as u64 | 1);
        }
        for w in self.needed.iter_mut() {
            *w = g.below(u32::MAX) as u64;
        }
        for e in self.evidence.iter_mut() {
            *e = g.below(2);
        }
    }
}

fn oracle(o: &Observations) -> Vec<i64> {
    let mut want = vec![0i64; REGIONS];
    for i in 0..ROWS {
        if o.present[i / 64] >> (i % 64) & 1 == 1
            && o.needed[i / 64] >> (i % 64) & 1 == 1
            && o.evidence[i] == 1
        {
            want[o.region[i] as usize] += 1;
        }
    }
    want
}

fn run_prepared(prep: &CompiledProgram, o: &Observations, arena: &mut [u64]) -> Vec<i64> {
    let lanes = [LaneRef::U32(&o.region), LaneRef::U32(&o.evidence)];
    let masks: [&[u64]; 2] = [&o.present, &o.needed];
    let planes = Planes {
        n_rows: ROWS,
        masks: &masks,
        lanes: &lanes,
    };
    let mut sink = vec![0i64; REGIONS];
    let mut sc = Scratch::over_for_program(arena, prep.program(), ROWS).expect("carve");
    execute_compiled(
        &prep.compiled(),
        &planes,
        &Foreign::NONE,
        &mut sc,
        Out::I64(&mut sink),
        0..ROWS,
    )
    .expect("execute");
    sink
}

fn run_oneshot(o: &Observations) -> Vec<i64> {
    let p = lower(&query()).expect("lower");
    let lanes = [LaneRef::U32(&o.region), LaneRef::U32(&o.evidence)];
    let masks: [&[u64]; 2] = [&o.present, &o.needed];
    let planes = Planes {
        n_rows: ROWS,
        masks: &masks,
        lanes: &lanes,
    };
    let mut sink = vec![0i64; REGIONS];
    let mut sc = Scratch::for_program(&p, ROWS).expect("scratch");
    execute_into(&p, &planes, &Foreign::NONE, &mut sc, Out::I64(&mut sink)).expect("execute");
    sink
}

fn median(mut v: Vec<u128>) -> u128 {
    v.sort_unstable();
    v[v.len() / 2]
}

fn main() {
    // 1. Binding cost, measured apart.
    let t = Instant::now();
    for _ in 0..256 {
        let _ = lower(&query()).expect("lower");
    }
    let lower_ns = t.elapsed().as_nanos() / 256;

    let t = Instant::now();
    for _ in 0..256 {
        let _ = perception_program();
    }
    let bind_ns = t.elapsed().as_nanos() / 256;

    // Generous fixed arena; the carve takes its exact prefix (fail-closed
    // ScratchBufferTooSmall if it ever outgrows — that refusal IS the
    // measured contract, not an allocation).
    let mut arena = vec![0u64; 1 << 16];

    println!(
        "W-quack-02  rows={ROWS} regions={REGIONS}\nbinding: lower() {lower_ns} ns | lower+compile (bind) {bind_ns} ns"
    );
    println!(
        "{:<8} {:>14} {:>14} {:>12} {:>10}",
        "frames", "prep_ns/frame", "oneshot_ns/fr", "bind%@N", "oracle_ok"
    );

    for &n in &[1usize, 10, 100, 1_000, 10_000] {
        let mut o = Observations::seeded(0x5EED + n as u64);
        let mut g = Gen::new(0xBEEF + n as u64);
        let prep = perception_program();

        let mut ok = true;
        let mut exec_samples = Vec::new();
        let mut one_samples = Vec::new();
        for f in 0..n {
            let t = Instant::now();
            let got = run_prepared(&prep, &o, &mut arena);
            let e_ns = t.elapsed().as_nanos();
            ok &= got == oracle(&o);

            let t = Instant::now();
            let got2 = run_oneshot(&o);
            let o_ns = t.elapsed().as_nanos();
            ok &= got2 == got;

            if f + 4 >= n {
                exec_samples.push(e_ns);
                one_samples.push(o_ns);
            }
            o.advance(&mut g);
        }
        let prep_med = median(exec_samples);
        let one_med = median(one_samples);
        let bind_pct = (bind_ns as f64 / (prep_med.max(1) as f64 * n as f64)) * 100.0;
        println!(
            "{:<8} {:>14} {:>14} {:>11.2}% {:>10}",
            n,
            prep_med,
            one_med,
            bind_pct,
            if ok { "PASS" } else { "FAIL" }
        );
    }

    // Rebinding trigger: the predicate operand is baked into the program.
    let q2 = Query {
        filter: Filter::and([
            Filter::plane(Mask(0)),
            Filter::plane(Mask(1)),
            Filter::cmp(Col(1), Cmp::EqU32(2)),
        ]),
        agg: Agg::GroupReduce {
            key: GroupAddr::Local(Col(0)),
            agg: GroupAgg::Count,
        },
    };
    let p2 = CompiledProgram::new(lower(&q2).expect("lower"));
    assert_ne!(p2.program(), perception_program().program());
    println!("rebind-on-new-question: distinct Program for changed operand (accounted as binding cost)");
}
