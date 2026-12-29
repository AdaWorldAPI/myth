use std::fmt;

use lance_graph_contract::class_view::{ClassId, ClassView, WideFieldMask};
use lance_graph_contract::ogar_codebook::{classid_concept, compose_classid};
use lance_graph_contract::ontology::{DisplayTemplate, FieldRef};
use lance_graph_contract::set_algebra::{Cmp, Logic, SetExpr};
use lance_graph_contract::set_rules::{Population, Truth};
use lance_graph_dt64::dr::{Focus, FrameRevisions, FrameStore, Guards, Scope};
use lance_graph_dt64::{
    AlgebraRef, Arg, BindStore, ClassSchema, Effect, Extent, Guard, MethodBinding, MethodId,
    SchemaRev, SigRev, ValueDemand,
};
use lance_graph_mask_risc::{Foreign, LaneRef, Out, Planes, Program, Scratch, execute_into};
use lance_graph_quack::set::{SetLowered, lower_set};
use lance_graph_quack::{Agg, Mask, Query, lower};
use lance_graph_r2il::FoldDialect;
use lance_graph_r2il::binding::{
    ExecPermit, FieldLanes, Gate, Prepared, R2ilLens, Resolution, prepare_gated, run_gated,
};
use lance_graph_r2il::polyfill::{
    AliasLanguage, POLYFILL_LENS, PolyfillView, polyfill_arities, position_of,
};

use crate::table::{BEHAVIOURS, Behaviour, FULL};

const FACE: ClassId = ogar_vocab::class_ids::FACE;
const REV: SchemaRev = SchemaRev(1);
const NOW: (Focus, Scope) = (Focus { revision: 1 }, Scope { id: 1 });
/// Rows of a face: the right side, then the left.
const SIDES: usize = 2;

/// The class as DT64 reads it: its own fields, and the same fields under every
/// behaviour of it.
struct FaceView {
    fields: Vec<FieldRef>,
    words: PolyfillView,
}

impl ClassView for FaceView {
    fn fields(&self, class: ClassId) -> &[FieldRef] {
        if class == FACE { &self.fields } else { &[] }
    }
    fn lens_fields(&self, lens: u32) -> Option<&[FieldRef]> {
        if lens == POLYFILL_LENS {
            return self.words.lens_fields(lens);
        }
        let ours = BEHAVIOURS
            .iter()
            .any(|b| compose_classid(FACE, b.arm) == lens);
        (ours && classid_concept(lens) == FACE).then_some(self.fields.as_slice())
    }
    fn template(&self, _: ClassId) -> DisplayTemplate {
        DisplayTemplate::Detail
    }
    fn dolce_category_id(&self, _: ClassId) -> u8 {
        0
    }
}

/// How strongly the muscles of one face contract, `[right, left]` per muscle.
#[derive(Clone, Debug)]
pub struct Contraction {
    /// One lane per muscle, in field order.
    lanes: Vec<[i32; SIDES]>,
    /// Per muscle the sides it was seen on, bit 0 right, bit 1 left.
    seen: Vec<[u64; 1]>,
}

/// Where the skin of one face has moved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skin {
    /// Micrometres per field and side; muscle fields stay `0`.
    moved: Vec<[i64; SIDES]>,
}

/// A name that is no field of `face`, or not of the kind asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NoSuchField(pub String);

impl fmt::Display for NoSuchField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "face has no such field: {}", self.0)
    }
}

impl std::error::Error for NoSuchField {}

struct Ready {
    /// WHEN, as a program that keeps the sides on which it is true.
    guard: Program,
    plan: Prepared,
    permit: ExecPermit,
    gate: Gate,
}

/// The behaviours of a face, registered once and ready to run.
pub struct Behaviours {
    view: FaceView,
    store: BindStore,
    frames: FrameStore,
    ready: Vec<Ready>,
    /// Fields before the first skin field.
    muscles: usize,
}

fn step(target: u8, word: &str, args: Vec<Arg>) -> Effect {
    let word = position_of(word).expect("a word of the polyfill");
    Effect {
        target,
        algebra: AlgebraRef {
            lens: POLYFILL_LENS,
            word,
        },
        args,
    }
}

impl Default for Behaviours {
    fn default() -> Self {
        Self::new()
    }
}

impl Behaviours {
    /// Registers [`BEHAVIOURS`] and prepares each once.
    ///
    /// # Panics
    /// If the table names a field the class does not have, uses a number twice
    /// or states a behaviour DT64 refuses. The table is fixed at compile time
    /// and a test builds it, so a caller never sees this.
    #[must_use]
    pub fn new() -> Self {
        let class = ogar_vocab::face();
        let is_skin = |n: &str| ["_out", "_up", "_front"].iter().any(|a| n.ends_with(a));
        let muscles = class
            .attributes
            .iter()
            .take_while(|a| !is_skin(&a.name))
            .count();
        let fields = class
            .attributes
            .into_iter()
            .map(|a| FieldRef::new(format!("ogar:face/{}", a.name), a.name))
            .collect();
        let mut store = BindStore::new();
        store
            .declare_algebra(POLYFILL_LENS, REV, Extent::DR64_CUBE, polyfill_arities())
            .expect("the polyfill is declared once");
        let mut it = Self {
            view: FaceView {
                fields,
                words: PolyfillView::new(AliasLanguage::R2il),
            },
            store,
            frames: FrameStore::new(FrameRevisions {
                source: 1,
                relation_map: 1,
                coordinates: 1,
            }),
            ready: Vec::new(),
            muscles,
        };
        for (position, behaviour) in (0..).zip(BEHAVIOURS) {
            it.register(position, behaviour);
        }
        it.ready = (0..)
            .zip(BEHAVIOURS)
            .map(|(position, b)| it.prepare(position, b))
            .collect();
        it
    }

    fn field(&self, name: &str) -> Result<u8, NoSuchField> {
        self.view
            .fields
            .iter()
            .position(|f| f.label == name)
            .and_then(|p| u8::try_from(p).ok())
            .ok_or_else(|| NoSuchField(name.to_string()))
    }

    fn register(&mut self, position: u16, b: &Behaviour) {
        let at = |name| self.field(name).expect("a field of the face");
        let muscle = at(b.muscle);
        // The strength is read into the first target, so that one is written
        // last: `sum(strength where 0 < strength)` over the one side that runs.
        let first = at(b.moves[0].0);
        let mut effects = vec![
            step(first, "IntSLess", vec![Arg::Const(0), Arg::Field(muscle)]),
            step(first, "SUM", vec![Arg::Field(first), Arg::Field(muscle)]),
        ];
        for (name, full) in b.moves[1..].iter().chain(&b.moves[..1]) {
            let (skin, full) = (at(name), Arg::Const(i64::from(*full)));
            effects.push(step(skin, "IntMult", vec![Arg::Field(first), full]));
            let share = vec![Arg::Field(skin), Arg::Const(i64::from(FULL))];
            effects.push(step(skin, "IntSDiv", share));
        }
        let behaviour = compose_classid(FACE, b.arm);
        let on = WideFieldMask::from_positions(&[muscle]);
        let method = MethodBinding {
            id: MethodId(b.arm.into()),
            sig_rev: SigRev(1),
            name: b.name.to_string(),
            on: on.clone(),
            when: Some(Guard::new(
                SetExpr::i32(muscle.into(), Cmp::Ge, 1),
                Logic::Kleene,
            )),
            reads: on,
            effects,
            population: Population::Distinct,
            truth: Truth::TwoValued,
            demand: ValueDemand::Values,
        };
        let schema = ClassSchema {
            schema_rev: REV,
            field_count: self.view.fields.len(),
            extent: Extent::DR64_CUBE,
        };
        self.store
            .register(&self.view, behaviour, schema, vec![method])
            .expect("DT64 accepts the behaviour");
        self.store
            .route(position, behaviour)
            .expect("a registered behaviour is routed");
    }

    fn prepare(&self, position: u16, b: &Behaviour) -> Ready {
        let method = self
            .store
            .method_ref(compose_classid(FACE, b.arm), MethodId(b.arm.into()))
            .expect("registered above");
        let plan = prepare_gated(
            &self.store,
            &self.view,
            R2ilLens {
                lens: POLYFILL_LENS,
                schema_rev: REV,
            },
            &Resolution {
                method: &method,
                schema_rev: REV,
                route: (self.store.current_version(), position),
                guards: &Guards {
                    frame: self.frames.seal(),
                    focus: NOW.0,
                    scope: NOW.1,
                },
            },
            &self.frames,
            NOW,
        )
        .expect("the steps are executable");
        let bound = self.store.admit(&method).expect("registered above");
        let when = bound.when.as_ref().expect("every behaviour has a guard");
        Ready {
            guard: self.guard(when),
            permit: ExecPermit {
                methods: vec![method],
            },
            gate: Gate {
                plane: 0,
                guard: when.witness(),
            },
            plan,
        }
    }

    /// WHEN as a program over the muscle lanes and their presence planes. Lane
    /// `n` is field `n`, and so is its plane.
    fn guard(&self, when: &Guard) -> Program {
        let Ok(SetLowered::Filter(set)) = lower_set(&when.expr, when.logic) else {
            panic!("a guard over a muscle is neither always nor never true");
        };
        let lanes: Vec<u16> = (0..).take(self.muscles).collect();
        let presence: Vec<_> = lanes.iter().map(|&n| (n, Mask(n))).collect();
        let filter = set.where_true(&lanes, &presence).expect("muscle fields");
        lower(&Query {
            filter,
            agg: Agg::Rows,
        })
        .expect("Quack keeps rows")
    }

    /// A face of which nothing has been seen yet.
    #[must_use]
    pub fn unseen(&self) -> Contraction {
        Contraction {
            lanes: vec![[0; SIDES]; self.muscles],
            seen: vec![[0]; self.muscles],
        }
    }

    /// Sets how strongly a muscle contracts, `0..=`[`FULL`]; `None` if it cannot
    /// be seen. Stronger than full is full.
    ///
    /// # Errors
    /// [`NoSuchField`] if the class has no muscle of that name.
    pub fn set(
        &self,
        face: &mut Contraction,
        muscle: &str,
        [right, left]: [Option<i32>; SIDES],
    ) -> Result<(), NoSuchField> {
        let field = usize::from(self.field(muscle)?);
        let (Some(lane), Some(seen)) = (face.lanes.get_mut(field), face.seen.get_mut(field)) else {
            return Err(NoSuchField(muscle.to_string()));
        };
        *lane = [right, left].map(|v| v.unwrap_or(0).clamp(0, FULL));
        *seen = [u64::from(right.is_some()) | u64::from(left.is_some()) << 1];
        Ok(())
    }

    /// WHEN: the sides on which each behaviour of [`BEHAVIOURS`] fires, `[right, left]`,
    /// in the order of the table.
    ///
    /// # Panics
    /// Never: the guards were made for these lanes.
    #[must_use]
    pub fn fires(&self, face: &Contraction) -> Vec<[bool; SIDES]> {
        let lanes: Vec<LaneRef<'_>> = face.lanes.iter().map(|l| LaneRef::I32(l)).collect();
        let seen: Vec<&[u64]> = face.seen.iter().map(|s| &s[..]).collect();
        let planes = Planes {
            n_rows: SIDES,
            masks: &seen,
            lanes: &lanes,
        };
        let when = |r: &Ready| {
            let mut fires = [0u64];
            let mut scratch = Scratch::for_program(&r.guard, SIDES).expect("two rows fit");
            let out = Out::Mask(&mut fires);
            execute_into(&r.guard, &planes, &Foreign::NONE, &mut scratch, out)
                .expect("the guard runs over the lanes it was made for");
            [0, 1].map(|side| fires[0] >> side & 1 == 1)
        };
        self.ready.iter().map(when).collect()
    }

    /// Runs every behaviour whose guard is true, side by side, and adds what
    /// they do to the same skin area. That sum is an assumption; see the crate.
    ///
    /// # Panics
    /// If the store refuses its own plan, which means it was changed after
    /// [`Behaviours::new`]; nothing here does that.
    #[must_use]
    pub fn act(&self, face: &Contraction) -> Skin {
        let lanes: Vec<LaneRef<'_>> = face.lanes.iter().map(|l| LaneRef::I32(l)).collect();
        let resident: Vec<Option<u16>> = (0..).map(Some).take(self.muscles).collect();
        let mut moved = vec![[0; SIDES]; self.view.fields.len()];
        for (r, fires) in self.ready.iter().zip(self.fires(face)) {
            for side in (0..SIDES).filter(|&s| fires[s]) {
                let only = [1u64 << side];
                let planes = Planes {
                    n_rows: SIDES,
                    masks: &[&only],
                    lanes: &lanes,
                };
                let foreign = Foreign::NONE;
                let done = run_gated(
                    &r.plan,
                    &self.store,
                    &self.frames,
                    NOW,
                    &r.permit,
                    FieldLanes { lanes: &resident },
                    &mut FoldDialect::new(&planes, &foreign),
                    &r.gate,
                )
                .expect("a prepared plan runs in its own store");
                for (field, micrometres) in done.output.values {
                    moved[usize::from(field)][side] += micrometres;
                }
            }
        }
        Skin { moved }
    }

    /// How far a skin field moved, `[right, left]` in micrometres.
    ///
    /// # Errors
    /// [`NoSuchField`] if the class has no skin field of that name.
    pub fn moved(&self, skin: &Skin, field: &str) -> Result<[i64; SIDES], NoSuchField> {
        let at = usize::from(self.field(field)?);
        if at < self.muscles {
            return Err(NoSuchField(field.to_string()));
        }
        Ok(skin.moved[at])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn acted(b: &Behaviours, muscles: &[(&str, [Option<i32>; 2])]) -> Skin {
        let mut face = b.unseen();
        for (muscle, strength) in muscles {
            b.set(&mut face, muscle, *strength).unwrap();
        }
        b.act(&face)
    }

    fn still(b: &Behaviours) -> Skin {
        b.act(&b.unseen())
    }

    #[test]
    fn a_smile_on_one_side_moves_that_side_as_measured() {
        let b = Behaviours::new();
        let skin = acted(&b, &[("zygomaticus_major", [Some(0), Some(FULL)])]);
        let smile = &BEHAVIOURS[1];
        assert_eq!(smile.moves.len(), 11);
        for (field, full) in smile.moves {
            assert_eq!(b.moved(&skin, field), Ok([0, i64::from(*full)]), "{field}");
        }
        assert_eq!(b.moved(&skin, "forehead_lower_up"), Ok([0, 0]));
    }

    #[test]
    fn half_the_strength_is_half_the_way() {
        let b = Behaviours::new();
        let skin = acted(&b, &[("zygomaticus_major", [Some(51), Some(255)])]);
        for (field, full) in BEHAVIOURS[1].moves {
            let [fifth, whole] = b.moved(&skin, field).unwrap();
            assert_eq!((fifth, whole), (i64::from(full / 5), i64::from(*full)));
        }
    }

    #[test]
    fn one_muscle_moves_two_areas_against_each_other() {
        let b = Behaviours::new();
        let skin = acted(&b, &[("frontalis", [Some(FULL); 2])]);
        assert_eq!(b.moved(&skin, "forehead_lower_up"), Ok([6_700; 2]));
        assert_eq!(b.moved(&skin, "forehead_upper_up"), Ok([-1_430; 2]));
    }

    #[test]
    fn what_is_not_seen_or_slack_does_not_move_the_skin() {
        let b = Behaviours::new();
        assert_eq!(
            acted(&b, &[("zygomaticus_major", [None, Some(0)])]),
            still(&b)
        );
        // The value is there and nobody saw it: only the presence plane says so.
        let mut face = b.unseen();
        b.set(&mut face, "zygomaticus_major", [Some(200); 2])
            .unwrap();
        let field = usize::from(b.field("zygomaticus_major").unwrap());
        assert_ne!(b.act(&face), still(&b));
        face.seen[field] = [0];
        assert_eq!(b.act(&face), still(&b));
    }

    #[test]
    fn a_behaviour_fires_on_the_side_where_its_muscle_is_seen_to_contract() {
        let b = Behaviours::new();
        assert_eq!(b.fires(&b.unseen()), [[false; 2]; 2]);
        let mut face = b.unseen();
        b.set(&mut face, "zygomaticus_major", [Some(1), Some(0)])
            .unwrap();
        b.set(&mut face, "frontalis", [None, Some(200)]).unwrap();
        // In the order of the table: the brow, then the smile.
        assert_eq!(b.fires(&face), [[false, true], [true, false]]);
        let names: Vec<_> = BEHAVIOURS.iter().map(|b| b.name).collect();
        assert_eq!(names, ["raise_brow", "smile"]);
    }

    #[test]
    fn two_behaviours_run_beside_each_other() {
        let b = Behaviours::new();
        let both = [
            ("zygomaticus_major", [Some(FULL), None]),
            ("frontalis", [None, Some(FULL)]),
        ];
        let skin = acted(&b, &both);
        assert_eq!(b.moved(&skin, "mouth_corner_front"), Ok([-4_555, 0]));
        assert_eq!(b.moved(&skin, "forehead_upper_up"), Ok([0, -1_430]));
    }

    #[test]
    fn a_muscle_without_a_measurement_does_nothing() {
        let b = Behaviours::new();
        assert_eq!(acted(&b, &[("nasalis", [Some(FULL); 2])]), still(&b));
    }

    #[test]
    fn names_are_checked_and_strength_is_bounded() {
        let b = Behaviours::new();
        let mut face = b.unseen();
        for wrong in ["biceps", "mouth_corner_up"] {
            let refused = b.set(&mut face, wrong, [Some(1); 2]);
            assert_eq!(refused, Err(NoSuchField(wrong.to_string())));
        }
        assert!(
            b.moved(&still(&b), "frontalis").is_err(),
            "not a skin field"
        );
        let strong = acted(&b, &[("frontalis", [Some(9_999), Some(-5)])]);
        assert_eq!(b.moved(&strong, "forehead_lower_up"), Ok([6_700, 0]));
    }

    #[test]
    fn a_number_keeps_its_behaviour() {
        let b = Behaviours::new();
        let mut arms: Vec<u16> = BEHAVIOURS.iter().map(|b| b.arm).collect();
        assert!(arms.iter().all(|a| *a >= 0xF800), "the consumer's range");
        arms.dedup();
        assert_eq!(arms.len(), BEHAVIOURS.len());
        let changed = Behaviour {
            moves: &[("chin_up", 1)],
            ..BEHAVIOURS[0]
        };
        let mut b = b;
        let again = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            b.register(0, &changed);
        }));
        assert!(again.is_err(), "DT64 never changes a registered behaviour");
    }
}
