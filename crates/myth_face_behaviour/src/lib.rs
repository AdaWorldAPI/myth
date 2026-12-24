//! What the muscles of a face do to its skin.
//!
//! ```text
//! myth/face :: 0xF8##
//! ON    myth_face (0x1A01), one row per side: 24 muscles, 12 skin areas
//! WHEN  the guard given at registration, e.g. "zygomaticus major at least 1"
//! DO    ordered steps, each writing how far one skin area moved
//! ```
//!
//! OGAR owns the class and its field order, lance-graph's DT64 owns the
//! registration, Quack and mask-risc run it. This crate owns the behaviours:
//! [`BEHAVIOURS`] says what each muscle does and who measured it.
//!
//! # Seen, not seen, still
//!
//! A muscle that nobody can see is [`None`], not `0`. A guard over it is then
//! unknown, and an unknown guard does not fire.
//!
//! # Not in the browser yet
//!
//! At the revision this workspace pins, `lance-graph-mask-risc` does not
//! compile for wasm32. lance-graph main does.
//!
//! # What the numbers are
//!
//! They were measured on whole expressions, not on single muscles, so a smile
//! holds what other muscles add to a smile. How two behaviours add up on one
//! skin area has not been measured by anyone; [`Behaviours::act`] adds them,
//! which is an assumption. A muscle without a measurement has no behaviour
//! here: a guess is not registered.

#[cfg(feature = "lance-graph")]
mod acts;
mod table;

#[cfg(feature = "lance-graph")]
pub use acts::{Behaviours, Contraction, NoSuchField, Skin};
pub use table::{BEHAVIOURS, Behaviour, FULL};
