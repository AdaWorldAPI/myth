//! What the muscles of a face do to its skin.
//!
//! ```text
//! face :: 0xF8##
//! ON    face (0x0A05, Anatomy), one row per side: 24 muscles, 12 skin areas
//! WHEN  the guard given at registration, e.g. "zygomaticus major at least 1"
//! DO    ordered steps, each writing how far one skin area moved
//! ```
//!
//! Nothing here is about Myth: any app can use it, and the crate only lives in
//! this repository.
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
//! The smile was measured on people, as a whole expression and not as a single
//! muscle, so it holds what other muscles add to a smile. The raised brow has
//! only its directions from people; its sizes come from a face model. How two behaviours add up on one
//! skin area has not been measured by anyone; [`Behaviours::act`] adds them,
//! which is an assumption. A muscle without a source has no behaviour here: a
//! guess is not registered.

#[cfg(feature = "lance-graph")]
mod acts;
mod table;

#[cfg(feature = "lance-graph")]
pub use acts::{Behaviours, Contraction, NoSuchField, Skin};
pub use table::{BEHAVIOURS, Behaviour, FULL};
