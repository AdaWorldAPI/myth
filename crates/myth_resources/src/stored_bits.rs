//! Stable stored form of wgpu flag sets.
//!
//! Asset formats store `BufferUsages` and `ShaderStages` as the single `u32`
//! that wgpu 29 used. wgpu 31 keeps the WebGPU flags at the same bits of word 0
//! of a two-word array and moves the native-only flags to word 1, starting at
//! bit 0, so the stored word maps onto the new form exactly. Unknown bits are
//! rejected, as `from_bits` rejected them before.

use wgpu::wgt::{BufferUsagesBits, ShaderStagesBits};
use wgpu::{BufferUsages, ShaderStages};

// BufferUsages: WebGPU usages at bits 0..=9; BLAS_INPUT and TLAS_INPUT at 10 and 11.
const BUFFER_NATIVE_SHIFT: u32 = 10;
const BUFFER_NATIVE_BITS: u32 = 0b11;

// ShaderStages: WebGPU stages at bits 0..=2; TASK, MESH, RAY_GENERATION,
// ANY_HIT, CLOSEST_HIT and MISS at 3..=8.
const SHADER_NATIVE_SHIFT: u32 = 3;
const SHADER_NATIVE_BITS: u32 = 0b11_1111;

/// The stored word for `usage`.
#[must_use]
pub fn buffer_usages_to_bits(usage: BufferUsages) -> u32 {
    let [webgpu, native] = usage.bits().0;
    webgpu | (native << BUFFER_NATIVE_SHIFT)
}

/// The usages a stored word names, or `None` if it has unknown bits.
#[must_use]
pub fn buffer_usages_from_bits(bits: u32) -> Option<BufferUsages> {
    let native = bits >> BUFFER_NATIVE_SHIFT;
    if native & !BUFFER_NATIVE_BITS != 0 {
        return None;
    }
    let webgpu = bits & ((1 << BUFFER_NATIVE_SHIFT) - 1);
    BufferUsages::from_bits(BufferUsagesBits([webgpu, native]))
}

/// The stored word for `stages`.
#[must_use]
pub fn shader_stages_to_bits(stages: ShaderStages) -> u32 {
    let [webgpu, native] = stages.bits().0;
    webgpu | (native << SHADER_NATIVE_SHIFT)
}

/// The stages a stored word names, or `None` if it has unknown bits.
#[must_use]
pub fn shader_stages_from_bits(bits: u32) -> Option<ShaderStages> {
    let native = bits >> SHADER_NATIVE_SHIFT;
    if native & !SHADER_NATIVE_BITS != 0 {
        return None;
    }
    let webgpu = bits & ((1 << SHADER_NATIVE_SHIFT) - 1);
    ShaderStages::from_bits(ShaderStagesBits([webgpu, native]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The wgpu 29 bit of every flag, as that release defined it.
    #[test]
    fn stored_words_keep_the_wgpu_29_bit_of_every_flag() {
        let buffer = [
            (BufferUsages::MAP_READ, 1 << 0),
            (BufferUsages::MAP_WRITE, 1 << 1),
            (BufferUsages::COPY_SRC, 1 << 2),
            (BufferUsages::COPY_DST, 1 << 3),
            (BufferUsages::INDEX, 1 << 4),
            (BufferUsages::VERTEX, 1 << 5),
            (BufferUsages::UNIFORM, 1 << 6),
            (BufferUsages::STORAGE, 1 << 7),
            (BufferUsages::INDIRECT, 1 << 8),
            (BufferUsages::QUERY_RESOLVE, 1 << 9),
            (BufferUsages::BLAS_INPUT, 1 << 10),
            (BufferUsages::TLAS_INPUT, 1 << 11),
        ];
        for (flag, bit) in buffer {
            assert_eq!(buffer_usages_to_bits(flag), bit, "{flag:?}");
            assert_eq!(buffer_usages_from_bits(bit), Some(flag), "{flag:?}");
        }
        let shader = [
            (ShaderStages::VERTEX, 1 << 0),
            (ShaderStages::FRAGMENT, 1 << 1),
            (ShaderStages::COMPUTE, 1 << 2),
            (ShaderStages::TASK, 1 << 3),
            (ShaderStages::MESH, 1 << 4),
            (ShaderStages::RAY_GENERATION, 1 << 5),
            (ShaderStages::ANY_HIT, 1 << 6),
            (ShaderStages::CLOSEST_HIT, 1 << 7),
            (ShaderStages::MISS, 1 << 8),
        ];
        for (flag, bit) in shader {
            assert_eq!(shader_stages_to_bits(flag), bit, "{flag:?}");
            assert_eq!(shader_stages_from_bits(bit), Some(flag), "{flag:?}");
        }
    }

    #[test]
    fn every_stored_word_round_trips_or_is_rejected() {
        for bits in 0..(1u32 << 14) {
            match buffer_usages_from_bits(bits) {
                Some(usage) => assert_eq!(buffer_usages_to_bits(usage), bits),
                None => assert!(bits >= 1 << 12, "{bits:#x} rejected"),
            }
            match shader_stages_from_bits(bits) {
                Some(stages) => assert_eq!(shader_stages_to_bits(stages), bits),
                None => assert!(bits >= 1 << 9, "{bits:#x} rejected"),
            }
        }
        assert_eq!(buffer_usages_from_bits(u32::MAX), None);
        assert_eq!(shader_stages_from_bits(u32::MAX), None);
    }
}
