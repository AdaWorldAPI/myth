//! Model identity: SHA-256 of the exact model bytes, checked at preparation.

use std::fmt;

use sha2::{Digest, Sha256};

/// A model file the configuration was written for.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct ModelIdentity {
    /// Member name inside `face_landmarker.task` (and the file name a model
    /// directory is expected to hold).
    pub file_name: String,
    /// SHA-256 of the unmodified file.
    pub sha256: [u8; 32],
}

impl ModelIdentity {
    /// An identity from a hex digest.
    ///
    /// # Panics
    /// When `sha256_hex` is not 64 hex digits (a configuration typo).
    #[must_use]
    pub fn new(file_name: &str, sha256_hex: &str) -> Self {
        Self {
            file_name: file_name.to_owned(),
            sha256: sha256_from_hex(sha256_hex),
        }
    }

    /// Check `bytes` against the pinned digest.
    pub fn verify(&self, bytes: &[u8]) -> Result<(), IdentityMismatch> {
        let got: [u8; 32] = Sha256::digest(bytes).into();
        if got == self.sha256 {
            Ok(())
        } else {
            Err(IdentityMismatch {
                file_name: self.file_name.clone(),
                expected: self.sha256,
                got,
            })
        }
    }

    /// The pinned digest as lowercase hex.
    #[must_use]
    pub fn hex(&self) -> String {
        hex(&self.sha256)
    }
}

impl fmt::Debug for ModelIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (sha256 {})", self.file_name, self.hex())
    }
}

/// The bytes offered for a model do not hash to its pinned digest.
#[derive(Clone, PartialEq, Eq)]
pub struct IdentityMismatch {
    pub file_name: String,
    pub expected: [u8; 32],
    pub got: [u8; 32],
}

impl fmt::Debug for IdentityMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: expected sha256 {}, got {}",
            self.file_name,
            hex(&self.expected),
            hex(&self.got)
        )
    }
}

impl fmt::Display for IdentityMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for IdentityMismatch {}

/// Decode a 64-digit lowercase/uppercase hex SHA-256.
///
/// # Panics
/// When `s` is not exactly 64 hex digits.
#[must_use]
pub const fn sha256_from_hex(s: &str) -> [u8; 32] {
    const fn nibble(c: u8) -> u8 {
        match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => panic!("not a hex digit"),
        }
    }
    let b = s.as_bytes();
    assert!(b.len() == 64, "a SHA-256 is 64 hex digits");
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = (nibble(b[2 * i]) << 4) | nibble(b[2 * i + 1]);
        i += 1;
    }
    out
}

/// Lowercase hex of `bytes`.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(DIGITS[usize::from(b >> 4)] as char);
        s.push(DIGITS[usize::from(b & 15)] as char);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trips_and_verify_detects_a_flipped_bit() {
        // SHA-256 of the empty string.
        let empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        let id = ModelIdentity::new("empty.bin", empty);
        assert_eq!(id.hex(), empty);
        assert!(id.verify(b"").is_ok());
        let e = id.verify(b"x").unwrap_err();
        assert_eq!(e.expected, id.sha256);
        assert_ne!(e.got, id.sha256);
        assert!(format!("{e}").contains("empty.bin"));
    }
}
