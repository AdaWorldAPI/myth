//! A compact binary encoding of one [`FaceLandmarkerResult`], so a result
//! can cross a thread or worker boundary (e.g. `postMessage` from a web
//! worker running the landmarker to the page that renders the overlay).
//!
//! Little-endian, versioned, self-delimiting; every count is checked against
//! the remaining bytes before anything is allocated. Floats travel as their
//! exact bits, so a decoded result equals the encoded one. Blendshape
//! *names* are not sent: they belong to the configuration, and the receiver
//! supplies them (resolved once, like [`crate::BlendshapeChannels`]).
//!
//! The execution lane travels as its stable label; an unknown label is
//! refused, never mapped to some default lane (EXO-630).

use std::fmt;
use std::sync::Arc;

use myth_face_landmarker::{
    Blendshapes, Detection, ExecutionPolicy, Face, FaceLandmarkerResult, FrameTimings, Landmark,
    NormRect, RoiSource, Timestamp,
};

/// Format identifier and version (`FLR` + 1).
const MAGIC: [u8; 4] = *b"FLR\x01";

/// Why bytes could not be decoded.
#[derive(Clone, PartialEq, Eq)]
pub enum WireError {
    /// Not this format or an unknown version.
    BadMagic,
    /// The bytes end early.
    Truncated,
    /// A tag or label with no meaning in this version.
    Invalid(String),
    /// Bytes left over after the result.
    Trailing(usize),
}

impl fmt::Debug for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => f.write_str("not a face landmarker result (wire v1)"),
            Self::Truncated => f.write_str("truncated face landmarker result"),
            Self::Invalid(m) => write!(f, "invalid face landmarker result: {m}"),
            Self::Trailing(n) => write!(f, "{n} trailing bytes after the result"),
        }
    }
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for WireError {}

struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    fn len(&mut self, n: usize) {
        self.u32(u32::try_from(n).unwrap_or(u32::MAX));
    }
    fn landmarks(&mut self, l: &[Landmark]) {
        self.len(l.len());
        for p in l {
            self.f32(p.x);
            self.f32(p.y);
            self.f32(p.z);
        }
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], WireError> {
        let (head, rest) = self
            .0
            .split_first_chunk::<N>()
            .ok_or(WireError::Truncated)?;
        self.0 = rest;
        Ok(*head)
    }
    fn u8(&mut self) -> Result<u8, WireError> {
        Ok(self.take::<1>()?[0])
    }
    fn u32(&mut self) -> Result<u32, WireError> {
        Ok(u32::from_le_bytes(self.take()?))
    }
    fn u64(&mut self) -> Result<u64, WireError> {
        Ok(u64::from_le_bytes(self.take()?))
    }
    fn f32(&mut self) -> Result<f32, WireError> {
        Ok(f32::from_bits(u32::from_le_bytes(self.take()?)))
    }
    /// A count of items of `item` bytes each, checked against what is left.
    fn count(&mut self, item: usize) -> Result<usize, WireError> {
        let n = self.u32()? as usize;
        if n.saturating_mul(item) > self.0.len() {
            return Err(WireError::Truncated);
        }
        Ok(n)
    }
    fn flag(&mut self) -> Result<bool, WireError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            t => Err(WireError::Invalid(format!("flag {t}"))),
        }
    }
    fn landmarks(&mut self) -> Result<Vec<Landmark>, WireError> {
        let n = self.count(12)?;
        (0..n)
            .map(|_| {
                Ok(Landmark {
                    x: self.f32()?,
                    y: self.f32()?,
                    z: self.f32()?,
                })
            })
            .collect()
    }
}

fn roi_source_tag(s: RoiSource) -> u8 {
    match s {
        RoiSource::Detection => 0,
        RoiSource::Tracking => 1,
    }
}

/// Encode `result` (blendshape names are not included).
#[must_use]
pub fn encode(result: &FaceLandmarkerResult) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(64 + result.faces.len() * 6_200));
    w.0.extend_from_slice(&MAGIC);
    let label = result.policy().label().as_bytes();
    w.len(label.len());
    w.0.extend_from_slice(label);
    let t = &result.timings;
    for ns in [
        t.preprocess_ns,
        t.detection_ns,
        t.landmarks_ns,
        t.blendshapes_ns,
        t.total_ns,
    ] {
        w.u64(ns);
    }
    match result.timestamp {
        Some(ts) => {
            w.u8(1);
            w.u64(ts.ns());
        }
        None => w.u8(0),
    }
    w.u64(result.image_width as u64);
    w.u64(result.image_height as u64);
    w.u8(u8::from(result.detector_ran));
    w.len(result.faces.len());
    for face in &result.faces {
        w.landmarks(&face.landmarks);
        match &face.unsmoothed_landmarks {
            Some(l) => {
                w.u8(1);
                w.landmarks(l);
            }
            None => w.u8(0),
        }
        w.f32(face.presence);
        match face.tongue_out {
            Some(v) => {
                w.u8(1);
                w.f32(v);
            }
            None => w.u8(0),
        }
        let r = &face.roi;
        for v in [r.x_center, r.y_center, r.width, r.height, r.rotation] {
            w.f32(v);
        }
        w.u8(roi_source_tag(face.roi_source));
        match &face.detection {
            Some(d) => {
                w.u8(1);
                for v in [d.score, d.xmin, d.ymin, d.width, d.height] {
                    w.f32(v);
                }
                w.len(d.keypoints.len());
                for &(x, y) in &d.keypoints {
                    w.f32(x);
                    w.f32(y);
                }
            }
            None => w.u8(0),
        }
        match &face.blendshapes {
            Some(b) => {
                w.u8(1);
                w.len(b.scores().len());
                for &s in b.scores() {
                    w.f32(s);
                }
            }
            None => w.u8(0),
        }
    }
    w.0
}

/// Decode a result; `names` are the configured blendshape names (their
/// count must match every face's score count).
pub fn decode(bytes: &[u8], names: &Arc<[String]>) -> Result<FaceLandmarkerResult, WireError> {
    let mut r = Reader(bytes);
    if r.take::<4>()? != MAGIC {
        return Err(WireError::BadMagic);
    }
    let n = r.count(1)?;
    let (label, rest) = r.0.split_at(n);
    r.0 = rest;
    let policy = match label {
        b"oracle" => ExecutionPolicy::Oracle,
        other => {
            return Err(WireError::Invalid(format!(
                "unknown execution lane {:?}",
                String::from_utf8_lossy(other)
            )));
        }
    };
    let mut timings = FrameTimings::new(policy);
    timings.preprocess_ns = r.u64()?;
    timings.detection_ns = r.u64()?;
    timings.landmarks_ns = r.u64()?;
    timings.blendshapes_ns = r.u64()?;
    timings.total_ns = r.u64()?;
    let timestamp = if r.flag()? {
        Some(Timestamp::from_ns(r.u64()?))
    } else {
        None
    };
    let dim = |v: u64| usize::try_from(v).map_err(|_| WireError::Invalid("image size".into()));
    let image_width = dim(r.u64()?)?;
    let image_height = dim(r.u64()?)?;
    let detector_ran = r.flag()?;
    // A face is at least 4 + 1 + 4 + 1 + 20 + 1 + 1 + 1 bytes.
    let face_count = r.count(33)?;
    let mut faces = Vec::with_capacity(face_count);
    for _ in 0..face_count {
        let landmarks = r.landmarks()?;
        let unsmoothed_landmarks = if r.flag()? {
            Some(r.landmarks()?)
        } else {
            None
        };
        let presence = r.f32()?;
        let tongue_out = if r.flag()? { Some(r.f32()?) } else { None };
        let roi = NormRect {
            x_center: r.f32()?,
            y_center: r.f32()?,
            width: r.f32()?,
            height: r.f32()?,
            rotation: r.f32()?,
        };
        let roi_source = match r.u8()? {
            0 => RoiSource::Detection,
            1 => RoiSource::Tracking,
            t => return Err(WireError::Invalid(format!("roi source {t}"))),
        };
        let detection = if r.flag()? {
            let (score, xmin, ymin, width, height) =
                (r.f32()?, r.f32()?, r.f32()?, r.f32()?, r.f32()?);
            let k = r.count(8)?;
            let keypoints = (0..k)
                .map(|_| Ok((r.f32()?, r.f32()?)))
                .collect::<Result<_, WireError>>()?;
            Some(Detection {
                score,
                xmin,
                ymin,
                width,
                height,
                keypoints,
            })
        } else {
            None
        };
        let blendshapes = if r.flag()? {
            let k = r.count(4)?;
            if k != names.len() {
                return Err(WireError::Invalid(format!(
                    "{k} blendshape scores for {} configured names",
                    names.len()
                )));
            }
            let scores = (0..k).map(|_| r.f32()).collect::<Result<_, _>>()?;
            Some(Blendshapes::new(Arc::clone(names), scores))
        } else {
            None
        };
        faces.push(Face {
            landmarks,
            unsmoothed_landmarks,
            presence,
            tongue_out,
            roi,
            roi_source,
            detection,
            blendshapes,
        });
    }
    if !r.0.is_empty() {
        return Err(WireError::Trailing(r.0.len()));
    }
    Ok(FaceLandmarkerResult {
        timestamp,
        image_width,
        image_height,
        faces,
        detector_ran,
        timings,
    })
}
