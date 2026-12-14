//! 100% Safe Rust API for rav1d-safe decoder
//!
//! This module provides a fully safe, zero-copy API for decoding AV1 video.
//! It wraps the internal `rav1d` decoder with type-safe, lifetime-safe abstractions.
//!
//! # Features
//!
//! - **100% Safe Rust** - No `unsafe` code in this module
//! - **Zero-Copy** - Direct access to decoded pixel data without copying
//! - **Type Safety** - Enums and strong types instead of raw integers
//! - **HDR Support** - Full access to HDR10, HLG metadata
//! - **Multi-threaded** - Configurable thread pool for parallel decoding
//!
//! # Example
//!
//! ```no_run
//! use rav1d_safe::{Decoder, Settings, Planes};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut decoder = Decoder::new()?;
//! let obu_data = b"..."; // AV1 OBU bitstream data
//!
//! if let Some(frame) = decoder.decode(obu_data)? {
//!     println!("Decoded {}x{} frame at {}-bit",
//!              frame.width(), frame.height(), frame.bit_depth());
//!
//!     // Zero-copy access to pixel data
//!     match frame.planes() {
//!         Planes::Depth8(planes) => {
//!             let y_plane = planes.y();
//!             for row in y_plane.rows() {
//!                 // Process 8-bit row data
//!             }
//!         }
//!         Planes::Depth16(planes) => {
//!             let y_plane = planes.y();
//!             let pixel = y_plane.pixel(0, 0);
//!             println!("Top-left pixel: {}", pixel);
//!         }
//!     }
//! }
//! # Ok(())
//! # }
//! ```

#![forbid(unsafe_code)]

use crate::include::common::bitdepth::{BitDepth8, BitDepth16};
use crate::include::dav1d::data::Rav1dData;
use crate::include::dav1d::dav1d::{Rav1dDecodeFrameType, Rav1dInloopFilterType, Rav1dSettings};
use crate::include::dav1d::headers::{
    Rav1dColorPrimaries, Rav1dMatrixCoefficients, Rav1dPixelLayout, Rav1dTransferCharacteristics,
};
use crate::include::dav1d::picture::{Rav1dPicture, Rav1dPictureDataComponentInner};
use crate::src::c_arc::CArc;
use crate::src::disjoint_mut::DisjointImmutGuard;
use crate::src::error::Rav1dError;
use crate::src::internal::Rav1dContext;
use std::ops::Deref;
use std::sync::Arc;

/// Cooperative cancellation token support (issue #412). Re-exported from the
/// [`enough`] crate so callers can pass a `&dyn Stop` / `Arc<dyn Stop>` to
/// [`Decoder::set_stop`] without depending on `enough` directly.
use enough::Stop;

/// Decoder errors
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    InvalidSettings(&'static str),
    InitFailed,
    OutOfMemory,
    InvalidData,
    NeedMoreData,
    /// The in-flight decode was stopped cooperatively via the token set with
    /// [`Decoder::set_stop`] (issue #412). The caller owns the token and knows
    /// why it fired (cancellation vs. timeout); re-check it for the reason.
    Cancelled,
    Other(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSettings(msg) => write!(f, "invalid settings: {}", msg),
            Self::InitFailed => write!(f, "decoder initialization failed"),
            Self::OutOfMemory => write!(f, "out of memory"),
            Self::InvalidData => write!(f, "invalid data"),
            Self::NeedMoreData => write!(f, "need more data"),
            Self::Cancelled => write!(f, "decode cancelled via stop token"),
            Self::Other(msg) => write!(f, "decode error: {}", msg),
        }
    }
}

impl std::error::Error for Error {}

impl From<Rav1dError> for Error {
    fn from(err: Rav1dError) -> Self {
        match err {
            Rav1dError::EAGAIN => Self::NeedMoreData,
            Rav1dError::ENOMEM => Self::OutOfMemory,
            Rav1dError::EINVAL => Self::InvalidData,
            Rav1dError::ECANCELED => Self::Cancelled,
            #[cfg(not(feature = "c-ffi"))]
            Rav1dError::EPICLIMIT => Self::Other("native picture storage limit exceeded".into()),
            Rav1dError::EGeneric => Self::Other("generic error".to_string()),
            _ => Self::Other(format!("{:?}", err)),
        }
    }
}

/// Result type for the managed API. The error is wrapped in [`whereat::At`],
/// which records the source location where the failure surfaced (for
/// server-side logs). The internal decoder hot path uses the separate bare
/// `Rav1dError`/`Rav1dResult` types, so this wrapper never enters an inner
/// loop — it only applies at the per-frame managed-API boundary. Match the
/// inner error with `err.error()` (borrow) or `err.decompose().0` (owned).
pub type Result<T, E = whereat::At<Error>> = std::result::Result<T, E>;

/// How much the decoder tolerates from a stream that violates the AV1 specification.
///
/// AV1 leaves the handling of non-conforming streams to the decoder. dav1d conceals
/// what it can and keeps going — a video player would rather show a damaged frame
/// than stop — and that is what this port did unconditionally before 0.6.0. A
/// still-image pipeline usually wants the opposite: a corrupt AVIF should fail
/// instead of yielding garbage pixels, and an encoder bug that desynchronises the
/// symbol stream must not sail through an encode→decode round trip
/// (imazen/rav1d-safe#422 was exactly that).
///
/// Every check behind [`Strict`](Self::Strict) is a comparison at a point the
/// decoder already evaluates, or a once-per-OBU / once-per-tile header check.
/// None of them is in a per-pixel loop.
///
/// The variants are ordered: `Lenient < Strict`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum Strictness {
    /// dav1d's library default (`strict_std_compliance = 0`): conceal and continue.
    ///
    /// Non-conforming values are clamped or reset exactly as dav1d does, so output
    /// stays bit-exact with dav1d even on corrupt input. Use this when a
    /// best-effort frame beats an error, or to reproduce dav1d's output on a
    /// corrupt stream.
    Lenient,
    /// Reject what the AV1 reference decoder (libaom) rejects. **Default.**
    ///
    /// On top of `Lenient`:
    /// * dav1d's `strict_std_compliance` checks — OBU trailing bits after
    ///   sequence and frame headers, the padding after each tile's symbol decoder
    ///   (AV1 §8.2.4), the OBU forbidden bit, zero `timing_info` fields, an
    ///   `intra_only` frame refreshing every reference slot, `show_existing_frame`
    ///   of a non-showable frame, identity matrix coefficients with subsampled
    ///   chroma, and — under frame threading — an error in a reference frame
    ///   failing the frames that depend on it instead of concealing;
    /// * the AV1 §6.10.8 requirement that a decoded `segment_id` lies in
    ///   `0..=LastActiveSegId` (libaom: "Corrupted segment_ids"). dav1d resets an
    ///   out-of-range id to 0 and keeps parsing a symbol stream that has already
    ///   desynchronised, so every block after it is garbage.
    ///
    /// A rejected frame surfaces as [`Error::InvalidData`].
    #[default]
    Strict,
}

/// Decoder configuration settings
///
/// Construct with [`Settings::default()`], then assign the fields to customize.
/// This type is non-exhaustive; downstream callers cannot use struct literals.
///
/// ```
/// use rav1d_safe::{Settings, Strictness};
/// let mut settings = Settings::default();
/// settings.threads = 4;
/// settings.strictness = Strictness::Lenient;
/// assert_eq!(settings.strictness, Strictness::Lenient);
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Settings {
    /// Number of threads for decoding
    ///
    /// * `0` = auto-detect the worker count
    /// * `1` = single-threaded (default, simpler synchronous behavior)
    /// * `2+` = multiple workers, including tile parallelism within a frame
    ///
    /// With multiple workers, `decode()` may return `None`
    /// even when complete frame data is provided, as frames are processed asynchronously.
    /// Poll [`get_frame()`](Decoder::get_frame) between chunks, and call
    /// [`flush()`](Decoder::flush) once at end of input — it drains every frame still
    /// owed (in flight or queued in the last chunk) before it resets.
    ///
    /// Tile threading is always available. With `threads > 1` and
    /// [`max_frame_delay`](Self::max_frame_delay) left at `0`, the decoder also keeps
    /// two frames in flight (frame threading, which scales much better than tile
    /// threading on video). That makes `decode()` asynchronous: it may return `None`
    /// for a frame that is still being decoded, so poll
    /// [`get_frame()`](Decoder::get_frame) after each call. Set
    /// [`max_frame_delay`](Self::max_frame_delay) to `1` to keep `decode()`
    /// synchronous. For stills, additional workers help mainly when the image has
    /// multiple tiles.
    pub threads: u32,

    /// Apply film grain synthesis during decoding
    pub apply_grain: bool,

    /// Maximum frame size in total pixels, i.e. width * height (0 = unlimited)
    ///
    /// Default: 120,000,000 (120 MP — admits 108 MP phone photos). Set to 0 to disable the limit.
    /// Frames exceeding this limit are rejected during OBU parsing with `Err(InvalidData)`.
    pub frame_size_limit: u32,

    /// Limit the sum of requested native picture-plane allocation bytes.
    ///
    /// Counts alignment and padded rows across reconstruction, reference frames,
    /// film-grain copies and caller-held frames. Admission happens before plane
    /// allocation. A picture stays charged until its last native owner drops,
    /// even after reset or decoder destruction. `Some(0)` refuses every picture;
    /// `None` keeps the ordinary pooled allocator.
    ///
    /// Bounded pictures bypass the reusable plane cache so freed storage cannot
    /// outlive its charge. This excludes decoder workspace, input, metadata,
    /// thread stacks, allocator overhead and excess allocator capacity. It is
    /// not a process-memory or total decoder-memory bound. Refusal is reported
    /// as `Error::Other("native picture storage limit exceeded")` with a trace.
    /// The `c-ffi` build rejects `Some(_)` at construction.
    pub max_picture_bytes: Option<usize>,

    /// Decode all layers or just the selected operating point
    pub all_layers: bool,

    /// Operating point to decode (0-31)
    pub operating_point: u8,

    /// Output invisible frames (frames not meant for display)
    pub output_invisible_frames: bool,

    /// Inloop filters to apply during decoding
    pub inloop_filters: InloopFilters,

    /// Which frame types to decode
    pub decode_frame_type: DecodeFrameType,

    /// Maximum number of frames in flight for frame threading.
    ///
    /// * `0` = auto (default): `1` when `threads == 1`, otherwise `2`. Measured on real
    ///   480p-4K footage (aomenc and SVT-AV1 encodes, 4 and 8 threads), a second frame
    ///   in flight takes 0.47-0.76x the time of tile threading alone in untracked builds
    ///   and 0.67-0.84x in tracked builds. A third or fourth frame adds working set
    ///   without helping. The one regression is all-intra 4K sequences at 4 threads
    ///   (about 1.15-1.45x slower), which have nothing to pipeline anyway.
    /// * `1` = no frame threading (tile parallelism only; `decode()` stays synchronous)
    /// * `2+` = up to N frames decoded in parallel (capped at `threads`)
    ///
    /// For still image formats (AVIF, HEIC) a single frame cannot pipeline, so this only
    /// matters for sequences; set `1` there if `decode()` must never return `None`.
    pub max_frame_delay: u32,

    /// Enforce strict standard compliance.
    ///
    /// Deprecated alias for [`strictness`](Self::strictness): `true` behaves as
    /// [`Strictness::Strict`]. When both are set, the stricter one applies. Kept
    /// so `Settings { strict_std_compliance: true, ..Default::default() }` keeps
    /// compiling; it will be removed in a later 0.x release.
    #[deprecated(since = "0.6.0", note = "use `strictness`")]
    pub strict_std_compliance: bool,

    /// How the decoder treats a stream that violates the AV1 specification.
    ///
    /// Default: [`Strictness::Strict`] — corrupt or non-conforming tile data is an
    /// [`Error::InvalidData`] instead of garbage pixels. Set
    /// [`Strictness::Lenient`] for dav1d's conceal-and-continue behaviour.
    pub strictness: Strictness,

    /// CPU feature level for SIMD dispatch.
    ///
    /// Selects flags for mask-gated pixel DSP dispatch.
    /// Default is `CpuLevel::Native` (use all detected features).
    ///
    /// Token-dispatched kernels can select SIMD independently of these flags.
    /// See [`CpuLevel::Scalar`] for the conformance-tool limitation and gates.
    pub cpu_level: CpuLevel,
}

impl Settings {
    /// The strictness that actually applies, honouring the deprecated
    /// `strict_std_compliance` flag (the stricter of the two wins).
    #[allow(deprecated)]
    pub(crate) fn effective_strictness(&self) -> Strictness {
        let legacy = if self.strict_std_compliance {
            Strictness::Strict
        } else {
            Strictness::Lenient
        };
        self.strictness.max(legacy)
    }
}

#[allow(deprecated)]
impl Settings {
    /// The frame delay handed to the core: `max_frame_delay` as given, or for auto (`0`)
    /// two frames when there are worker threads to run them and one otherwise.
    fn effective_frame_delay(&self) -> i32 {
        match self.max_frame_delay {
            0 if self.threads == 1 => 1,
            0 => 2,
            n => n as i32,
        }
    }
}

impl Default for Settings {
    // Preserve the legacy field's default while callers migrate to strictness.
    #[allow(deprecated)]
    fn default() -> Self {
        Self {
            // Use single-threaded decoding by default for simpler, deterministic behavior.
            // With threads=0 (auto), frame threading is enabled which causes decode() to
            // return None even when a complete frame has been provided, because frame threads
            // need time to process. Users can set threads=0 for better performance but must
            // handle the asynchronous behavior by calling decode() or flush() multiple times.
            threads: 1,
            apply_grain: true,
            frame_size_limit: 120_000_000, // 120 MP (admits 108 MP phone photos)
            max_picture_bytes: None,
            all_layers: true,
            operating_point: 0,
            max_frame_delay: 0,
            output_invisible_frames: false,
            inloop_filters: InloopFilters::all(),
            decode_frame_type: DecodeFrameType::All,
            strict_std_compliance: false,
            strictness: Strictness::default(),
            cpu_level: CpuLevel::Native,
        }
    }
}

/// Debug gate (feature `__bisect`): `RAV1D_LOG=1` enables stderr decode
/// logging through the managed API. Default builds never read the env.
#[cfg(feature = "__bisect")]
#[inline]
fn env_logger_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RAV1D_LOG").is_some())
}

#[cfg(not(feature = "__bisect"))]
#[inline(always)]
fn env_logger_enabled() -> bool {
    false
}

impl From<Settings> for Rav1dSettings {
    fn from(settings: Settings) -> Self {
        let strictness = settings.effective_strictness();
        #[cfg(not(feature = "c-ffi"))]
        let allocator = crate::include::dav1d::picture::Rav1dPicAllocator::with_limit(
            settings.max_picture_bytes,
        );
        #[cfg(feature = "c-ffi")]
        let allocator = Default::default();
        Self {
            n_threads: settings.threads as i32,
            max_frame_delay: settings.effective_frame_delay(),
            apply_grain: settings.apply_grain,
            operating_point: settings.operating_point,
            all_layers: settings.all_layers,
            frame_size_limit: settings.frame_size_limit,
            allocator,
            logger: if env_logger_enabled() {
                Some(crate::src::log::Rav1dLogger::Stderr)
            } else {
                None
            },
            strictness,
            output_invisible_frames: settings.output_invisible_frames,
            inloop_filters: settings.inloop_filters.into(),
            decode_frame_type: settings.decode_frame_type.into(),
        }
    }
}

/// Inloop filter flags
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InloopFilters {
    bits: u8,
}

impl InloopFilters {
    pub const DEBLOCK: Self = Self {
        bits: Rav1dInloopFilterType::DEBLOCK.bits(),
    };
    pub const CDEF: Self = Self {
        bits: Rav1dInloopFilterType::CDEF.bits(),
    };
    pub const RESTORATION: Self = Self {
        bits: Rav1dInloopFilterType::RESTORATION.bits(),
    };

    /// Enable all inloop filters
    pub const fn all() -> Self {
        Self {
            bits: Rav1dInloopFilterType::DEBLOCK.bits()
                | Rav1dInloopFilterType::CDEF.bits()
                | Rav1dInloopFilterType::RESTORATION.bits(),
        }
    }

    /// Disable all inloop filters
    pub const fn none() -> Self {
        Self { bits: 0 }
    }

    pub const fn contains(&self, other: Self) -> bool {
        (self.bits & other.bits) == other.bits
    }

    pub const fn union(self, other: Self) -> Self {
        Self {
            bits: self.bits | other.bits,
        }
    }
}

impl From<InloopFilters> for Rav1dInloopFilterType {
    fn from(filters: InloopFilters) -> Self {
        Self::from_bits_retain(filters.bits)
    }
}

/// Which frame types to decode
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeFrameType {
    /// Decode all frame types
    All,
    /// Decode only reference frames
    Reference,
    /// Decode only intra frames
    Intra,
    /// Decode only key frames
    Key,
}

impl From<DecodeFrameType> for Rav1dDecodeFrameType {
    fn from(ft: DecodeFrameType) -> Self {
        match ft {
            DecodeFrameType::All => Self::All,
            DecodeFrameType::Reference => Self::Reference,
            DecodeFrameType::Intra => Self::Intra,
            DecodeFrameType::Key => Self::Key,
        }
    }
}

/// CPU feature level for SIMD dispatch control.
///
/// Controls which instruction sets the decoder is allowed to use at runtime.
/// Higher levels include all instructions from lower levels. Setting a level
/// that isn't available on the current hardware is safe — it falls back to
/// the highest available level below it.
///
/// Use [`CpuLevel::platform_levels()`] to discover which levels are testable
/// on the current hardware.
///
/// # Example
///
/// ```no_run
/// use rav1d_safe::{Decoder, Settings, CpuLevel};
///
/// // Select scalar pixel-dispatch flags (see the token-dispatch limit below).
/// let mut settings = Settings::default();
/// settings.cpu_level = CpuLevel::Scalar;
/// let mut decoder = Decoder::with_settings(settings).unwrap();
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[derive(Default)]
pub enum CpuLevel {
    /// Zero pixel-dispatch flags. Available on all platforms.
    ///
    /// Mask-gated DSP kernels use scalar fallbacks. Several baseline ARM
    /// NEON dispatchers, and x86 entropy/coefficient token dispatchers, select
    /// SIMD independently of this mask. For enforced fallback conformance,
    /// use the token-permutation gate or the `decode_md5` example.
    Scalar,

    /// x86-64-v2: SSE2 + SSSE3 + SSE4.1.
    /// Baseline for most x86-64 CPUs since ~2008.
    ///
    /// **In a default build this behaves exactly like [`Self::Scalar`].**
    /// Nothing under `src/safe_simd/` reads the SSE2/SSSE3/SSE4.1 flags: every
    /// x86 dispatcher gates on `summon_avx2()` or higher, so the safe-SIMD tier
    /// ladder starts at AVX2 and a pre-Haswell x86 gets no vector kernels.
    /// The level is not inert in every build — `--features asm` links dav1d's
    /// SSSE3/SSE4.1 assembly —
    /// but for the default (safe-SIMD) build, treat it as a synonym
    /// for `Scalar`. See `docs/X64_APPLICABILITY.md` H2.
    X86V2,

    /// x86-64-v3: V2 + AVX2 + FMA.
    /// Haswell (2013) and newer. This is the primary SIMD path for rav1d-safe.
    X86V3,

    /// x86-64-v4: V3 + AVX-512 (Ice Lake subset).
    /// Ice Lake (2019) and newer. Only used for a few functions in rav1d.
    X86V4,

    /// ARM NEON baseline (mandatory on AArch64).
    Neon,

    /// ARM NEON + dot product instructions (ARMv8.2+).
    NeonDotprod,

    /// ARM NEON + i8mm instructions (ARMv8.6+).
    NeonI8mm,

    /// Use all features detected at runtime. Default.
    #[default]
    Native,
}

impl CpuLevel {
    /// Convert to the raw bitmask for `rav1d_set_cpu_flags_mask`.
    ///
    /// On a platform where the level doesn't apply (e.g. `X86V3` on ARM),
    /// returns `0` (scalar).
    pub const fn to_mask(self) -> u32 {
        match self {
            Self::Scalar => 0,

            // x86_64 flags: SSE2=0, SSSE3=1, SSE41=2, AVX2=3, AVX512ICL=4
            Self::X86V2 => {
                (1 << 0) | (1 << 1) | (1 << 2) // SSE2 + SSSE3 + SSE4.1
            }
            Self::X86V3 => {
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) // + AVX2
            }
            Self::X86V4 => {
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) // + AVX-512 ICL
            }

            // aarch64 flags: NEON=0, DOTPROD=1, I8MM=2, SVE=3, SVE2=4
            Self::Neon => 1 << 0,
            Self::NeonDotprod => (1 << 0) | (1 << 1),
            Self::NeonI8mm => (1 << 0) | (1 << 1) | (1 << 2),

            Self::Native => u32::MAX,
        }
    }

    /// List all CPU levels relevant to the current platform, from most
    /// restrictive (Scalar) to least restrictive (Native).
    ///
    /// Only includes levels that differ in behavior on this platform.
    /// For example, on x86_64 this returns `[Scalar, X86V2, X86V3, X86V4, Native]`.
    pub fn platform_levels() -> &'static [CpuLevel] {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            &[
                CpuLevel::Scalar,
                CpuLevel::X86V2,
                CpuLevel::X86V3,
                CpuLevel::X86V4,
                CpuLevel::Native,
            ]
        }
        #[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
        {
            &[
                CpuLevel::Scalar,
                CpuLevel::Neon,
                CpuLevel::NeonDotprod,
                CpuLevel::NeonI8mm,
                CpuLevel::Native,
            ]
        }
        #[cfg(not(any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "arm",
            target_arch = "aarch64",
        )))]
        {
            &[CpuLevel::Scalar, CpuLevel::Native]
        }
    }

    /// Short human-readable name for this level.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::X86V2 => "x86-64-v2",
            Self::X86V3 => "x86-64-v3",
            Self::X86V4 => "x86-64-v4",
            Self::Neon => "neon",
            Self::NeonDotprod => "neon-dotprod",
            Self::NeonI8mm => "neon-i8mm",
            Self::Native => "native",
        }
    }
}

impl std::fmt::Display for CpuLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Safe AV1 decoder instance
///
/// This is the main entry point for decoding AV1 video. It wraps the internal
/// `rav1d` decoder with a safe, type-safe interface.
///
/// # Example
///
/// ```no_run
/// use rav1d_safe::Decoder;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut decoder = Decoder::new()?;
/// let obu_data = b"...";
///
/// if let Some(frame) = decoder.decode(obu_data)? {
///     println!("Decoded {}x{}", frame.width(), frame.height());
/// }
/// # Ok(())
/// # }
/// ```
pub struct Decoder {
    ctx: Arc<Rav1dContext>,
    worker_handles: Vec<std::thread::JoinHandle<()>>,
    /// Cooperative cancellation/progress control (issue #412). Kept here as
    /// well as in the context so that on any decode error we can authoritatively
    /// report [`Error::Cancelled`] by re-checking the caller's control —
    /// independent of how the internal error code is plumbed.
    stop: Option<how_far::SharedPulse>,
    last_cancel_reason: Option<enough::StopReason>,
    input_ended: bool,
    drained: bool,
    /// Pictures taken out of the decoder to let a blocked `decode()` retry its packet
    /// (see [`Decoder::decode`]); always handed out before anything newer.
    pending: std::collections::VecDeque<Frame>,
}

/// One owned chunk of AV1 OBUs with caller-supplied timing.
///
/// Pass complete OBUs (normally one temporal unit), not arbitrary network read
/// fragments. Container parsing and time-base conversion belong to the caller.
/// [`Decoder::send_packet`] empties this packet only when accepted. Backpressure
/// leaves the exact same allocation available for retry without copying.
pub struct Packet {
    inner: Rav1dData,
}

impl Packet {
    /// Take ownership of a nonempty compressed buffer.
    pub fn new(data: Vec<u8>) -> Result<Self> {
        if data.is_empty() {
            return Err(Error::InvalidData.into());
        }
        let data = crate::src::c_box::CBox::from_box(data.into_boxed_slice());
        let data = CArc::wrap(data).map_err(|_| Error::OutOfMemory)?;
        let size = data.len();
        Ok(Self {
            inner: Rav1dData {
                data: Some(data),
                m: crate::include::dav1d::common::Rav1dDataProps {
                    size,
                    ..Default::default()
                },
            },
        })
    }

    /// Set presentation timestamp in caller-defined units.
    ///
    /// The default, `i64::MIN`, means unknown. All output pictures produced by
    /// this packet inherit this value; submit distinct temporal units separately
    /// when they have different timestamps. Negative timestamps are supported.
    pub fn with_timestamp(mut self, timestamp: i64) -> Self {
        self.inner.m.timestamp = timestamp;
        self
    }

    /// Set duration in the same units as timestamp (default: zero/unknown).
    /// The decoder carries this value unchanged; it does not derive durations.
    pub fn with_duration(mut self, duration: i64) -> Self {
        self.inner.m.duration = duration;
        self
    }

    /// Set a caller-defined input byte offset (default: -1/unknown).
    pub fn with_offset(mut self, offset: i64) -> Self {
        self.inner.m.offset = offset;
        self
    }

    /// Attach opaque owned context to every presentation produced by this packet.
    ///
    /// The decoder does not interpret this value. Container adapters can carry
    /// an immutable configuration snapshot, clock, or packet provenance without
    /// guessing which input produced delayed or reordered output. A show-existing
    /// presentation receives its own packet's context, not the original coded
    /// picture's context. Packets submitted without this call have no context.
    ///
    /// Backpressure and errors retain the packet and its context for the caller.
    /// After acceptance, native input, reference pictures and returned frames
    /// retain shared ownership as needed. End of input does not clear reference
    /// pictures. The last owner releases the value; this is not a per-frame
    /// completion notification. Avoid owning the decoder from its own context.
    /// The context must also be `RefUnwindSafe`, preserving the packet's
    /// existing unwind-safety contract while its opaque value is shared.
    pub fn with_context(
        mut self,
        context: Arc<dyn core::any::Any + Send + Sync + core::panic::RefUnwindSafe>,
    ) -> Self {
        self.inner.m.context = Some(context);
        self
    }

    /// Number of compressed bytes, or zero after successful acceptance.
    pub fn len(&self) -> usize {
        self.inner.data.as_ref().map_or(0, |data| data.len())
    }

    /// Whether this packet has been accepted and emptied.
    pub fn is_empty(&self) -> bool {
        self.inner.data.is_none()
    }
}

/// Result of submitting an owned packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SendStatus {
    /// Ownership has transferred to the decoder; the packet is now empty.
    Accepted,
    /// Receive pending output, then retry the unchanged packet.
    ReceivePending,
}

/// Incremental output state, distinguishing temporary starvation from terminal EOS.
#[non_exhaustive]
pub enum ReceiveStatus {
    /// One owned picture; it remains valid across more decoding and decoder drop.
    Frame(Frame),
    /// No output on this call. More input may be submitted.
    NeedInput,
    /// Input was explicitly ended and all pending pictures have been returned.
    EndOfStream,
}

/// Returns `true` if the `untracked` feature is enabled.
///
/// When untracked:
/// - DisjointMut overlap tracking is disabled (overlap is not detected)
/// - tile-threaded pixel access is zero-copy instead of copy-in / write-back
/// - frame threading (`max_frame_delay > 1`) is available
///
/// Slice bounds checks stay on. See `docs/UNTRACKED_MODE.md`.
pub const fn is_untracked() -> bool {
    cfg!(feature = "untracked")
}

/// The core's send / get-picture entry points inline very large call chains
/// (`parse_obus` -> frame decode -> reconstruction). Each inlined copy gets its own
/// stack slots, and one thread already needs close to 2 MiB of stack to decode
/// (1.92 MiB on the Argon cover streams) against Rust's 2 MiB default for spawned
/// threads. Routing every call site through one non-inlined function keeps those
/// frames transient instead of accumulating in `Decoder::decode`: adding a second
/// and third inlined call site there once added 150 KB and overflowed the
/// `argon_cover` test thread.
#[inline(never)]
fn core_send(ctx: &Rav1dContext, data: &mut Rav1dData) -> Result<(), Rav1dError> {
    crate::src::lib::rav1d_send_data(ctx, data)
}

/// See [`core_send`].
#[inline(never)]
fn core_get_picture(ctx: &Rav1dContext) -> Result<Rav1dPicture, Rav1dError> {
    let mut pic = Rav1dPicture::default();
    crate::src::lib::rav1d_get_picture(ctx, &mut pic).map(|()| pic)
}

impl Decoder {
    /// Create a new decoder with default settings
    pub fn new() -> Result<Self> {
        Self::with_settings(Settings::default())
    }

    /// Create a decoder with custom settings
    // Not inlined into callers: fat LTO would otherwise absorb this body (and the core
    // decode machinery it reaches) into the caller's stack frame. A caller's frame is not
    // reused while it decodes, and a spawned thread's default 2 MiB stack already has
    // about 1.3 MiB taken by thread-local scratch, so every extra KB counts.
    #[inline(never)]
    pub fn with_settings(settings: Settings) -> Result<Self> {
        #[cfg(feature = "c-ffi")]
        if settings.max_picture_bytes.is_some() {
            return Err(Error::InvalidSettings(
                "native picture storage limits are unavailable with c-ffi",
            )
            .into());
        }
        // Apply CPU feature level mask before decoder init (affects SIMD dispatch)
        crate::src::cpu::rav1d_set_cpu_flags_mask(settings.cpu_level.to_mask());

        let rav1d_settings: Rav1dSettings = settings.into();
        let (ctx, worker_handles) =
            crate::src::lib::rav1d_open(&rav1d_settings).map_err(|_| Error::InitFailed)?;
        Ok(Self {
            ctx,
            worker_handles,
            stop: None,
            last_cancel_reason: None,
            input_ended: false,
            drained: false,
            pending: std::collections::VecDeque::new(),
        })
    }

    /// Set (or clear with `None`) a cooperative cancellation token (issue #412).
    ///
    /// While set, the decode loop polls the token at sbrow boundaries and aborts
    /// the in-flight frame with [`Error::Cancelled`] if it fires — so a server
    /// can bound a slow decode of a crafted-but-legal stream without abandoning
    /// the worker thread. Pass any `Arc<dyn Stop>` (a deadline, a flag, an
    /// `enough::Unstoppable` no-op); `None` (the default) disables checking at zero
    /// cost. The token applies to subsequent `decode` / `get_frame` / `flush`
    /// calls and may be swapped between them.
    ///
    /// Both decode paths honor the token: the single-threaded loop (`threads = 1`,
    /// the default) checks it per sbrow, and tile-threaded workers (`threads > 1`)
    /// check it per task and abort the frame through the same error path the
    /// internal flush uses. Granularity is one superblock row, so a cancel lands
    /// within a few milliseconds even on a large frame, not at the next frame
    /// boundary.
    ///
    /// ```no_run
    /// # use rav1d_safe::Decoder;
    /// # use enough::Unstoppable;
    /// # use std::sync::Arc;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut decoder = Decoder::new()?;
    /// decoder.set_stop(Some(Arc::new(Unstoppable)));
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_stop(&mut self, stop: Option<Arc<dyn Stop>>) {
        let pulse = stop.map(|stop| how_far::SharedPulse::new(how_far::StopOnly::new(stop)));
        self.set_pulse(pulse);
    }

    /// Set (or clear with `None`) a cooperative cancellation/progress pulse.
    ///
    /// The decoder treats the pulse as a leaf phase: it is checked at the same
    /// sbrow/task boundaries as [`set_stop`](Self::set_stop), and it receives
    /// one progress unit for each decoded tile-sbrow plus one for each completed
    /// filter/progress sbrow. Frame totals are revised cumulatively as frames
    /// are discovered, which also covers frame-threaded sequences. Pass a leaf
    /// pulse; a pulse that has already been split into children cannot accept
    /// leaf reports and records `NotALeaf` through its issue channel instead.
    ///
    /// Installing a pulse replaces any token installed with [`set_stop`](Self::set_stop),
    /// and vice versa. Installing a different leaf resets the decoder's cumulative
    /// total planning; use a fresh leaf for an independent stream because leaf
    /// completed counts themselves never decrease. Reinstalling a clone of the
    /// same [`how_far::SharedPulse`] preserves the cumulative denominator, allowing
    /// frame-threaded work already queued for the current stream to finish while
    /// newly discovered frames extend it. A separately-created view of the same
    /// logical phase is treated as a replacement because the decoder cannot prove
    /// that identity; clone the installed `SharedPulse` when intentionally
    /// reinstalling one phase. The caller retains completion ownership of the
    /// phase; this decoder only shares observation/cancellation. Use `None` (the
    /// default) or a default [`how_far::SharedPulse`] to disable the control.
    pub fn set_pulse(&mut self, pulse: Option<how_far::SharedPulse>) {
        self.ctx.set_pulse(pulse.clone());
        self.stop = pulse;
    }

    /// Builder form of [`set_pulse`](Self::set_pulse).
    ///
    /// ```no_run
    /// # use rav1d_safe::Decoder;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let pulse = how_far::SharedPulse::default();
    /// let decoder = Decoder::new()?.with_pulse(pulse);
    /// # drop(decoder);
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_pulse(mut self, pulse: how_far::SharedPulse) -> Self {
        self.set_pulse(Some(pulse));
        self
    }

    /// Share a borrowed pulse as this decoder's cancellation/progress control.
    ///
    /// This is the borrow-taking counterpart of [`set_pulse`](Self::set_pulse).
    /// It succeeds for owned/shareable implementations such as `how-far-along`'s
    /// tracked views and returns [`how_far::PlanError::NotShareable`] for a
    /// scoped pulse that cannot be owned by the decoder. Each successful call
    /// may construct a separately-owned view, so repeated calls are replacement
    /// rather than identity-preserving reinstall even for the same logical phase.
    /// To reinstall one phase while frame-threaded work is queued, clone the
    /// [`how_far::SharedPulse`] originally passed to [`set_pulse`](Self::set_pulse)
    /// and pass that clone to `set_pulse` again.
    pub fn share_pulse(
        &mut self,
        pulse: &dyn how_far::Pulse,
    ) -> std::result::Result<(), how_far::PlanError> {
        self.set_pulse(Some(pulse.share()?));
        Ok(())
    }

    /// Stop reason for the most recent [`Error::Cancelled`] returned by this
    /// decoder, if any.
    ///
    /// Populated strictly from accepted cancellation checks (never from stale
    /// pulse generations discarded after [`set_pulse`](Self::set_pulse) or
    /// [`reset`](Self::reset)), and cleared on successful calls, non-cancel
    /// errors, and [`reset`](Self::reset).
    pub fn last_cancel_reason(&self) -> Option<enough::StopReason> {
        self.last_cancel_reason
    }

    /// If a cancellation token fired during decode (either reported directly as
    /// `ECANCELED`, latched on the context from a one-shot token, or still
    /// signalling stop), returns `Err(Cancelled)` and records its
    /// [`enough::StopReason`]; otherwise clears `last_cancel_reason` and maps
    /// the raw error normally.
    fn classify_decode_error(&mut self, e: Rav1dError) -> whereat::At<Error> {
        let state_reason = self.ctx.take_state_cancel_reason();
        let latched = self.ctx.latched_stop();
        if e == Rav1dError::ECANCELED {
            self.last_cancel_reason = Some(
                state_reason
                    .or(latched)
                    .or_else(|| self.stop.as_ref().and_then(|s| s.check().err()))
                    .unwrap_or(enough::StopReason::Cancelled),
            );
            whereat::at(Error::Cancelled)
        } else if let Some(reason) = latched {
            self.last_cancel_reason = Some(reason);
            whereat::at(Error::Cancelled)
        } else if let Some(Err(reason)) = self.stop.as_ref().map(|s| s.check()) {
            self.last_cancel_reason = Some(reason);
            whereat::at(Error::Cancelled)
        } else {
            self.last_cancel_reason = None;
            whereat::at(Error::from(e))
        }
    }

    /// Submit compressed data without also consuming an output frame.
    ///
    /// On [`SendStatus::ReceivePending`], receive frames and retry this same
    /// packet. On any error the packet is retained, but the stream may have been
    /// partially processed: call [`reset`](Self::reset) before starting again.
    /// Sending an empty/already accepted packet is an error. New input after
    /// [`end_input`](Self::end_input) requires a reset.
    // Not inlined into callers: fat LTO would otherwise absorb this body (and the core
    // decode machinery it reaches) into the caller's stack frame. A caller's frame is not
    // reused while it decodes, and a spawned thread's default 2 MiB stack already has
    // about 1.3 MiB taken by thread-local scratch, so every extra KB counts.
    #[inline(never)]
    pub fn send_packet(&mut self, packet: &mut Packet) -> Result<SendStatus> {
        self.last_cancel_reason = None;
        if self.input_ended {
            return Err(Error::Other(
                "input has ended; reset before submitting a new stream".into(),
            )
            .into());
        }
        if packet.is_empty() {
            return Err(Error::InvalidData.into());
        }
        match core_send(&self.ctx, &mut packet.inner) {
            Ok(()) => Ok(SendStatus::Accepted),
            Err(Rav1dError::EAGAIN) => Ok(SendStatus::ReceivePending),
            Err(e) => Err(self.classify_decode_error(e)),
        }
    }

    /// Declare that no more packets will arrive, without collecting output.
    ///
    /// Repeated calls are harmless. Call [`receive`](Self::receive) until it
    /// returns [`ReceiveStatus::EndOfStream`]. This does not discard references
    /// or reset the decoder, and does not allocate a vector of pending frames.
    pub fn end_input(&mut self) {
        self.input_ended = true;
    }

    /// Receive at most one picture with explicit end-of-stream semantics.
    ///
    /// Before [`end_input`](Self::end_input), no picture means `NeedInput`.
    /// Afterwards, this also waits for frame-threaded pictures before reporting
    /// terminal `EndOfStream`. Errors are never reported as end of stream.
    // Not inlined into callers: fat LTO would otherwise absorb this body (and the core
    // decode machinery it reaches) into the caller's stack frame. A caller's frame is not
    // reused while it decodes, and a spawned thread's default 2 MiB stack already has
    // about 1.3 MiB taken by thread-local scratch, so every extra KB counts.
    #[inline(never)]
    pub fn receive(&mut self) -> Result<ReceiveStatus> {
        self.last_cancel_reason = None;
        if let Some(frame) = self.pending.pop_front() {
            return Ok(ReceiveStatus::Frame(frame));
        }
        if self.drained {
            return Ok(ReceiveStatus::EndOfStream);
        }
        // The first get_picture following send_data enters drain mode. A second
        // poll is required after EAGAIN to wait for delayed frame-thread output.
        let attempts = if self.input_ended { 2 } else { 1 };
        for _ in 0..attempts {
            match core_get_picture(&self.ctx) {
                Ok(pic) => return Ok(ReceiveStatus::Frame(Frame { inner: pic })),
                Err(Rav1dError::EAGAIN) => {}
                Err(e) => return Err(self.classify_decode_error(e)),
            }
        }
        if self.input_ended {
            self.drained = true;
            Ok(ReceiveStatus::EndOfStream)
        } else {
            Ok(ReceiveStatus::NeedInput)
        }
    }

    /// Discard pending input, output and references, ready for a new stream.
    ///
    /// Previously returned frames remain valid. Decoder settings and the stop
    /// token are retained. This is a discard operation, not an output drain.
    pub fn reset(&mut self) {
        crate::src::lib::rav1d_flush(&self.ctx);
        self.pending.clear();
        self.last_cancel_reason = None;
        self.input_ended = false;
        self.drained = false;
    }

    /// Decode AV1 OBU data from a byte slice
    ///
    /// Returns `Ok(None)` if more data is needed (the decoder is waiting for more input).
    /// Returns `Ok(Some(frame))` when a frame is successfully decoded.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use rav1d_safe::Decoder;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut decoder = Decoder::new()?;
    /// let data = b"..."; // AV1 OBU data
    ///
    /// match decoder.decode(data)? {
    ///     Some(frame) => {
    ///         println!("Got frame: {}x{}", frame.width(), frame.height());
    ///     }
    ///     None => {
    ///         println!("Need more data");
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    // Not inlined into callers: fat LTO would otherwise absorb this body (and the core
    // decode machinery it reaches) into the caller's stack frame. A caller's frame is not
    // reused while it decodes, and a spawned thread's default 2 MiB stack already has
    // about 1.3 MiB taken by thread-local scratch, so every extra KB counts.
    #[inline(never)]
    pub fn decode(&mut self, data: &[u8]) -> Result<Option<Frame>> {
        self.last_cancel_reason = None;
        if self.input_ended {
            return Err(Error::Other(
                "input has ended; reset before submitting a new stream".into(),
            )
            .into());
        }
        // Create Rav1dData from slice by copying to a CArc-owned buffer
        let mut rav1d_data = if !data.is_empty() {
            // Allocate and copy in one go: convert to Vec, then Box, then CBox, then CArc
            let owned = data.to_vec().into_boxed_slice();
            let cbox = crate::src::c_box::CBox::from_box(owned);
            let carc = CArc::wrap(cbox).map_err(|_| Error::OutOfMemory)?;
            Rav1dData {
                data: Some(carc),
                m: Default::default(),
            }
        } else {
            Rav1dData {
                data: None,
                m: Default::default(),
            }
        };

        // Send data to decoder. With tile threading (and frame threading off)
        // an in-flight frame may be decoded synchronously here, so a fired stop
        // token can surface on this call — route it through the same classifier
        // so it reports `Cancelled`, not the raw decode error.
        //
        // The decoder refuses new data (EAGAIN) while input from an earlier call is
        // still queued behind a finished picture. That is backpressure, not an error:
        // dropping this packet there silently lost frames from any caller that did
        // not drain `get_frame()` between calls. Take one picture out so the decoder
        // can continue, keep it (in order) for the caller, and retry the same packet.
        loop {
            match core_send(&self.ctx, &mut rav1d_data) {
                Ok(()) => break,
                Err(Rav1dError::EAGAIN) => match core_get_picture(&self.ctx) {
                    Ok(pic) => self.pending.push_back(Frame { inner: pic }),
                    // Queued input was consumed without finishing a picture.
                    Err(Rav1dError::EAGAIN) => {}
                    Err(e) => return Err(self.classify_decode_error(e)),
                },
                Err(e) => return Err(self.classify_decode_error(e)),
            }
        }

        // Try to get a picture
        match core_get_picture(&self.ctx) {
            Ok(pic) => {
                self.pending.push_back(Frame { inner: pic });
                Ok(self.pending.pop_front())
            }
            Err(Rav1dError::EAGAIN) => Ok(self.pending.pop_front()),
            Err(e) => Err(self.classify_decode_error(e)),
        }
    }

    /// Try to get a decoded frame without sending new data.
    ///
    /// After calling [`decode()`](Self::decode), the decoder may have buffered
    /// additional frames (e.g. from a raw OBU stream containing multiple temporal
    /// units). Call this in a loop until it returns `Ok(None)` to drain them.
    pub fn get_frame(&mut self) -> Result<Option<Frame>> {
        match self.receive()? {
            ReceiveStatus::Frame(frame) => Ok(Some(frame)),
            ReceiveStatus::NeedInput | ReceiveStatus::EndOfStream => Ok(None),
        }
    }

    /// Flush the decoder and return all remaining frames
    ///
    /// This should be called after all input data has been fed to the decoder
    /// to retrieve any buffered frames. It is a **drain, then a reset**: every
    /// frame the decoder still owes for data already passed to
    /// [`decode()`](Self::decode) — temporal units not yet parsed from the last
    /// chunk, and frames in flight on frame-threading workers — is returned,
    /// in output order, and only then is the decoder reset so it is ready for
    /// a new stream.
    ///
    /// On an error the decoder is still reset, and the error is returned;
    /// frames drained before it are dropped with it.
    // Not inlined into callers: fat LTO would otherwise absorb this body (and the core
    // decode machinery it reaches) into the caller's stack frame. A caller's frame is not
    // reused while it decodes, and a spawned thread's default 2 MiB stack already has
    // about 1.3 MiB taken by thread-local scratch, so every extra KB counts.
    #[inline(never)]
    pub fn flush(&mut self) -> Result<Vec<Frame>> {
        // Drain BEFORE `rav1d_flush`. That function has dav1d's `dav1d_flush`
        // reset semantics: it discards pending input (`state.in_0`), the
        // ready-but-unreturned output picture (`state.out`) and, under frame
        // threading, every `out_delayed` frame still in flight. Calling it
        // first turned "flush" into "throw away whatever decode() had not
        // returned yet" — with `threads >= 2` and `max_frame_delay != 1` the
        // common `decode(); flush()` pump then lost its last frame(s) depending
        // on scheduling (#423). `rav1d_get_picture` with no new input is the
        // drain protocol: it parses any remaining temporal units, waits for
        // in-flight frames (and fails, rather than wedging, if a worker
        // panicked), and returns `EAGAIN` once nothing is left.
        let mut frames = Vec::new();
        self.end_input();
        let drained = loop {
            match self.receive() {
                Ok(ReceiveStatus::Frame(frame)) => frames.push(frame),
                Ok(ReceiveStatus::EndOfStream) => break Ok(()),
                Ok(ReceiveStatus::NeedInput) => unreachable!("input has ended"),
                Err(e) => break Err(e),
            }
        };

        let cancel_reason = if drained.is_err() {
            self.last_cancel_reason
        } else {
            None
        };

        // Now reset, so the next decode() starts a fresh stream.
        self.reset();
        self.last_cancel_reason = cancel_reason;

        drained?;
        Ok(frames)
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // Signal worker threads to exit
        self.ctx.tell_worker_threads_to_die();

        // Join all worker threads synchronously
        // This is safe because:
        // 1. We're on the main thread (Decoder is not Send)
        // 2. Workers have been signaled to exit via tell_worker_threads_to_die
        // 3. We own the JoinHandles, not the workers themselves
        for handle in self.worker_handles.drain(..) {
            match handle.join() {
                Ok(()) => {}
                Err(e) => {
                    eprintln!("rav1d worker thread panicked during shutdown: {:?}", e);
                }
            }
        }

        // Now drop the Arc<Rav1dContext>
        // Workers have exited, so we're likely the last Arc holder
    }
}

/// A decoded AV1 frame with zero-copy access to pixel data
///
/// Frames are cheap to clone (they use `Arc` internally).
/// Multiple `Frame` instances can safely reference the same decoded data.
#[derive(Clone)]
pub struct Frame {
    inner: Rav1dPicture,
}

impl Frame {
    /// Diagnostic output header census, absent from normal builds.
    #[cfg(feature = "__probe_tasktime")]
    pub fn probe_geometry(&self) -> (u8, u8, u8, u8) {
        let h = &self.inner.frame_hdr.as_ref().expect("frame header").rav1d;
        (
            h.tiling.cols,
            h.tiling.rows,
            h.frame_type as u8,
            h.show_existing_frame,
        )
    }

    /// Frame width in pixels
    pub fn width(&self) -> u32 {
        self.inner.p.w as u32
    }

    /// Frame height in pixels
    pub fn height(&self) -> u32 {
        self.inner.p.h as u32
    }

    /// Bit depth (8, 10, or 12)
    pub fn bit_depth(&self) -> u8 {
        self.inner.p.bpc
    }

    /// Whether this presentation shows a previously decoded reference picture.
    /// Its pixel allocation and coded-frame header belong to that older picture;
    /// timestamp, duration and input offset belong to this presentation instead.
    pub fn is_show_existing(&self) -> bool {
        self.inner.show_existing_frame
    }

    /// Whether this output is a newly coded, visible AV1 key frame.
    ///
    /// A show-existing presentation of an older key frame returns false. Hidden
    /// key frames returned by `output_invisible_frames` also return false. This
    /// describes picture provenance, not a complete container seek guarantee:
    /// random access still needs the applicable sequence header, packet boundary
    /// and any container initialization data.
    pub fn is_keyframe(&self) -> bool {
        let header = &self
            .inner
            .frame_hdr
            .as_ref()
            .expect("missing frame_hdr")
            .rav1d;
        !self.is_show_existing()
            && header.show_frame != 0
            && header.frame_type == crate::include::dav1d::headers::Rav1dFrameType::Key
    }

    /// Pixel layout (chroma subsampling)
    pub fn pixel_layout(&self) -> PixelLayout {
        self.inner.p.layout.into()
    }

    /// Access pixel data according to bit depth
    ///
    /// Returns an enum that dispatches to either 8-bit or 16-bit plane access.
    pub fn planes(&self) -> Planes<'_> {
        match self.bit_depth() {
            8 => Planes::Depth8(Planes8 { frame: self }),
            10 | 12 => Planes::Depth16(Planes16 { frame: self }),
            _ => unreachable!("invalid bit depth: {}", self.bit_depth()),
        }
    }

    /// Color metadata
    pub fn color_info(&self) -> ColorInfo {
        let seq_hdr = self.inner.seq_hdr.as_ref().expect("missing seq_hdr");
        ColorInfo {
            primaries: seq_hdr.rav1d.pri.into(),
            transfer_characteristics: seq_hdr.rav1d.trc.into(),
            matrix_coefficients: seq_hdr.rav1d.mtrx.into(),
            color_range: if seq_hdr.rav1d.color_range != 0 {
                ColorRange::Full
            } else {
                ColorRange::Limited
            },
        }
    }

    /// Bitstream color codes without collapsing reserved or unrecognized values.
    ///
    /// These are claims from the AV1 sequence header, not resolved container/ICC
    /// color metadata. Chroma position is meaningful only for subsampled chroma;
    /// AV1 value 0 means unknown, not a promise of centered siting.
    pub fn raw_color_info(&self) -> RawColorInfo {
        let header = &self.inner.seq_hdr.as_ref().expect("missing seq_hdr").rav1d;
        RawColorInfo {
            primaries: header.pri.0,
            transfer_characteristics: header.trc.0,
            matrix_coefficients: header.mtrx.0,
            full_range: header.color_range != 0,
            chroma_sample_position: header.chr as u8,
        }
    }

    /// Intended render dimensions from the coded frame header.
    /// This is metadata; the returned pixel planes are not resized to it.
    pub fn render_size(&self) -> (u32, u32) {
        let header = &self
            .inner
            .frame_hdr
            .as_ref()
            .expect("missing frame_hdr")
            .rav1d;
        (
            header.size.render_width as u32,
            header.size.render_height as u32,
        )
    }

    /// HDR content light level metadata, if present
    pub fn content_light(&self) -> Option<ContentLightLevel> {
        self.inner
            .content_light
            .as_ref()
            .map(|arc| ContentLightLevel {
                max_content_light_level: arc.max_content_light_level,
                max_frame_average_light_level: arc.max_frame_average_light_level,
            })
    }

    /// HDR mastering display metadata, if present
    pub fn mastering_display(&self) -> Option<MasteringDisplay> {
        self.inner
            .mastering_display
            .as_ref()
            .map(|arc| MasteringDisplay {
                primaries: arc.primaries,
                white_point: arc.white_point,
                max_luminance: arc.max_luminance,
                min_luminance: arc.min_luminance,
            })
    }

    /// Timestamp from input data (arbitrary units)
    pub fn timestamp(&self) -> i64 {
        self.inner.m.timestamp
    }

    /// Duration from input data (arbitrary units)
    pub fn duration(&self) -> i64 {
        self.inner.m.duration
    }

    /// Byte offset attached to the input packet, or -1 when not supplied.
    /// For a show-existing-frame presentation this identifies the presentation
    /// packet, not the earlier packet that originally coded its pixels.
    pub fn input_offset(&self) -> i64 {
        self.inner.m.offset
    }

    /// Opaque context from the packet responsible for this presentation.
    ///
    /// Use `downcast_ref` to recover the adapter's type. Frame clones share the
    /// same context; clone the frame or the recovered value to retain it. Existing
    /// frames keep their context when the decoder resets or drops. This is
    /// separate from metadata parsed from the AV1 bitstream.
    pub fn context(&self) -> Option<&(dyn core::any::Any + Send + Sync)> {
        self.inner
            .m
            .context
            .as_deref()
            .map(|value| value as &(dyn core::any::Any + Send + Sync))
    }
}

/// Raw AV1 color signaling, including codes unknown to this crate version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RawColorInfo {
    pub primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub full_range: bool,
    /// AV1 chroma_sample_position: 0 unknown, 1 vertical, 2 colocated, 3 reserved.
    pub chroma_sample_position: u8,
}

/// Pixel layout (chroma subsampling)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelLayout {
    /// 4:0:0 (grayscale, no chroma)
    I400,
    /// 4:2:0 (most common, half-resolution chroma horizontally and vertically)
    I420,
    /// 4:2:2 (half horizontal chroma resolution)
    I422,
    /// 4:4:4 (full resolution chroma)
    I444,
}

impl From<Rav1dPixelLayout> for PixelLayout {
    fn from(layout: Rav1dPixelLayout) -> Self {
        match layout {
            Rav1dPixelLayout::I400 => Self::I400,
            Rav1dPixelLayout::I420 => Self::I420,
            Rav1dPixelLayout::I422 => Self::I422,
            Rav1dPixelLayout::I444 => Self::I444,
        }
    }
}

/// Zero-copy access to pixel planes
///
/// Dispatches on bit depth for type safety.
pub enum Planes<'a> {
    Depth8(Planes8<'a>),
    Depth16(Planes16<'a>),
}

/// 8-bit pixel plane accessor
pub struct Planes8<'a> {
    frame: &'a Frame,
}

impl<'a> Planes8<'a> {
    /// Y (luma) plane as a 2D strided view
    pub fn y(&self) -> PlaneView8<'a> {
        let data = self
            .frame
            .inner
            .data
            .as_ref()
            .expect("missing picture data");
        let guard = data.data[0].slice::<BitDepth8, _>(..);

        let stride = self.frame.inner.stride[0] as usize;
        let buffer_height = guard.len().checked_div(stride).unwrap_or(0);
        // Use frame's reported height, capped at buffer capacity
        let height = (self.frame.height() as usize).min(buffer_height);

        PlaneView8 {
            guard,
            stride,
            width: self.frame.width() as usize,
            height,
        }
    }

    /// U (chroma) plane, if present (None for grayscale)
    pub fn u(&self) -> Option<PlaneView8<'a>> {
        if self.frame.pixel_layout() == PixelLayout::I400 {
            return None;
        }

        let (w, h) = self.chroma_dimensions();
        let data = self
            .frame
            .inner
            .data
            .as_ref()
            .expect("missing picture data");
        let guard = data.data[1].slice::<BitDepth8, _>(..);

        let stride = self.frame.inner.stride[1] as usize;
        let buffer_height = guard.len().checked_div(stride).unwrap_or(0);
        let height = h.min(buffer_height);

        Some(PlaneView8 {
            guard,
            stride,
            width: w,
            height,
        })
    }

    /// V (chroma) plane, if present (None for grayscale)
    pub fn v(&self) -> Option<PlaneView8<'a>> {
        if self.frame.pixel_layout() == PixelLayout::I400 {
            return None;
        }

        let (w, h) = self.chroma_dimensions();
        let data = self
            .frame
            .inner
            .data
            .as_ref()
            .expect("missing picture data");
        let guard = data.data[2].slice::<BitDepth8, _>(..);

        let stride = self.frame.inner.stride[1] as usize;
        let buffer_height = guard.len().checked_div(stride).unwrap_or(0);
        let height = h.min(buffer_height);

        Some(PlaneView8 {
            guard,
            stride,
            width: w,
            height,
        })
    }

    fn chroma_dimensions(&self) -> (usize, usize) {
        let w = self.frame.width() as usize;
        let h = self.frame.height() as usize;
        match self.frame.pixel_layout() {
            PixelLayout::I420 => (w.div_ceil(2), h.div_ceil(2)),
            PixelLayout::I422 => (w.div_ceil(2), h),
            PixelLayout::I444 => (w, h),
            PixelLayout::I400 => (0, 0),
        }
    }
}

/// 10/12-bit pixel plane accessor
pub struct Planes16<'a> {
    frame: &'a Frame,
}

impl<'a> Planes16<'a> {
    /// Y (luma) plane as a 2D strided view
    pub fn y(&self) -> PlaneView16<'a> {
        let data = self
            .frame
            .inner
            .data
            .as_ref()
            .expect("missing picture data");
        let guard = data.data[0].slice::<BitDepth16, _>(..);

        // stride[0] is in bytes; divide by 2 for u16 element stride
        let stride = self.frame.inner.stride[0] as usize / 2;
        let buffer_height = guard.len().checked_div(stride).unwrap_or(0);
        let height = (self.frame.height() as usize).min(buffer_height);

        PlaneView16 {
            guard,
            stride,
            width: self.frame.width() as usize,
            height,
        }
    }

    /// U (chroma) plane, if present
    pub fn u(&self) -> Option<PlaneView16<'a>> {
        if self.frame.pixel_layout() == PixelLayout::I400 {
            return None;
        }

        let (w, h) = self.chroma_dimensions();
        let data = self
            .frame
            .inner
            .data
            .as_ref()
            .expect("missing picture data");
        let guard = data.data[1].slice::<BitDepth16, _>(..);

        // stride[1] is in bytes; divide by 2 for u16 element stride
        let stride = self.frame.inner.stride[1] as usize / 2;
        let buffer_height = guard.len().checked_div(stride).unwrap_or(0);
        let height = h.min(buffer_height);

        Some(PlaneView16 {
            guard,
            stride,
            width: w,
            height,
        })
    }

    /// V (chroma) plane, if present
    pub fn v(&self) -> Option<PlaneView16<'a>> {
        if self.frame.pixel_layout() == PixelLayout::I400 {
            return None;
        }

        let (w, h) = self.chroma_dimensions();
        let data = self
            .frame
            .inner
            .data
            .as_ref()
            .expect("missing picture data");
        let guard = data.data[2].slice::<BitDepth16, _>(..);

        // stride[1] is in bytes; divide by 2 for u16 element stride
        let stride = self.frame.inner.stride[1] as usize / 2;
        let buffer_height = guard.len().checked_div(stride).unwrap_or(0);
        let height = h.min(buffer_height);

        Some(PlaneView16 {
            guard,
            stride,
            width: w,
            height,
        })
    }

    fn chroma_dimensions(&self) -> (usize, usize) {
        let w = self.frame.width() as usize;
        let h = self.frame.height() as usize;
        match self.frame.pixel_layout() {
            PixelLayout::I420 => (w.div_ceil(2), h.div_ceil(2)),
            PixelLayout::I422 => (w.div_ceil(2), h),
            PixelLayout::I444 => (w, h),
            PixelLayout::I400 => (0, 0),
        }
    }
}

/// Zero-copy view of an 8-bit plane
///
/// Provides row-based and pixel-based access to decoded data.
pub struct PlaneView8<'a> {
    guard: DisjointImmutGuard<'a, Rav1dPictureDataComponentInner, [u8]>,
    stride: usize,
    width: usize,
    height: usize,
}

impl<'a> PlaneView8<'a> {
    /// Get a row by index (0-based)
    ///
    /// # Panics
    ///
    /// Panics if `y >= height`.
    pub fn row(&self, y: usize) -> &[u8] {
        assert!(
            y < self.height,
            "row index {} out of bounds (height: {})",
            y,
            self.height
        );
        let start = y * self.stride;
        &self.guard[start..start + self.width]
    }

    /// Get a single pixel value
    ///
    /// # Panics
    ///
    /// Panics if coordinates are out of bounds.
    pub fn pixel(&self, x: usize, y: usize) -> u8 {
        assert!(
            x < self.width && y < self.height,
            "pixel coordinates ({}, {}) out of bounds ({}x{})",
            x,
            y,
            self.width,
            self.height
        );
        self.guard[y * self.stride + x]
    }

    /// Iterate over rows
    pub fn rows(&'a self) -> impl Iterator<Item = &'a [u8]> + 'a {
        (0..self.height).map(move |y| self.row(y))
    }

    /// Raw slice (includes padding, use stride for 2D indexing)
    pub fn as_slice(&self) -> &[u8] {
        self.guard.deref()
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn stride(&self) -> usize {
        self.stride
    }
}

/// Zero-copy view of a 10/12-bit plane
pub struct PlaneView16<'a> {
    guard: DisjointImmutGuard<'a, Rav1dPictureDataComponentInner, [u16]>,
    stride: usize,
    width: usize,
    height: usize,
}

impl<'a> PlaneView16<'a> {
    /// Get a row by index (0-based)
    ///
    /// # Panics
    ///
    /// Panics if `y >= height`.
    pub fn row(&self, y: usize) -> &[u16] {
        assert!(
            y < self.height,
            "row index {} out of bounds (height: {})",
            y,
            self.height
        );
        let start = y * self.stride;
        &self.guard[start..start + self.width]
    }

    /// Get a single pixel value
    ///
    /// # Panics
    ///
    /// Panics if coordinates are out of bounds.
    pub fn pixel(&self, x: usize, y: usize) -> u16 {
        assert!(
            x < self.width && y < self.height,
            "pixel coordinates ({}, {}) out of bounds ({}x{})",
            x,
            y,
            self.width,
            self.height
        );
        self.guard[y * self.stride + x]
    }

    /// Iterate over rows
    pub fn rows(&'a self) -> impl Iterator<Item = &'a [u16]> + 'a {
        (0..self.height).map(move |y| self.row(y))
    }

    /// Raw slice (includes padding, use stride for 2D indexing)
    pub fn as_slice(&self) -> &[u16] {
        self.guard.deref()
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn stride(&self) -> usize {
        self.stride
    }
}

/// Color information
#[derive(Clone, Copy, Debug)]
pub struct ColorInfo {
    pub primaries: ColorPrimaries,
    pub transfer_characteristics: TransferCharacteristics,
    pub matrix_coefficients: MatrixCoefficients,
    pub color_range: ColorRange,
}

/// Color primaries (CIE 1931 xy chromaticity coordinates)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ColorPrimaries {
    Unknown = 0,
    BT709 = 1,
    Unspecified = 2,
    BT470M = 4,
    BT470BG = 5,
    BT601 = 6,
    SMPTE240 = 7,
    Film = 8,
    BT2020 = 9,
    XYZ = 10,
    SMPTE431 = 11,
    SMPTE432 = 12,
    EBU3213 = 22,
}

impl From<Rav1dColorPrimaries> for ColorPrimaries {
    fn from(pri: Rav1dColorPrimaries) -> Self {
        match pri.0 {
            1 => Self::BT709,
            4 => Self::BT470M,
            5 => Self::BT470BG,
            6 => Self::BT601,
            7 => Self::SMPTE240,
            8 => Self::Film,
            9 => Self::BT2020,
            10 => Self::XYZ,
            11 => Self::SMPTE431,
            12 => Self::SMPTE432,
            22 => Self::EBU3213,
            _ => Self::Unspecified,
        }
    }
}

/// Transfer characteristics (EOTF / gamma curve)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TransferCharacteristics {
    Reserved = 0,
    BT709 = 1,
    Unspecified = 2,
    BT470M = 4,
    BT470BG = 5,
    BT601 = 6,
    SMPTE240 = 7,
    Linear = 8,
    Log100 = 9,
    Log100Sqrt10 = 10,
    IEC61966 = 11,
    BT1361 = 12,
    SRGB = 13,
    BT2020_10bit = 14,
    BT2020_12bit = 15,
    /// SMPTE 2084 - Perceptual Quantizer for HDR10
    SMPTE2084 = 16,
    SMPTE428 = 17,
    /// Hybrid Log-Gamma for HLG HDR
    HLG = 18,
}

impl From<Rav1dTransferCharacteristics> for TransferCharacteristics {
    fn from(trc: Rav1dTransferCharacteristics) -> Self {
        match trc.0 {
            1 => Self::BT709,
            4 => Self::BT470M,
            5 => Self::BT470BG,
            6 => Self::BT601,
            7 => Self::SMPTE240,
            8 => Self::Linear,
            9 => Self::Log100,
            10 => Self::Log100Sqrt10,
            11 => Self::IEC61966,
            12 => Self::BT1361,
            13 => Self::SRGB,
            14 => Self::BT2020_10bit,
            15 => Self::BT2020_12bit,
            16 => Self::SMPTE2084,
            17 => Self::SMPTE428,
            18 => Self::HLG,
            _ => Self::Unspecified,
        }
    }
}

/// Matrix coefficients (YUV to RGB conversion)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MatrixCoefficients {
    Identity = 0,
    BT709 = 1,
    Unspecified = 2,
    Reserved = 3,
    FCC = 4,
    BT470BG = 5,
    BT601 = 6,
    SMPTE240 = 7,
    YCgCo = 8,
    BT2020NCL = 9,
    BT2020CL = 10,
    SMPTE2085 = 11,
    ChromaDerivedNCL = 12,
    ChromaDerivedCL = 13,
    ICtCp = 14,
}

impl From<Rav1dMatrixCoefficients> for MatrixCoefficients {
    fn from(mtrx: Rav1dMatrixCoefficients) -> Self {
        match mtrx.0 {
            0 => Self::Identity,
            1 => Self::BT709,
            4 => Self::FCC,
            5 => Self::BT470BG,
            6 => Self::BT601,
            7 => Self::SMPTE240,
            8 => Self::YCgCo,
            9 => Self::BT2020NCL,
            10 => Self::BT2020CL,
            11 => Self::SMPTE2085,
            12 => Self::ChromaDerivedNCL,
            13 => Self::ChromaDerivedCL,
            14 => Self::ICtCp,
            _ => Self::Unspecified,
        }
    }
}

/// Color range
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorRange {
    /// Limited/studio range (Y: 16-235, UV: 16-240 for 8-bit)
    Limited,
    /// Full range (0-255 for 8-bit, 0-1023 for 10-bit, 0-4095 for 12-bit)
    Full,
}

/// HDR content light level (SMPTE 2086 / CTA-861.3)
#[derive(Clone, Copy, Debug)]
pub struct ContentLightLevel {
    /// Maximum content light level in cd/m² (nits)
    pub max_content_light_level: u16,
    /// Maximum frame-average light level in cd/m² (nits)
    pub max_frame_average_light_level: u16,
}

/// HDR mastering display color volume carried by AV1.
///
/// Fields retain the AV1 metadata OBU's unsigned fixed-point representation.
/// Its units differ from the integer representation used by some other codecs
/// and containers. Use the accessors to obtain physical values.
#[derive(Clone, Copy, Debug)]
pub struct MasteringDisplay {
    /// RGB primaries in unsigned 0.16 fixed point \[R\], \[G\], \[B\].
    /// Each is [x, y] chromaticity coordinate
    pub primaries: [[u16; 2]; 3],
    /// White point [x, y] in unsigned 0.16 fixed point.
    pub white_point: [u16; 2],
    /// Maximum luminance in unsigned 24.8 fixed point, in cd/m².
    pub max_luminance: u32,
    /// Minimum luminance in unsigned 18.14 fixed point, in cd/m².
    pub min_luminance: u32,
}

impl MasteringDisplay {
    /// Get max luminance in nits (cd/m²)
    pub fn max_luminance_nits(&self) -> f64 {
        self.max_luminance as f64 / 256.0
    }

    /// Get min luminance in nits (cd/m²)
    pub fn min_luminance_nits(&self) -> f64 {
        self.min_luminance as f64 / 16384.0
    }

    /// Get primary chromaticity as normalized floats [0.0, 1.0]
    ///
    /// `index` should be 0 (red), 1 (green), or 2 (blue).
    pub fn primary_chromaticity(&self, index: usize) -> [f64; 2] {
        assert!(index < 3, "primary index must be 0-2");
        [
            self.primaries[index][0] as f64 / 65536.0,
            self.primaries[index][1] as f64 / 65536.0,
        ]
    }

    /// Get white point as normalized floats [0.0, 1.0]
    pub fn white_point_chromaticity(&self) -> [f64; 2] {
        [
            self.white_point[0] as f64 / 65536.0,
            self.white_point[1] as f64 / 65536.0,
        ]
    }
}

/// Returns a comma-delimited string of enabled compile-time feature flags.
///
/// Useful for runtime verification of which safety level and capabilities
/// were compiled in.
///
/// ```
/// let features = rav1d_safe::enabled_features();
/// assert!(features.contains("bitdepth_8"));
/// ```
pub fn enabled_features() -> String {
    let mut features = Vec::new();

    if cfg!(feature = "asm") {
        features.push("asm");
    }
    if cfg!(feature = "partial_asm") {
        features.push("partial_asm");
    }
    if cfg!(feature = "c-ffi") {
        features.push("c-ffi");
    }
    if cfg!(feature = "untracked") {
        features.push("untracked");
    }
    if cfg!(feature = "bitdepth_8") {
        features.push("bitdepth_8");
    }
    if cfg!(feature = "bitdepth_16") {
        features.push("bitdepth_16");
    }

    // Safety level summary
    if cfg!(feature = "asm") {
        features.push("safety:asm");
    } else if cfg!(feature = "partial_asm") {
        features.push("safety:partial-asm");
    } else if cfg!(feature = "c-ffi") {
        features.push("safety:c-ffi");
    } else if cfg!(feature = "untracked") {
        features.push("safety:untracked");
    } else {
        features.push("safety:forbid-unsafe");
    }

    features.join(", ")
}

// The automatic frame delay; runs in both the tracked and untracked builds.
#[cfg(test)]
#[path = "managed/frame_delay_tests.rs"]
mod frame_delay_tests;

// Asserts the compact-copy policy, which `untracked` replaces with zero-copy guards.
#[cfg(all(test, not(feature = "untracked")))]
#[path = "managed/frame_tile_tests.rs"]
mod frame_tile_tests;

#[cfg(all(test, not(feature = "c-ffi")))]
#[path = "managed/picture_budget_tests.rs"]
mod picture_budget_tests;
