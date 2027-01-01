use crate::include::common::bitdepth::BPC;
use crate::include::common::bitdepth::BitDepth;
use crate::include::common::bitdepth::BitDepth8;
use crate::include::common::bitdepth::BitDepth16;
use crate::include::dav1d::common::Rav1dDataProps;
use crate::include::dav1d::data::Rav1dData;
use crate::include::dav1d::dav1d::Rav1dDecodeFrameType;
use crate::include::dav1d::dav1d::Rav1dEventFlags;
use crate::include::dav1d::dav1d::Rav1dInloopFilterType;
use crate::include::dav1d::headers::DRav1d;
use crate::include::dav1d::headers::Dav1dFrameHeader;
use crate::include::dav1d::headers::Dav1dSequenceHeader;
use crate::include::dav1d::headers::Rav1dContentLightLevel;
use crate::include::dav1d::headers::Rav1dFrameHeader;
use crate::include::dav1d::headers::Rav1dITUTT35;
use crate::include::dav1d::headers::Rav1dMasteringDisplay;
use crate::include::dav1d::headers::Rav1dSequenceHeader;
use crate::include::dav1d::headers::Rav1dWarpedMotionParams;
use crate::include::dav1d::picture::Rav1dPicAllocator;
use crate::include::dav1d::picture::Rav1dPicture;
use crate::src::align::Align16;
use crate::src::align::AlignedVec64;
use crate::src::align::ArrayDefault;
use crate::src::cdef::Rav1dCdefDSPContext;
use crate::src::cdf::CdfContext;
use crate::src::cdf::CdfThreadContext;
use crate::src::cpu::CpuFlags;
use crate::src::cpu::rav1d_get_cpu_flags;
use crate::src::disjoint_mut::DisjointImmutGuard;
use crate::src::disjoint_mut::DisjointMut;
use crate::src::disjoint_mut::DisjointMutArcSlice;
use crate::src::disjoint_mut::DisjointMutGuard;
use crate::src::env::BlockContext;
use crate::src::error::Rav1dError;
use crate::src::filmgrain::GRAIN_HEIGHT;
use crate::src::filmgrain::GRAIN_WIDTH;
use crate::src::filmgrain::Rav1dFilmGrainDSPContext;
use crate::src::ipred::Rav1dIntraPredDSPContext;
use crate::src::itx::Rav1dInvTxfmDSPContext;
use crate::src::levels::Av1Block;
use crate::src::levels::Filter2d;
use crate::src::levels::SegmentId;
use crate::src::levels::TxfmType;
use crate::src::levels::WHT_WHT;
use crate::src::lf_mask::Av1Filter;
use crate::src::lf_mask::Av1FilterLUT;
use crate::src::lf_mask::Av1Restoration;
use crate::src::lf_mask::Av1RestorationUnit;
use crate::src::log::Rav1dLogger;
use crate::src::loopfilter::Rav1dLoopFilterDSPContext;
use crate::src::looprestoration::Rav1dLoopRestorationDSPContext;
use crate::src::lr_apply::LrRestorePlanes;
use crate::src::managed::Strictness;
use crate::src::mc::Rav1dMCDSPContext;
use crate::src::mem::MemPool;
use crate::src::msac::MsacContext;
use crate::src::msac::Rav1dMsacDSPContext;
use crate::src::pal::Rav1dPalDSPContext;
use crate::src::picture::PictureFlags;
use crate::src::picture::Rav1dThreadPicture;
use crate::src::recon::BackupIpredEdgeFn;
use crate::src::recon::CopyPalBlockFn;
use crate::src::recon::FilterSbrowFn;
use crate::src::recon::ReadCoefBlocksFn;
use crate::src::recon::ReadPalPlaneFn;
use crate::src::recon::ReadPalUVFn;
use crate::src::recon::ReconBInterFn;
use crate::src::recon::ReconBIntraFn;
use crate::src::recon::rav1d_backup_ipred_edge;
use crate::src::recon::rav1d_copy_pal_block_uv;
use crate::src::recon::rav1d_copy_pal_block_y;
use crate::src::recon::rav1d_filter_sbrow;
use crate::src::recon::rav1d_filter_sbrow_cdef;
use crate::src::recon::rav1d_filter_sbrow_deblock_cols;
use crate::src::recon::rav1d_filter_sbrow_deblock_rows;
use crate::src::recon::rav1d_filter_sbrow_lr;
use crate::src::recon::rav1d_filter_sbrow_resize;
use crate::src::recon::rav1d_read_coef_blocks;
use crate::src::recon::rav1d_read_pal_plane;
use crate::src::recon::rav1d_read_pal_uv;
use crate::src::recon::rav1d_recon_b_inter;
use crate::src::recon::rav1d_recon_b_intra;
use crate::src::refmvs::Rav1dRefmvsDSPContext;
use crate::src::refmvs::RefMvsFrame;
use crate::src::refmvs::RefMvsTemporalBlock;
use crate::src::refmvs::RefmvsTile;
use crate::src::relaxed_atomic::Atom;
use crate::src::relaxed_atomic::Atomic;
use crate::src::relaxed_atomic::RelaxedAtomic;
use crate::src::thread_task::Rav1dTaskIndex;
use crate::src::thread_task::Rav1dTasks;
#[allow(non_camel_case_types)]
type ptrdiff_t = isize;
use crate::src::plain::mut_from_prefix;
use crate::src::plain::ref_from_prefix;
use crate::src::sync::Condvar;
use crate::src::sync::Mutex;
use crate::src::sync::RwLock;
use crate::src::sync::RwLockReadGuard;
use bytemuck::Pod;
use bytemuck::Zeroable;
use std::ffi::c_int;
use std::ffi::c_uint;
use std::mem;
use std::ops::Deref;
use std::ops::DerefMut;
use std::ops::Range;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicI32;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering;

#[derive(Default)]
pub struct Rav1dDSPContext {
    pub pal: Rav1dPalDSPContext,
    pub refmvs: Rav1dRefmvsDSPContext,
    pub msac: Rav1dMsacDSPContext,
}

impl Rav1dDSPContext {
    pub const fn default() -> Self {
        Self {
            pal: Rav1dPalDSPContext::default(),
            refmvs: Rav1dRefmvsDSPContext::default(),
            msac: Rav1dMsacDSPContext::default(),
        }
    }

    pub const fn new(flags: CpuFlags) -> Self {
        Self {
            pal: Rav1dPalDSPContext::new(flags),
            refmvs: Rav1dRefmvsDSPContext::new(flags),
            msac: Rav1dMsacDSPContext::new(flags),
        }
    }

    pub fn get() -> &'static Self {
        static DSP: OnceLock<Rav1dDSPContext> = OnceLock::new();
        DSP.get_or_init(|| {
            let flags = rav1d_get_cpu_flags();
            Self::new(flags)
        })
    }
}

impl Default for &'static Rav1dDSPContext {
    fn default() -> Self {
        Rav1dDSPContext::get()
    }
}

pub(crate) struct Rav1dBitDepthDSPContext {
    pub fg: Rav1dFilmGrainDSPContext,
    pub ipred: Rav1dIntraPredDSPContext,
    pub mc: Rav1dMCDSPContext,
    pub itx: Rav1dInvTxfmDSPContext,
    pub lf: Rav1dLoopFilterDSPContext,
    pub cdef: Rav1dCdefDSPContext,
    pub lr: Rav1dLoopRestorationDSPContext,
}

impl Rav1dBitDepthDSPContext {
    pub const fn _default<BD: BitDepth>() -> Self {
        Self {
            fg: Rav1dFilmGrainDSPContext::default::<BD>(),
            ipred: Rav1dIntraPredDSPContext::default::<BD>(),
            mc: Rav1dMCDSPContext::default::<BD>(),
            itx: Rav1dInvTxfmDSPContext::default::<BD>(),
            lf: Rav1dLoopFilterDSPContext::default::<BD>(),
            cdef: Rav1dCdefDSPContext::default::<BD>(),
            lr: Rav1dLoopRestorationDSPContext::default::<BD>(),
        }
    }

    pub const fn new<BD: BitDepth>(flags: CpuFlags, bpc: u8) -> Self {
        Self {
            fg: Rav1dFilmGrainDSPContext::new::<BD>(flags),
            ipred: Rav1dIntraPredDSPContext::new::<BD>(flags),
            mc: Rav1dMCDSPContext::new::<BD>(flags),
            itx: Rav1dInvTxfmDSPContext::new::<BD>(flags, bpc),
            lf: Rav1dLoopFilterDSPContext::new::<BD>(flags),
            cdef: Rav1dCdefDSPContext::new::<BD>(flags),
            lr: Rav1dLoopRestorationDSPContext::new::<BD>(flags, bpc),
        }
    }

    pub fn get(bpc: u8) -> Option<&'static Self> {
        static BPC8: OnceLock<Rav1dBitDepthDSPContext> = OnceLock::new();
        static BPC10: OnceLock<Rav1dBitDepthDSPContext> = OnceLock::new();
        static BPC12: OnceLock<Rav1dBitDepthDSPContext> = OnceLock::new();
        Some(match bpc {
            8 => BPC8.get_or_init(|| {
                let flags = rav1d_get_cpu_flags();
                Self::new::<BitDepth8>(flags, bpc)
            }),
            10 => BPC10.get_or_init(|| {
                let flags = rav1d_get_cpu_flags();
                Self::new::<BitDepth16>(flags, bpc)
            }),
            12 => BPC12.get_or_init(|| {
                let flags = rav1d_get_cpu_flags();
                Self::new::<BitDepth16>(flags, bpc)
            }),
            _ => return None,
        })
    }
}

impl Default for &'static Rav1dBitDepthDSPContext {
    fn default() -> Self {
        // Just need to choose one for default initialization, not an actual default,
        // but it doesn't hurt to initialize this slightly early.
        Rav1dBitDepthDSPContext::get(8).unwrap()
    }
}

#[derive(Clone, Default)]
pub(crate) struct Rav1dTileGroupHeader {
    pub start: c_int,
    pub end: c_int,
}

#[derive(Clone, Default)]
pub(crate) struct Rav1dTileGroup {
    pub data: Rav1dData,
    pub hdr: Rav1dTileGroupHeader,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
#[cfg_attr(target_family = "wasm", allow(dead_code))] // worker-only variants are dead on wasm
pub enum TaskType {
    #[default]
    Init = 0,
    InitCdf = 1,
    TileEntropy = 2,
    EntropyProgress = 3,
    TileReconstruction = 4,
    DeblockCols = 5,
    DeblockRows = 6,
    Cdef = 7,
    SuperResolution = 8,
    LoopRestoration = 9,
    ReconstructionProgress = 10,
    FgPrep = 11,
    FgApply = 12,
}

#[derive(Default)]
#[repr(C)]
pub(crate) struct Rav1dContextFrameThread {
    pub out_delayed: Box<[Rav1dThreadPicture]>,
    pub next: c_uint,
}

pub type GrainLut<Entry> = [[Entry; GRAIN_WIDTH]; GRAIN_HEIGHT + 1];

/// Leading + trailing 64-byte padding around the 3 film-grain scaling LUTs (`[Y, U, V]`).
///
/// The x86 AVX2 `fgy_32x32xn` and `fguv_32x32xn` assembly kernels (8bpc and 16bpc)
/// gather 1-byte entries with 4-byte `vpgatherdd` loads at both `[scaling + idx - 2]`
/// (reading 2 bytes before `scaling[0]` when `idx == 0`) and `[scaling + idx + 0]`
/// (reading 3 bytes past the last entry when `idx == SCALING_SIZE - 1`).
/// SSE similarly reads `[scaling + idx - 1]`, and AVX-512 8bpc loads aligned
/// 64-byte vectors (`mova [scaling + 64*k]`).
///
/// Wrapping the 3 LUTs in a single `#[repr(C, align(64))]` heap allocation with
/// 64 bytes of initialized zero padding before `planes[0]` and 64 bytes after
/// `planes[2]` keeps every gather strictly inside the allocation and every plane
/// 64-byte aligned (both `[u8; 256]` and `[u8; 4096]` are multiples of 64 bytes)
/// without materializing the tables on the stack.
#[derive(Zeroable)]
#[repr(C, align(64))]
pub struct PaddedGrainScaling<S> {
    _lead_pad: [u8; 64],
    pub planes: [S; 3],
    _trail_pad: [u8; 64],
}

impl<S> Deref for PaddedGrainScaling<S> {
    type Target = [S; 3];

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.planes
    }
}

impl<S> DerefMut for PaddedGrainScaling<S> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.planes
    }
}

#[cfg(feature = "bitdepth_8")]
const _: () = {
    type S8 = <BitDepth8 as BitDepth>::Scaling;
    assert!(mem::align_of::<PaddedGrainScaling<S8>>() >= 64);
    assert!(mem::offset_of!(PaddedGrainScaling<S8>, planes) == 64);
    assert!(mem::size_of::<S8>() % 64 == 0);
    assert!(mem::size_of::<PaddedGrainScaling<S8>>() >= 64 + 3 * mem::size_of::<S8>() + 64);
};

#[cfg(feature = "bitdepth_16")]
const _: () = {
    type S16 = <BitDepth16 as BitDepth>::Scaling;
    assert!(mem::align_of::<PaddedGrainScaling<S16>>() >= 64);
    assert!(mem::offset_of!(PaddedGrainScaling<S16>, planes) == 64);
    assert!(mem::size_of::<S16>() % 64 == 0);
    assert!(mem::size_of::<PaddedGrainScaling<S16>>() >= 64 + 3 * mem::size_of::<S16>() + 64);
};

pub struct GrainBD<BD: BitDepth> {
    /// Heap-allocated: this is ~36 KiB (8-bit) / ~72 KiB (16-bit) and lives
    /// inside [`TaskThreadDataDelayedFg`], which is built by value through the
    /// `Arc::default()` chain in [`Rav1dFrameContext::default`]. Inline it
    /// materialized ~49 KiB on the stack per frame context — enough to
    /// overflow bounded caller stacks (<512 KiB) seen from zencodecs.
    /// Boxing per-element keeps the SIMD-required 16-byte alignment.
    pub grain_lut: Box<[Align16<GrainLut<BD::Entry>>; 3]>,
    // TODO(kkysen) can use `BD::SCALING_LEN` directly with `#![feature(generic_const_exprs)]` when stabilized
    pub scaling: Box<PaddedGrainScaling<BD::Scaling>>,
}

// Implemented manually since we don't require `BD: Default`.
impl<BD: BitDepth> Default for GrainBD<BD> {
    fn default() -> Self {
        Self {
            // `vec![..].into_boxed_slice()` allocates on the heap first;
            // `Box::new([..; 3])` would materialize the array on the stack.
            grain_lut: vec![ArrayDefault::default(); 3]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            // `try_zeroed_box` allocates zero-initialized directly on the heap
            // with 64-byte alignment and no stack materialization.
            scaling: bytemuck::allocation::try_zeroed_box::<PaddedGrainScaling<BD::Scaling>>()
                .unwrap_or_else(|_| {
                    std::alloc::handle_alloc_error(std::alloc::Layout::new::<
                        PaddedGrainScaling<BD::Scaling>,
                    >())
                }),
        }
    }
}

#[cfg_attr(target_family = "wasm", allow(dead_code))] // grain task payload is read only by worker paths
pub enum Grain {
    #[cfg(feature = "bitdepth_8")]
    Bpc8(GrainBD<BitDepth8>),
    #[cfg(feature = "bitdepth_16")]
    Bpc16(GrainBD<BitDepth16>),
}

impl Default for Grain {
    fn default() -> Self {
        crate::cfg_if! {
            if #[cfg(feature = "bitdepth_8")] {
                Self::Bpc8(Default::default())
            } else if #[cfg(feature = "bitdepth_16")] {
                Self::Bpc16(Default::default())
            } else {
                compile_error!("No bitdepths enabled");
            }
        }
    }
}

#[derive(Default)]
#[repr(C)]
pub(crate) struct TaskThreadDataDelayedFg {
    pub in_0: Rav1dPicture,
    pub out: Rav1dPicture,
    pub type_0: TaskType,
    pub grain: Grain,
}

// PicDataPtr uses SendSyncNonNull<u8>, so TaskThreadDataDelayedFg
// auto-derives Send+Sync through the type system in all configurations.

#[derive(Default)]
#[repr(C)]
pub(crate) struct TaskThreadData {
    pub lock: Mutex<()>,
    pub cond: Condvar,
    pub first: AtomicU32,
    pub cur: RelaxedAtomic<u32>,
    /// This is used for delayed reset of the task cur pointer when
    /// such operation is needed but the thread doesn't enter a critical
    /// section (typically when executing the next sbrow task locklessly).
    /// See [`crate::src::thread_task::reset_task_cur`].
    pub reset_task_cur: AtomicU32,
    pub cond_signaled: AtomicI32,
    pub delayed_fg_exec: RelaxedAtomic<i32>,
    pub delayed_fg_cond: Condvar,
    pub delayed_fg_progress: [AtomicI32; 2], /* [0]=started, [1]=completed */
    pub delayed_fg: RwLock<TaskThreadDataDelayedFg>,
    /// Set if any delayed film-grain worker hits a fallible allocation error
    /// (e.g. odd-width luma staging `ENOMEM`) so the caller discards `out` and
    /// propagates `ENOMEM` cleanly instead of panicking or returning partial rows.
    pub delayed_fg_oom: AtomicBool,
    /// Set (under [`Self::lock`]) when a worker thread dies by panic. A dead
    /// worker can never complete its task, so `task_counter` never reaches 0
    /// and every frame-completion wait would otherwise block forever — the
    /// zenavif#30 wedge: decode callers sat 76-90 minutes in `futex_` while
    /// the panic message went unread. Every completion wait checks this flag
    /// and fails the frame with an error instead; the panic guard in
    /// [`crate::src::thread_task::rav1d_worker_task`] wakes all waiter
    /// classes after setting it.
    pub panicked: AtomicBool,
}

#[derive(Default)]
#[repr(C)]
pub(crate) struct Rav1dContextRefs {
    pub p: Rav1dThreadPicture,
    pub segmap: Option<DisjointMutArcSlice<SegmentId>>,
    pub refmvs: Option<DisjointMutArcSlice<RefMvsTemporalBlock>>,
    pub refpoc: [c_uint; 7],
}

#[cfg_attr(target_family = "wasm", allow(dead_code))] // `Worker` is never constructed on wasm
pub(crate) enum Rav1dContextTaskType {
    /// Worker thread in a multi-threaded context.
    Worker,
    /// Main thread in a single-threaded context. There are no worker threads so
    /// we need to store a Rav1dTaskContext for work that requires it.
    // This Rav1dTaskContext is heap-allocated because we don't want to bloat
    // the size of Rav1dContext, especially when it isn't used when we have
    // worker threads. This is wrapped in a mutex so we can have inner
    // mutability in rav1d_decode_frame_main where we need a mutable reference
    // to this task context along with an immutable reference to Rav1dContext.
    Single(Mutex<Box<Rav1dTaskContext>>),
}

pub(crate) struct Rav1dContextTaskThread {
    /// Type of the task thread, along with either the thread join handle for
    /// worker threads or the single-threaded task context.
    pub task: Rav1dContextTaskType,
    /// Thread specific data shared between the main thread and a worker thread.
    pub thread_data: Arc<Rav1dTaskContextTaskThread>,
}

impl Rav1dContextTaskThread {
    pub fn flushed(&self) -> bool {
        self.thread_data.flushed.get()
    }
}

/// State that was formerly part of [`Rav1dContext`]
/// that is flushed/reset in [`rav1d_flush`] and other `DAV1D_API`s.
/// It is not accessed by other threads
/// (not in the call tree of [`rav1d_worker_task`]).
///
/// [`rav1d_flush`]: crate::src::lib::rav1d_flush
/// [`rav1d_worker_task`]: crate::src::thread_task::rav1d_worker_task
#[derive(Default)]
pub struct Rav1dState {
    /// Cache of OBUs that make up a single frame before we submit them
    /// to a frame worker to be decoded.
    pub(crate) tiles: Vec<Rav1dTileGroup>,
    pub(crate) n_tiles: c_int,
    pub(crate) seq_hdr: Option<Arc<DRav1d<Rav1dSequenceHeader, Dav1dSequenceHeader>>>, // TODO(kkysen) Previously pooled.
    pub(crate) frame_hdr: Option<Arc<DRav1d<Rav1dFrameHeader, Dav1dFrameHeader>>>, // TODO(kkysen) Previously pooled.
    pub(crate) frame_hdr_props: Rav1dDataProps,
    pub(crate) content_light: Option<Arc<Rav1dContentLightLevel>>,
    pub(crate) mastering_display: Option<Arc<Rav1dMasteringDisplay>>,
    pub(crate) itut_t35: Arc<Mutex<Vec<Rav1dITUTT35>>>,

    // decoded output picture queue
    pub(crate) in_0: Rav1dData,
    pub(crate) out: Rav1dThreadPicture,
    pub(crate) cache: Rav1dThreadPicture,
    pub(crate) frame_thread: Rav1dContextFrameThread,

    // reference/entropy state
    pub(crate) refs: [Rav1dContextRefs; 8],
    pub(crate) cdf: [CdfThreadContext; 8], // Previously pooled

    pub(crate) operating_point_idc: c_uint,
    pub(crate) max_spatial_id: u8,
    pub(crate) drain: bool,
    pub(crate) frame_flags: PictureFlags,
    pub(crate) event_flags: Rav1dEventFlags,
    pub(crate) cached_error_props: Rav1dDataProps,
    pub(crate) cached_error: Option<Rav1dError>,
    pub(crate) cached_cancel_reason: Option<enough::StopReason>,
    pub(crate) last_cancel_reason: Option<enough::StopReason>,
}

#[derive(Default)]
#[repr(C)]
#[repr(align(64))]
pub struct Rav1dContext {
    pub(crate) state: Mutex<Rav1dState>,

    pub(crate) fc: Box<[Rav1dFrameContext]>,

    /// Worker thread join handles and communication, or main thread task
    /// context if single-threaded
    pub(crate) tc: Box<[Rav1dContextTaskThread]>,

    pub(crate) flush: AtomicBool,

    // task threading (refer to tc[] for per_thread thingies)
    pub(crate) task_thread: Arc<TaskThreadData>,

    pub dsp: &'static Rav1dDSPContext,

    pub(crate) allocator: Rav1dPicAllocator,
    pub(crate) apply_grain: bool,
    pub(crate) operating_point: u8,
    pub(crate) all_layers: bool,
    pub(crate) frame_size_limit: c_uint,
    /// dav1d's flag, derived from `strictness` (`>= Strict`). The parse-level
    /// checks in `obu.rs` and `decode.rs` still read this bool.
    pub(crate) strict_std_compliance: bool,
    /// The conformance policy the checks that dav1d does *not* have consult
    /// (`Strictness::Strict` ⇒ reject; `Lenient` ⇒ conceal like dav1d).
    pub(crate) strictness: Strictness,
    pub(crate) output_invisible_frames: bool,
    pub(crate) inloop_filters: Rav1dInloopFilterType,
    pub(crate) decode_frame_type: Rav1dDecodeFrameType,

    pub(crate) logger: Option<Rav1dLogger>,

    pub(crate) picture_pool: Arc<MemPool<u8>>,

    /// Cooperative cancellation/progress control. When set, the decode loop
    /// checks it at sbrow boundaries (single-threaded) and at task boundaries
    /// (multi-threaded) and aborts the in-flight frame with
    /// [`Rav1dError::ECANCELED`](crate::src::error::Rav1dError::ECANCELED) if it
    /// fires. A reporting pulse also receives one unit per decoded tile-sbrow
    /// and one per completed filter/progress sbrow. `None` (the default) means
    /// never stop and never report — zero overhead. Behind a `Mutex` because
    /// the context is shared `Arc` across worker threads and the owner may swap
    /// the control between decodes; the lock is taken only once per frame (the
    /// pulse is cloned out before the per-sbrow loop), never in an inner pixel
    /// loop.
    pub(crate) control: Mutex<PulseControl>,
}

#[derive(Default)]
pub(crate) struct PulseControl {
    token: Option<how_far::SharedPulse>,
    /// Monotonic generation bumped whenever the token is replaced/cleared or
    /// latched stop state is reset on flush, preventing stale in-flight
    /// stop checks from latching onto a subsequent token or stream.
    pulse_gen: u64,
    /// Cumulative units declared for the currently installed token. Frames may
    /// be planned while earlier frame-threaded work is still running, so the
    /// leaf total must be cumulative rather than per-frame.
    planned_units: u64,
    /// First stop reason observed while the active pulse was installed.
    /// Latching avoids misclassifying a one-shot token's cancellation as
    /// `InvalidData` if the managed boundary re-polls after it resets.
    latched_stop: Option<enough::StopReason>,
}

impl Rav1dContext {
    /// Set (or clear with `None`) the cancellation/progress pulse checked by
    /// the decode loop. Installing a different pulse resets this decoder's
    /// cumulative total planning for subsequent frames. Reinstalling a clone of
    /// the same [`how_far::SharedPulse`] preserves it, so frame-threaded work
    /// queued before the reinstall can keep reporting into the same leaf while
    /// later frames extend that denominator monotonically.
    pub(crate) fn set_pulse(&self, pulse: Option<how_far::SharedPulse>) {
        let prev = {
            let mut control = self.control.lock();
            let same_pulse = match (&control.token, &pulse) {
                (Some(old), Some(new)) => core::ptr::eq(old.as_pulse(), new.as_pulse()),
                (None, None) => true,
                _ => false,
            };
            let prev = core::mem::replace(&mut control.token, pulse);
            if !same_pulse {
                control.pulse_gen = control.pulse_gen.wrapping_add(1);
                control.planned_units = 0;
                control.latched_stop = None;
            }
            prev
        };
        // Drop the previous pulse outside `self.control` so a caller `Drop`
        // that joins/calls back into the decoder cannot invert locks.
        drop(prev);
    }

    pub(crate) fn has_report_pulse(&self) -> bool {
        let token = self.control.lock().token.clone();
        token.as_ref().is_some_and(how_far::Report::may_report)
    }

    pub(crate) fn latch_stop_if_gen(&self, pulse_gen: u64, reason: enough::StopReason) -> bool {
        if self.flush.load(Ordering::SeqCst) {
            return false;
        }
        let mut control = self.control.lock();
        if control.pulse_gen != pulse_gen || self.flush.load(Ordering::SeqCst) {
            return false;
        }
        if control.latched_stop.is_none() {
            control.latched_stop = Some(reason);
        }
        true
    }

    #[cfg(test)]
    pub(crate) fn latched_stop(&self) -> Option<enough::StopReason> {
        self.control.lock().latched_stop
    }

    pub(crate) fn clear_latched_stop(&self) {
        let mut control = self.control.lock();
        control.pulse_gen = control.pulse_gen.wrapping_add(1);
        control.latched_stop = None;
    }

    pub(crate) fn take_state_cancel_reason(&self) -> Option<enough::StopReason> {
        self.state
            .try_lock()
            .and_then(|mut s| s.last_cancel_reason.take())
    }

    /// Clone out the current cancellation token alongside its generation, if any.
    /// Callers clone once before a decode and then check the returned token per
    /// sbrow/task without re-locking. Drops the control mutex before invoking
    /// [`enough::Stop::may_stop`], returning `None` when no token is set or
    /// the token can never fire (e.g. `Unstoppable`), so the hot loop skips
    /// the check entirely.
    pub(crate) fn stop_token_with_gen(&self) -> Option<(u64, how_far::SharedPulse)> {
        let (pulse_gen, token) = {
            let control = self.control.lock();
            (control.pulse_gen, control.token.clone()?)
        };
        enough::Stop::may_stop(&token).then_some((pulse_gen, token))
    }

    /// Declare `units` of frame work on the installed reporting pulse and
    /// return its owned view for that frame. Decode uses the caller's pulse as
    /// a leaf: frame-threaded work can outlive the synchronous decode entry
    /// point, so the decoder cannot own a scoped child phase safely. Revising
    /// the leaf total cumulatively lets concurrent frame-threaded frames share
    /// one denominator without a data race on planning. Drops the control mutex
    /// before invoking caller `Pulse` trait methods to avoid lock inversion.
    pub(crate) fn plan_frame_progress(&self, units: u64) -> Option<how_far::SharedPulse> {
        let pulse = self.control.lock().token.clone()?;
        if !how_far::Report::may_report(&pulse) {
            return None;
        }
        let (pulse_gen, new_total) = {
            let control = self.control.lock();
            match &control.token {
                Some(current) if core::ptr::eq(current.as_pulse(), pulse.as_pulse()) => (
                    control.pulse_gen,
                    control.planned_units.saturating_add(units),
                ),
                _ => return None,
            }
        };
        if let Err(error) = how_far::Pulse::set_total(&pulse, how_far::Total::Exact(new_total)) {
            how_far::Pulse::record_issue(&pulse, error);
        }
        // Only commit `planned_units` after `set_total` returns normally so a
        // panic in `set_total` does not leave phantom units from the aborted
        // frame in subsequent totals for the same pulse.
        let mut control = self.control.lock();
        if control.pulse_gen == pulse_gen
            && control
                .token
                .as_ref()
                .is_some_and(|current| core::ptr::eq(current.as_pulse(), pulse.as_pulse()))
        {
            control.planned_units = control.planned_units.saturating_add(units);
        }
        Some(pulse)
    }

    #[inline(always)]
    pub(crate) fn advance_progress(pulse: &how_far::SharedPulse, units: u64) {
        if how_far::Report::may_report(pulse) {
            how_far::Report::advance(pulse, units);
        }
    }
}

// PicDataPtr uses SendSyncNonNull<u8>, so Rav1dContext
// auto-derives Send+Sync through the type system in all configurations.

#[derive(Default)]
#[repr(C)]
pub struct Rav1dTask {
    // frame thread id
    pub frame_idx: c_uint,
    pub tile_idx: c_uint,
    // task work
    pub type_0: TaskType,
    // sbrow
    pub sby: c_int,

    // task dependencies
    pub recon_progress: c_int,
    pub deblock_progress: c_int,
    pub deps_skip: RelaxedAtomic<i32>,
    // only used in task queue
    pub next: Atomic<Rav1dTaskIndex>,
}

impl Rav1dTask {
    pub fn init_with_type(frame_idx: c_uint, type_0: TaskType) -> Self {
        Self {
            type_0,
            frame_idx,
            sby: 0,
            deblock_progress: 0,
            recon_progress: 0,
            ..Default::default()
        }
    }

    pub fn next(&self) -> Rav1dTaskIndex {
        self.next.load(Ordering::SeqCst)
    }

    pub fn set_next(&self, next: Rav1dTaskIndex) {
        self.next.store(next, Ordering::SeqCst)
    }
}

impl Rav1dTask {
    #[cfg_attr(target_family = "wasm", allow(dead_code))] // only worker task chains use it
    pub fn without_next(&self) -> Self {
        Self {
            frame_idx: self.frame_idx,
            tile_idx: self.tile_idx,
            type_0: self.type_0,
            sby: self.sby,
            recon_progress: self.recon_progress,
            deblock_progress: self.deblock_progress,
            deps_skip: self.deps_skip.clone(),
            next: Default::default(),
        }
    }
}

#[derive(Default)]
#[repr(C)]
pub struct ScalableMotionParams {
    pub scale: c_int, // if no scaling, this is 0
    pub step: c_int,
}

#[cfg_attr(target_family = "wasm", allow(dead_code))] // superblock-row filter fields are read only by worker paths
pub(crate) struct Rav1dFrameContextBdFn {
    pub stitch_recon_band: fn(&Rav1dFrameData, &mut Rav1dTaskContext),
    pub recon_b_intra: ReconBIntraFn,
    pub recon_b_inter: ReconBInterFn,
    pub filter_sbrow: FilterSbrowFn,
    pub filter_sbrow_deblock_cols: FilterSbrowFn,
    pub filter_sbrow_deblock_rows: FilterSbrowFn,
    pub filter_sbrow_cdef: fn(&Rav1dContext, &Rav1dFrameData, &mut Rav1dTaskContext, c_int) -> (),
    pub filter_sbrow_resize: FilterSbrowFn,
    pub filter_sbrow_lr: FilterSbrowFn,
    pub backup_ipred_edge: BackupIpredEdgeFn,
    pub read_coef_blocks: ReadCoefBlocksFn,
    pub copy_pal_block_y: CopyPalBlockFn,
    pub copy_pal_block_uv: CopyPalBlockFn,
    pub read_pal_plane: ReadPalPlaneFn,
    pub read_pal_uv: ReadPalUVFn,
}

impl Rav1dFrameContextBdFn {
    pub const fn new<BD: BitDepth>() -> Self {
        Self {
            stitch_recon_band: crate::src::owned_recon::stitch_sbrow::<BD>,
            recon_b_inter: rav1d_recon_b_inter::<BD>,
            recon_b_intra: rav1d_recon_b_intra::<BD>,
            filter_sbrow: rav1d_filter_sbrow::<BD>,
            filter_sbrow_deblock_cols: rav1d_filter_sbrow_deblock_cols::<BD>,
            filter_sbrow_deblock_rows: rav1d_filter_sbrow_deblock_rows::<BD>,
            filter_sbrow_cdef: rav1d_filter_sbrow_cdef::<BD>,
            filter_sbrow_resize: rav1d_filter_sbrow_resize::<BD>,
            filter_sbrow_lr: rav1d_filter_sbrow_lr::<BD>,
            backup_ipred_edge: rav1d_backup_ipred_edge::<BD>,
            read_coef_blocks: rav1d_read_coef_blocks::<BD>,
            copy_pal_block_y: rav1d_copy_pal_block_y::<BD>,
            copy_pal_block_uv: rav1d_copy_pal_block_uv::<BD>,
            read_pal_plane: rav1d_read_pal_plane::<BD>,
            read_pal_uv: rav1d_read_pal_uv::<BD>,
        }
    }

    pub const fn get(bpc: BPC) -> &'static Self {
        const BPC8: Rav1dFrameContextBdFn = Rav1dFrameContextBdFn::new::<BitDepth8>();
        const BPC16: Rav1dFrameContextBdFn = Rav1dFrameContextBdFn::new::<BitDepth16>();
        match bpc {
            BPC::BPC8 => &BPC8,
            BPC::BPC16 => &BPC16,
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct CodedBlockInfo(i16);

impl Atom for CodedBlockInfo {
    type Repr = i16;
    type Storage = std::sync::atomic::AtomicI16;

    #[inline(always)]
    fn pack(self) -> i16 {
        self.0
    }

    #[inline(always)]
    fn unpack(src: i16) -> Self {
        Self(src)
    }
}

impl CodedBlockInfo {
    const TXTP_BITS: u8 = (TxfmType::BITS - WHT_WHT.leading_zeros()) as u8;

    pub const fn eob(&self) -> i16 {
        self.0 >> Self::TXTP_BITS
    }

    pub const fn txtp(&self) -> TxfmType {
        (self.0 & ((1 << Self::TXTP_BITS) - 1)) as TxfmType
    }

    pub const fn new(eob: i16, txtp: TxfmType) -> Self {
        debug_assert!(eob << Self::TXTP_BITS >> Self::TXTP_BITS == eob);
        Self((eob << Self::TXTP_BITS) | (txtp as i16))
    }
}

#[derive(Default)]
#[repr(C)]
pub struct Pal {
    data: DisjointMut<AlignedVec64<u8>>,
}

type PalArray<BD> = [[<BD as BitDepth>::Pixel; 8]; 3];

impl Pal {
    pub fn try_resize(&mut self, n: usize) -> Result<(), std::collections::TryReserveError> {
        self.data.try_resize(n * 8 * 3, Default::default())
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn index<'a: 'b, 'b, BD: BitDepth>(
        &'a self,
        index: usize,
    ) -> DisjointImmutGuard<'b, AlignedVec64<u8>, PalArray<BD>> {
        self.data.element_as(index)
    }

    /// Mutably borrow a pal array.
    ///
    /// This mutable borrow is unchecked and callers must ensure that no other
    /// borrows of a pal overlaps with the mutably borrowed region for the
    /// lifetime of that mutable borrow.
    ///
    /// # Safety
    ///
    /// Caller must ensure that no elements of the resulting borrowed element is
    /// concurrently borrowed (immutably or mutably) at all during the lifetime
    /// of the returned mutable borrow.
    pub fn index_mut<'a: 'b, 'b, BD: BitDepth>(
        &'a self,
        index: usize,
    ) -> DisjointMutGuard<'b, AlignedVec64<u8>, PalArray<BD>> {
        self.data.mut_element_as(index)
    }
}

#[derive(Default)]
#[repr(C)]
pub struct Rav1dFrameContextFrameThread {
    /// Indices: 0: reconstruction, 1: entropy.
    pub next_tile_row: [RelaxedAtomic<i32>; 2],

    /// Indexed using `t.b.y * f.b4_stride + t.b.x`.
    ///
    /// A `Mutex` per slot, not a `DisjointMut`: `Av1Block` is a Rust enum
    /// (tagged union), so it is not plain data (see `PlainData`), and it is only
    /// touched by 2-pass frame threading, written by pass 1 and read by pass 2.
    pub b: Vec<std::sync::Mutex<Av1Block>>,

    pub cbi: Vec<RelaxedAtomic<CodedBlockInfo>>,

    /// Indexed using `(t.b.y >> 1) * (f.b4_stride >> 1) + (t.b.x >> 1)`.
    /// Inner indices are `[3 plane][8 idx]`.
    /// Allocated as a flat array. `pal.as_slice` and `pal.as_slice_mut` should be
    /// used to access elements of type `[[BitDepth::Pixel; 8]; 3]`
    pub pal: Pal,

    /// Iterated over inside tile state.
    pub pal_idx: DisjointMut<AlignedVec64<u8>>,

    /// [`AlignedVec64`]`<`[`DynCoef`]`>`
    pub cf: DisjointMut<AlignedVec64<u8>>,

    /// Start offsets per tile
    pub tile_start_off: Vec<u32>,
}

#[derive(Default)]
pub(crate) struct TxLpfRightEdge {
    /// `.len() = h * 2`
    inner: DisjointMut<Vec<u8>>,
}

impl TxLpfRightEdge {
    #[allow(dead_code)]
    pub fn new() -> Self {
        Self {
            inner: DisjointMut::default(),
        }
    }

    pub fn try_resize(
        &mut self,
        right_edge_size: usize,
        value: u8,
    ) -> Result<(), std::collections::TryReserveError> {
        self.inner.try_resize(right_edge_size * 32 * 2, value)
    }

    pub fn get<'a>(
        &'a self,
        index_y: Range<usize>,
        index_uv: Range<usize>,
    ) -> (
        impl 'a + Deref<Target = [u8]>,
        impl 'a + Deref<Target = [u8]>,
    ) {
        let mid = self.inner.len() / 2;
        assert!(index_y.end <= mid);
        let (uv_start, uv_end) = (index_uv.start + mid, index_uv.end + mid);
        (
            self.inner.index(index_y),
            self.inner.index(uv_start..uv_end),
        )
    }

    pub fn copy_from_slice_y(&self, index: Range<usize>, src: &[u8]) {
        #[allow(unused_mut)]
        let mut slice_mut = self.inner.index_mut(index);
        slice_mut.copy_from_slice(src);
    }

    pub fn copy_from_slice_uv(&self, index: Range<usize>, src: &[u8]) {
        let mid = self.inner.len() / 2;
        #[allow(unused_mut)]
        let mut slice_mut = self.inner.index_mut(index.start + mid..index.end + mid);
        slice_mut.copy_from_slice(src);
    }
}

/// loopfilter
#[repr(C)]
pub struct Rav1dFrameContextLf {
    pub level: Vec<AtomicU8>,
    pub mask: Vec<Av1Filter>, /* len = w*h */
    pub lr_mask: Vec<Av1Restoration>,
    pub lim_lut: Align16<Av1FilterLUT>,
    pub lvl: [Align16<[[[u8; 2]; 8]; 4]>; 8], /* [8 seg_id][4 dir][8 ref][2 is_gmv] */
    pub last_sharpness: u8,
    pub tx_lpf_right_edge: TxLpfRightEdge,
    // cdef_line_buf was originally aligned to 32 bytes, but we need to pass
    // both cdef_line_buf and lr_line_buf as the same parameter type to
    // backup2lines.
    pub cdef_line_buf: DisjointMut<AlignedVec64<u8>>, /* AlignedVec32<DynPixel> */
    pub lr_line_buf: DisjointMut<AlignedVec64<u8>>,
    pub cdef_line: [[usize; 3]; 2], /* [2 pre/post][3 plane] */
    pub cdef_lpf_line: [usize; 3],  /* plane */
    pub lr_lpf_line: [usize; 3],    /* plane */

    // in-loop filter per-frame state keeping
    pub start_of_tile_row: Vec<u8>,
    pub restore_planes: LrRestorePlanes,
}

impl Default for Rav1dFrameContextLf {
    fn default() -> Self {
        use crate::src::disjoint_mut::dm_new;
        Self {
            level: Vec::new(),
            mask: Default::default(),
            lr_mask: Default::default(),
            lim_lut: Default::default(),
            lvl: Default::default(),
            last_sharpness: Default::default(),
            tx_lpf_right_edge: Default::default(),
            cdef_line_buf: dm_new(Default::default()),
            lr_line_buf: dm_new(Default::default()),
            cdef_line: Default::default(),
            cdef_lpf_line: Default::default(),
            lr_lpf_line: Default::default(),
            start_of_tile_row: Default::default(),
            restore_planes: Default::default(),
        }
    }
}

#[derive(Default)]
#[repr(C)]
pub(crate) struct Rav1dFrameContextTaskThread {
    pub lock: Mutex<()>,
    pub cond: Condvar,
    pub ttd: Arc<TaskThreadData>,
    pub tasks: Rav1dTasks,
    pub init_done: AtomicI32,
    pub done: [AtomicI32; 2],
    pub retval: Mutex<Option<Rav1dError>>,
    pub finished: AtomicBool, // true when FrameData.tiles is cleared
    pub update_set: RelaxedAtomic<bool>, // whether we need to update CDF reference
    pub error: AtomicI32,
    pub task_counter: AtomicI32,
    pub cancel_reason: Mutex<Option<enough::StopReason>>,
}

#[derive(Default)]
pub(crate) struct Rav1dFrameContextFrameThreadProgress {
    pub entropy: AtomicI32,
    pub deblock: AtomicI32, // in sby units
    pub frame: RwLock<Vec<AtomicU32>>,
    pub copy_lpf: RwLock<Vec<AtomicU32>>,
}

pub(crate) struct Rav1dFrameContext {
    /// Index in [`Rav1dContext::fc`]
    pub index: usize,

    pub data: RwLock<Rav1dFrameData>,
    pub in_cdf: RwLock<CdfThreadContext>,
    pub task_thread: Rav1dFrameContextTaskThread,
    pub frame_thread_progress: Rav1dFrameContextFrameThreadProgress,
}

impl Rav1dFrameContext {
    pub fn default(index: usize) -> Self {
        Self {
            index,
            data: Default::default(),
            in_cdf: Default::default(),
            task_thread: Default::default(),
            frame_thread_progress: Default::default(),
        }
    }

    pub fn in_cdf<'a>(&'a self) -> RwLockReadGuard<'a, CdfThreadContext> {
        self.in_cdf.try_read().unwrap()
    }

    #[cfg_attr(target_family = "wasm", allow(dead_code))] // read only by worker paths
    pub fn frame_hdr(&self) -> Arc<DRav1d<Rav1dFrameHeader, Dav1dFrameHeader>> {
        self.data
            .try_read()
            .unwrap()
            .frame_hdr
            .as_ref()
            .unwrap()
            .clone()
    }
}

#[derive(Default)]
#[repr(C)]
pub(crate) struct Rav1dFrameData {
    pub seq_hdr: Option<Arc<DRav1d<Rav1dSequenceHeader, Dav1dSequenceHeader>>>,
    pub frame_hdr: Option<Arc<DRav1d<Rav1dFrameHeader, Dav1dFrameHeader>>>,
    pub refp: [Rav1dThreadPicture; 7],
    // during block coding / reconstruction
    pub cur: Rav1dPicture,
    // after super-resolution upscaling
    pub sr_cur: Rav1dThreadPicture,
    pub mvs: Option<DisjointMutArcSlice<RefMvsTemporalBlock>>, // Previously pooled.
    pub ref_mvs: [Option<DisjointMutArcSlice<RefMvsTemporalBlock>>; 7],
    pub cur_segmap: Option<DisjointMutArcSlice<SegmentId>>, // Previously pooled.
    pub prev_segmap: Option<DisjointMutArcSlice<SegmentId>>,
    pub refpoc: [c_uint; 7],
    pub refrefpoc: [[c_uint; 7]; 7],
    pub gmv_warp_allowed: [u8; 7],
    pub out_cdf: CdfThreadContext,
    pub tiles: Vec<Rav1dTileGroup>,
    /// May reconstruction of this frame run on per-worker owned bands?
    /// See [`crate::src::owned_recon::frame_setup`] for every decline.
    pub owned_recon: bool,

    // for scalable references
    pub svc: [[ScalableMotionParams; 2]; 7], /* [2 x,y][7] */
    pub resize_step: [c_int; 2],             /* y, uv */
    pub resize_start: [c_int; 2],            /* y, uv */

    pub ts: Vec<Rav1dTileState>,
    pub dsp: &'static Rav1dBitDepthDSPContext,

    // `ipred_edge` contains 3 arrays of size `ipred_edge_off`. Use `index *
    // ipred_edge_off` to access one of the sub-arrays. Note that `ipred_edge_off`
    // is in pixel units (not bytes), so use `slice_as`/`mut_slice_as` and an offset
    // in pixel units when slicing.
    pub ipred_edge: DisjointMut<AlignedVec64<u8>>, // DynPixel
    pub ipred_edge_off: usize,

    pub b4_stride: ptrdiff_t,
    pub w4: c_int,
    pub h4: c_int,
    pub bw: c_int,
    pub bh: c_int,
    pub sb128w: c_int,
    pub sb128h: c_int,
    pub sbh: c_int,
    pub sb_shift: c_int,
    pub sb_step: c_int,
    pub sr_sb128w: c_int,
    pub dq: [[[RelaxedAtomic<u16>; 2]; 3]; SegmentId::COUNT], /* [SegmentId::COUNT][3 plane][2 dc/ac] */
    pub qm: [[Option<&'static [u8]>; 3]; 19],                 /* [3 plane][19] */
    /// Above-context, tracked at ELEMENT granularity: one
    /// `DisjointMut<BlockContext>` per slot, each covering 128 luma pixels of
    /// one tile column. Slots are laid out per tile row, `a_row_len` per row,
    /// and **no two tile columns share a slot**: with 64x64 superblocks a tile
    /// boundary can fall in the middle of a 128-pixel slot, and two tile workers
    /// holding `&mut` to the same element would overlap. A tile that starts in
    /// the middle of a slot therefore gets a fresh slot and uses only the half
    /// it covers (`bx4 & 31` still addresses within the slot). Workers own
    /// disjoint `t.a` elements, so the per-block `index_mut(t.a..t.a + 1)`
    /// guard cannot conflict. Index with [`Self::a_slot`] / [`Self::a_slot_of_col4`].
    pub a: DisjointMut<Vec<BlockContext>>, /* len = a_row_len * tile_rows (* 2 for 2-pass) */
    /// First `f.a` slot (within a tile row) of each tile column.
    pub a_col_base: Vec<usize>,
    /// Luma start of each tile column in 4-pixel units, plus the frame end.
    pub a_col_start4: Vec<usize>,
    /// `f.a` slots per tile row.
    pub a_row_len: usize,
    pub rf: RefMvsFrame,
    pub jnt_weights: [[u8; 7]; 7],
    pub bitdepth_max: c_int,

    pub frame_thread: Rav1dFrameContextFrameThread,
    pub lf: Rav1dFrameContextLf,
    pub lowest_pixel_mem: DisjointMut<Vec<[[c_int; 2]; 7]>>,
    /// Owned view of the caller's leaf pulse for this frame. Kept with the
    /// frame because frame-threaded work can outlive the synchronous decode
    /// entry point; workers borrow this clone rather than re-reading the
    /// decoder's swappable control.
    pub progress: Option<how_far::SharedPulse>,
}

impl Rav1dFrameData {
    /// Lay out `f.a`: one private slot range per tile column (see [`Self::a`]).
    /// `col_start_sb` are the tile column starts in superblocks (`cols + 1` entries),
    /// `sb128` the superblock size. Returns `(a_col_base, a_col_start4, a_row_len)`.
    pub fn above_context_layout(
        col_start_sb: &[u16],
        sb128: bool,
    ) -> (Vec<usize>, Vec<usize>, usize) {
        let to_slot = |sb: usize| sb >> (!sb128) as usize; // 128-pixel slot of a superblock
        let to_4px = |sb: u16| (sb as usize) << (4 + sb128 as usize);
        let cols = col_start_sb.len() - 1;
        let mut base = Vec::with_capacity(cols);
        let mut start4 = Vec::with_capacity(cols + 1);
        let mut next = 0;
        for c in 0..cols {
            let first = to_slot(col_start_sb[c] as usize);
            let last = to_slot(col_start_sb[c + 1] as usize - 1);
            base.push(next);
            start4.push(to_4px(col_start_sb[c]));
            next += last - first + 1;
        }
        start4.push(to_4px(col_start_sb[cols]));
        (base, start4, next)
    }

    /// The `f.a` slot a tile worker starts on (`tile_row`, `tile_col`), before the
    /// 2-pass offset.
    pub fn a_slot(&self, tile_row: usize, tile_col: usize) -> usize {
        tile_row * self.a_row_len + self.a_col_base[tile_col]
    }

    /// Slot within a tile row that holds the above-context of luma column `col4`
    /// (4-pixel units).
    pub fn a_slot_of_col4(&self, col4: usize) -> usize {
        let c = self.a_col_start4[1..]
            .iter()
            .position(|&end| col4 < end)
            .unwrap_or(self.a_col_base.len() - 1);
        self.a_col_base[c] + (col4 >> 5) - (self.a_col_start4[c] >> 5)
    }

    /// Choose placement while frame setup holds exclusive access. Resizing
    /// preserves this local policy; other decoders cannot promote our scratch
    /// buffers to concurrent tracking through the process-wide fallback hints.
    pub fn configure_scratch_parallelism(&mut self, threads: usize, tiles: usize) {
        for buffer in [
            &mut self.ipred_edge,
            &mut self.lf.cdef_line_buf,
            &mut self.lf.lr_line_buf,
            &mut self.frame_thread.pal.data,
            &mut self.frame_thread.pal_idx,
            &mut self.frame_thread.cf,
        ] {
            buffer.configure_parallelism(threads, tiles);
        }
        self.rf.r.configure_parallelism(threads, tiles);
        self.rf.rp_proj.configure_parallelism(threads, tiles);
        self.lowest_pixel_mem.configure_parallelism(threads, tiles);
        self.lf
            .tx_lpf_right_edge
            .inner
            .configure_parallelism(threads, tiles);
    }

    pub fn bd_fn(&self) -> &'static Rav1dFrameContextBdFn {
        let bpc = BPC::from_bitdepth_max(self.bitdepth_max);
        Rav1dFrameContextBdFn::get(bpc)
    }

    pub fn frame_hdr(&self) -> &Rav1dFrameHeader {
        self.frame_hdr.as_ref().unwrap()
    }

    pub fn seq_hdr(&self) -> &Rav1dSequenceHeader {
        self.seq_hdr.as_ref().unwrap()
    }
}

#[derive(Default)]
#[repr(C)]
pub struct Rav1dTileStateTiling {
    // in 4px units
    pub col_start: i32,
    pub col_end: i32,
    pub row_start: i32,
    pub row_end: i32,

    // in tile units
    pub col: i32,
    pub row: i32,
}

#[derive(Default)]
#[repr(C)]
pub struct Rav1dTileStateFrameThread {
    /// Offset into [`Rav1dFrameContextFrameThread::pal_idx`].
    pub pal_idx: RelaxedAtomic<u32>,

    /// Offset into [`Rav1dFrameContextFrameThread::cbi`].
    pub cbi_idx: RelaxedAtomic<u32>,

    /// Offset into [`Rav1dFrameContextFrameThread::cf`].
    pub cf: RelaxedAtomic<u32>,
}

#[derive(Default)]
#[repr(C, align(32))]
pub struct Rav1dTileStateContext {
    pub cdf: CdfContext,
    pub msac: MsacContext,
}

#[derive(Default)]
#[repr(C, align(32))]
pub struct Rav1dTileState {
    pub context: Mutex<Rav1dTileStateContext>,

    pub tiling: Rav1dTileStateTiling,

    // in sby units, TILE_ERROR after a decoding error
    pub progress: [AtomicI32; 2], /* 0: reconstruction, 1: entropy */
    pub frame_thread: [Rav1dTileStateFrameThread; 2], /* 0: reconstruction, 1: entropy */

    // in fullpel units, [0] = Y, [1] = UV, used for progress requirements
    // each entry is one tile-sbrow; middle index is refidx
    pub lowest_pixel: usize,

    pub dqmem: [[[RelaxedAtomic<u16>; 2]; 3]; SegmentId::COUNT], /* [SegmentId::COUNT][3 plane][2 dc/ac] */
    pub dq: RelaxedAtomic<TileStateRef>,
    pub last_qidx: RelaxedAtomic<u8>,
    pub last_delta_lf: RelaxedAtomic<[i8; 4]>,
    pub lflvlmem: RwLock<[Align16<[[[u8; 2]; 8]; 4]>; 8]>, /* [8 seg_id][4 dir][8 ref][2 is_gmv] */
    pub lflvl: RelaxedAtomic<TileStateRef>,

    pub lr_ref: RwLock<[Av1RestorationUnit; 3]>,
}

#[derive(Clone, Copy, Default)]
#[repr(u8)]
pub enum TileStateRef {
    #[default]
    Frame,
    Local,
}
crate::impl_enum_repr!(from_repr TileStateRef: u8 { Frame, Local });

impl Atom for TileStateRef {
    type Repr = u8;
    type Storage = std::sync::atomic::AtomicU8;

    #[inline(always)]
    fn pack(self) -> Self::Repr {
        self as u8
    }

    #[inline(always)]
    fn unpack(src: Self::Repr) -> Self {
        Self::from_repr(src).unwrap_or_default()
    }
}

pub const CF_LEN: usize = 32 * 32;

/// Array of 32 * 32 coef elements (either `i16` or `i32`).
#[derive(Zeroable)]
#[repr(align(64))]
pub struct Cf([i32; CF_LEN]);

impl Cf {
    #[allow(unused)]
    pub fn select<BD: BitDepth>(&self) -> &[BD::Coef; CF_LEN] {
        ref_from_prefix(bytemuck::bytes_of(&self.0))
    }

    pub fn select_mut<BD: BitDepth>(&mut self) -> &mut [BD::Coef; CF_LEN] {
        mut_from_prefix(bytemuck::bytes_of_mut(&mut self.0))
    }
}

/// 4D array of pixel elements (either `u8` or `u16`).
///
/// Indices are `[2 a/l][32 bx/y4][3 plane][8 palette_idx]`.
#[derive(Zeroable)]
pub struct AlPal([u16; 8 * 3 * 32 * 2]);

impl AlPal {
    pub fn select_mut<BD: BitDepth>(&mut self) -> &mut [[[[BD::Pixel; 8]; 3]; 32]; 2] {
        mut_from_prefix(bytemuck::bytes_of_mut(&mut self.0))
    }
}

pub const COMPINTER_LEN: usize = 128 * 128;
pub const SEG_MASK_LEN: usize = 128 * 128;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(64))]
pub struct ScratchCompinter {
    pub compinter: [[i16; COMPINTER_LEN]; 2],
    pub seg_mask: [u8; SEG_MASK_LEN],
}

// Larger of the two between `ScratchCompinter` and `[BD::Pixel; 128 * 32]`.
const SCRATCH_COMPINTER_SIZE: usize = mem::size_of::<ScratchCompinter>();
pub const SCRATCH_LAP_LEN: usize = 128 * 32;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(64))]
pub struct ScratchLapInter([u8; SCRATCH_COMPINTER_SIZE]);

impl ScratchLapInter {
    // Only the c-ffi wrap_buf path writes through this POD array; the default
    // build routes lap scratch through `pooled_scratch_component`.
    #[cfg(use_c_ffi)]
    pub fn lap_mut<BD: BitDepth>(&mut self) -> &mut [BD::Pixel; SCRATCH_LAP_LEN] {
        mut_from_prefix(&mut self.0)
    }

    pub fn inter_mut(&mut self) -> &mut ScratchCompinter {
        mut_from_prefix(&mut self.0)
    }
}

pub const EMU_EDGE_LEN: usize = 320 * (256 + 7);
// stride=192 for non-SVC, or 320 for SVC
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(64))]
pub struct ScratchEmuEdge([u8; EMU_EDGE_LEN * 2]);

impl ScratchEmuEdge {
    #[cfg(use_c_ffi)]
    pub fn buf_mut<BD: BitDepth>(&mut self) -> &mut [BD::Pixel; EMU_EDGE_LEN] {
        mut_from_prefix(&mut self.0)
    }
}

// NOTE: ~250 KiB; `Copy` is derived only to satisfy `bytemuck::Pod` for
// in-place prefix casts via `TaskContextScratch` (which is boxed and `!Copy`).
// Never copy `ScratchInter` by value onto the stack.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct ScratchInter {
    pub lap_inter: ScratchLapInter,
    pub emu_edge: ScratchEmuEdge,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(64))]
pub struct ScratchPal {
    pub pal_order: [[u8; 8]; 64],
    pub pal_ctx: [u8; 64],
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(64))]
pub struct ScratchLevelsPal([u8; 32 * 34]);

impl ScratchLevelsPal {
    pub fn levels_mut(&mut self) -> &mut [u8; 32 * 34] {
        &mut self.0
    }

    pub fn pal_mut(&mut self) -> &mut ScratchPal {
        mut_from_prefix(&mut self.0)
    }
}

pub const SCRATCH_INTER_INTRA_BUF_LEN: usize = 64 * 64;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(64))]
pub struct ScratchInterIntraBuf([u16; SCRATCH_INTER_INTRA_BUF_LEN * 2]);

impl ScratchInterIntraBuf {
    #[cfg(use_c_ffi)]
    pub fn buf_mut<BD: BitDepth>(&mut self) -> &mut [BD::Pixel; SCRATCH_INTER_INTRA_BUF_LEN] {
        mut_from_prefix(bytemuck::bytes_of_mut(&mut self.0))
    }
}

pub const SCRATCH_EDGE_LEN: usize = 257;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(64))]
pub struct ScratchEdgeBuf([u8; SCRATCH_EDGE_LEN * 2 + 62]); // 257 Pixel elements + 62 padding bytes

impl ScratchEdgeBuf {
    pub fn buf_mut<BD: BitDepth>(&mut self) -> &mut [BD::Pixel; SCRATCH_EDGE_LEN] {
        mut_from_prefix(&mut self.0)
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(16))] // Over-aligned for 8bpc (needs to be `align(8)` for 8bpc, `align(16)` for 16bpc).
pub struct ScratchPalBuf([u8; 8 * 3 * 2]); /* [3 plane][8 palette_idx] */

impl ScratchPalBuf {
    pub fn buf<BD: BitDepth>(&self) -> &[[BD::Pixel; 8]; 3] {
        ref_from_prefix(&self.0)
    }

    pub fn buf_mut<BD: BitDepth>(&mut self) -> &mut [[BD::Pixel; 8]; 3] {
        mut_from_prefix(&mut self.0)
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct ScratchInterIntraEdgePal {
    pub interintra: ScratchInterIntraBuf,
    pub edge: ScratchEdgeBuf,
    pub pal: ScratchPalBuf,

    /// For `Pod`, so there's no implicit padding.
    _padding: [u8; 16],
}

pub const SCRATCH_AC_TXTP_LEN: usize = 32 * 32;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C, align(64))]
pub struct ScratchAcTxtpMap([u8; SCRATCH_AC_TXTP_LEN * 2]);

impl ScratchAcTxtpMap {
    pub fn ac_mut(&mut self) -> &mut [i16; SCRATCH_AC_TXTP_LEN] {
        mut_from_prefix(&mut self.0)
    }

    pub fn txtp_map(&self) -> &[TxfmType; SCRATCH_AC_TXTP_LEN] {
        ref_from_prefix(&self.0)
    }

    pub fn txtp_map_mut(&mut self) -> &mut [TxfmType; SCRATCH_AC_TXTP_LEN] {
        mut_from_prefix(&mut self.0)
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct ScratchInterIntra {
    pub levels_pal: ScratchLevelsPal,
    pub ac_txtp_map: ScratchAcTxtpMap,
    pub pal_idx_y: [u8; 32 * 64],
    pub pal_idx_uv: [u8; 64 * 64], // also used as pre-pack scratch buffer
    pub interintra_edge_pal: ScratchInterIntraEdgePal,
}

// Larger of the two between `ScratchInter` and `ScratchInterIntra`.
const SCRATCH_SIZE: usize = mem::size_of::<ScratchInter>();
// align(64): the accessors below view-cast these bytes as
// `ScratchInter` / `ScratchInterIntra`, so the buffer must carry their
// alignment AS A TYPE PROPERTY. While this lived inline in
// `Rav1dTaskContext` the alignment held incidentally via field offset;
// as a `Box` payload the type's own alignment is all the allocator
// honors (`try_zeroed_box` uses `Layout::new::<Self>()`), and
// the casts fail with an alignment error without it. The asserts pin the
// requirement to the actual view types.
#[derive(Zeroable)]
#[repr(C, align(64))]
pub struct TaskContextScratch([u8; SCRATCH_SIZE]);

const _: () = assert!(mem::align_of::<TaskContextScratch>() >= mem::align_of::<ScratchInter>());
const _: () =
    assert!(mem::align_of::<TaskContextScratch>() >= mem::align_of::<ScratchInterIntra>());

/// The three scratch buffers `src/recon.rs` hands to
/// [`Rav1dPictureDataComponent::wrap_buf`], which requires a
/// [`RAV1D_PICTURE_ALIGNMENT`]-aligned start.
///
/// Under `c-ffi` that path is zero-copy: it keeps this pointer and
/// `ExternalAsMutPtr::as_mut_ptr` `assume`s the alignment, so losing an
/// `align(64)` here would be unsound, not merely slow. It is a `#[repr]`
/// attribute on a private type, one edit away from silently disappearing — so
/// pin it at compile time rather than leaving it to the runtime `assert!` in
/// `wrap_buf`, which only fires in a build that has `c-ffi` on AND reaches the
/// call.
///
/// Every accessor (`ScratchEmuEdge::buf_mut`, `ScratchLapInter::lap_mut`,
/// `ScratchInterIntraBuf::buf_mut`) returns a `mut_from_prefix` of the type's
/// own bytes, i.e. offset 0, so the type's alignment IS the buffer's.
///
/// [`Rav1dPictureDataComponent::wrap_buf`]: crate::include::dav1d::picture::Rav1dPictureDataComponent::wrap_buf
/// [`RAV1D_PICTURE_ALIGNMENT`]: crate::include::dav1d::picture::DAV1D_PICTURE_ALIGNMENT
const _: () = {
    use crate::include::dav1d::picture::DAV1D_PICTURE_ALIGNMENT as PIC_ALIGN;
    assert!(mem::align_of::<ScratchEmuEdge>() >= PIC_ALIGN);
    assert!(mem::align_of::<ScratchLapInter>() >= PIC_ALIGN);
    assert!(mem::align_of::<ScratchInterIntraBuf>() >= PIC_ALIGN);
    // …and the containers that place them, since `repr(C)` field offsets are
    // only 64-aligned while the enclosing type is.
    assert!(mem::align_of::<ScratchInter>() >= PIC_ALIGN);
    assert!(mem::align_of::<ScratchInterIntraEdgePal>() >= PIC_ALIGN);
    assert!(mem::align_of::<ScratchInterIntra>() >= PIC_ALIGN);
    assert!(mem::align_of::<TaskContextScratch>() >= PIC_ALIGN);
};

impl TaskContextScratch {
    pub fn inter_mut(&mut self) -> &mut ScratchInter {
        mut_from_prefix(&mut self.0)
    }

    pub fn inter_intra(&self) -> &ScratchInterIntra {
        ref_from_prefix(&self.0)
    }

    pub fn inter_intra_mut(&mut self) -> &mut ScratchInterIntra {
        mut_from_prefix(&mut self.0)
    }
}

#[derive(Default)]
#[repr(C)]
pub struct Rav1dTaskContextFrameThread {
    pub pass: c_int,
}

#[repr(C)]
pub(crate) struct Rav1dTaskContextTaskThread {
    pub cond: Condvar,
    pub ttd: Arc<TaskThreadData>,
    pub flushed: RelaxedAtomic<bool>,
    pub die: RelaxedAtomic<bool>,
    pub c: Mutex<Option<Arc<Rav1dContext>>>,
}

impl Rav1dTaskContextTaskThread {
    pub(crate) fn new(ttd: Arc<TaskThreadData>) -> Self {
        Self {
            cond: Condvar::new(),
            ttd,
            flushed: Default::default(),
            die: Default::default(),
            c: Default::default(),
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Bxy {
    pub x: c_int,
    pub y: c_int,
}

#[repr(C)]
pub(crate) struct Rav1dTaskContext {
    pub ts: usize, // Index into `f.ts`
    pub b: Bxy,
    pub l: BlockContext,
    pub a: usize, // Offset into `f.a`
    pub rt: RefmvsTile,
    pub cf: Cf,
    pub al_pal: AlPal,
    pub pal_sz_uv: [[u8; 32]; 2], /* [2 a/l][32 bx4/by4] */
    /// Boxed: at ~250 KB this is 89 % of the struct, and an inline field
    /// forces every construction site to materialize it on the stack —
    /// `rav1d_open`'s frame reserved the full-size slot even on branches
    /// that never construct it, and every worker thread parked ~250 KB of
    /// its stack for its lifetime (issue #15). One zeroed heap allocation
    /// (mmap-class; no small-object fragmentation) built directly in
    /// place by bytemuck — no stack temporary exists at any point.
    pub scratch: Box<TaskContextScratch>,

    /// This worker's own reconstruction band — see
    /// [`crate::src::owned_recon`]. Reached through `&mut Rav1dTaskContext`,
    /// which is what makes `&mut [u8]` obtainable in every recon signature and
    /// therefore makes the borrow tracker unnecessary on the recon path. The
    /// buffers cannot live on `Rav1dFrameData`: tile tasks reach that through
    /// `fc.data.try_read()`, a SHARED reference, whose only expressible
    /// mutation is interior — i.e. the tracker (PR #481 §6).
    pub recon_band: crate::src::owned_recon::ReconBand,
    #[cfg(all(
        target_arch = "x86_64",
        feature = "bitdepth_8",
        not(use_asm),
        not(feature = "__simd_test")
    ))]
    pub cdef_strip: crate::src::cdef_apply::CdefStripScratch,

    pub warpmv: Rav1dWarpedMotionParams,
    /// Index into the relevant `Rav1dFrameContext::lf.mask` array.
    pub lf_mask: Option<usize>,
    pub top_pre_cdef_toggle: c_int,
    pub cur_sb_cdef_idx: usize, // index into `Rav1dFrameContext::lf.mask.cdef_idx`
    // for chroma sub8x8, we need to know the filter for all 4 subblocks in
    // a 4x4 area, but the top/left one can go out of cache already, so this
    // keeps it accessible
    pub tl_4x4_filter: Filter2d,
    pub frame_thread: Rav1dTaskContextFrameThread,
    pub task_thread: Arc<Rav1dTaskContextTaskThread>,
}

impl Rav1dTaskContext {
    pub(crate) fn new(task_thread: Arc<Rav1dTaskContextTaskThread>) -> Self {
        Self {
            ts: Default::default(),
            b: Default::default(),
            l: Default::default(),
            a: Default::default(),
            rt: Default::default(),
            cf: Zeroable::zeroed(),
            al_pal: Zeroable::zeroed(),
            pal_sz_uv: Default::default(),
            scratch: bytemuck::allocation::try_zeroed_box::<TaskContextScratch>()
                .expect("OOM allocating 250 KB task-context scratch"),
            recon_band: Default::default(),
            #[cfg(all(
                target_arch = "x86_64",
                feature = "bitdepth_8",
                not(use_asm),
                not(feature = "__simd_test")
            ))]
            cdef_strip: Default::default(),
            warpmv: Default::default(),
            lf_mask: Default::default(),
            top_pre_cdef_toggle: Default::default(),
            cur_sb_cdef_idx: Default::default(),
            tl_4x4_filter: Default::default(),
            frame_thread: Default::default(),
            task_thread,
        }
    }
}

#[cfg(test)]
mod task_ctx_size {
    use super::*;

    /// `Rav1dTaskContext` is constructed by value in `rav1d_open` (the
    /// single-threaded branch reserves its frame slot even when not
    /// taken) and lives as a stack local on every worker thread, so its
    /// `size_of` is a stack-usage contract for every embedder (issue
    /// #15: 281,344 B before `scratch` was boxed; zenavif/zenmetrics
    /// needed 32 MB rayon stacks). Keep it small.
    #[test]
    fn task_context_stays_stack_light() {
        use core::mem::size_of;
        let sz = size_of::<Rav1dTaskContext>();
        eprintln!("Rav1dTaskContext = {sz}");
        assert!(
            sz < 48 * 1024,
            "Rav1dTaskContext grew to {sz} B — inline buffers belong in \
             `scratch`-style zeroed boxes (see issue #15)"
        );
    }
}
