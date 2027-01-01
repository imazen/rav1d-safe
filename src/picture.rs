#![deny(unsafe_op_in_unsafe_fn)]

use crate::include::dav1d::common::Rav1dDataProps;
use crate::include::dav1d::dav1d::Rav1dEventFlags;
use crate::include::dav1d::headers::DRav1d;
use crate::include::dav1d::headers::Dav1dFrameHeader;
use crate::include::dav1d::headers::Dav1dITUTT35;
use crate::include::dav1d::headers::Dav1dSequenceHeader;
use crate::include::dav1d::headers::Rav1dContentLightLevel;
use crate::include::dav1d::headers::Rav1dFrameHeader;
use crate::include::dav1d::headers::Rav1dITUTT35;
use crate::include::dav1d::headers::Rav1dMasteringDisplay;
use crate::include::dav1d::headers::Rav1dPixelLayout;
use crate::include::dav1d::headers::Rav1dSequenceHeader;
#[cfg(use_c_ffi)]
use crate::include::dav1d::picture::Dav1dPicture;
#[cfg(use_c_ffi)]
use crate::include::dav1d::picture::RAV1D_PICTURE_ALIGNMENT;
use crate::include::dav1d::picture::Rav1dPicture;
use crate::include::dav1d::picture::Rav1dPictureParameters;
use crate::include::dav1d::picture::{PictureThreading, Rav1dPicAllocator};
#[cfg(use_c_ffi)]
use crate::src::error::Dav1dResult;
use crate::src::error::Rav1dError::{EGeneric, ENOMEM};
use crate::src::error::Rav1dResult;
use crate::src::internal::Rav1dFrameContext;
use crate::src::internal::Rav1dFrameData;
use crate::src::log::Rav1dLog as _;
use crate::src::log::Rav1dLogger;
#[cfg(use_c_ffi)]
use crate::src::mem::{MemPool, PictureBudget, PictureReservation};
#[cfg(use_c_ffi)]
use crate::src::send_sync_non_null::SendSyncNonNull;
use bitflags::bitflags;
#[cfg(use_c_ffi)]
#[allow(non_camel_case_types)]
type ptrdiff_t = isize;
use crate::src::sync::Mutex;
use std::ffi::c_int;
#[cfg(use_c_ffi)]
use std::ffi::c_void;
#[cfg(use_c_ffi)]
use std::ptr;
#[cfg(use_c_ffi)]
use std::ptr::NonNull;
#[cfg(use_c_ffi)]
use std::ptr::fn_addr_eq;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PictureFlags(u8);

bitflags! {
    impl PictureFlags: u8 {
        const NEW_SEQUENCE = 1 << 0;
        const NEW_OP_PARAMS_INFO = 1 << 1;
        const NEW_TEMPORAL_UNIT = 1 << 2;
    }
}

impl From<PictureFlags> for Rav1dEventFlags {
    fn from(value: PictureFlags) -> Self {
        // [`Rav1dEventFlags`] just has one extra flag vs. [`PictureFlags`],
        // which this just truncates off.
        // Otherwise the values are the same so we can convert the bits.
        Self::from_bits_truncate(value.bits())
    }
}

#[derive(Clone, Default)]
#[repr(C)]
pub(crate) struct Rav1dThreadPicture {
    pub p: Rav1dPicture,
    pub visible: bool,
    /// This can be set for inter frames, non-key intra frames,
    /// or for invisible keyframes that have not yet been made visible
    /// using the show-existing-frame mechanism.
    pub showable: bool,
    pub flags: PictureFlags,
    /// `[0]`: block data (including segmentation map and motion vectors)
    /// `[1]`: pixel data
    pub progress: Option<Arc<[AtomicU32; 2]>>,
}

#[cfg(use_c_ffi)]
struct MemPoolBuf<T> {
    /// This is an [`Arc`] because a [`Rav1dPicture`] can outlive
    /// its [`Rav1dContext`], and that's how the API was designed.
    /// If it were changed to require [`Rav1dContext`] to outlive
    /// any [`Rav1dPicture`]s it creates (a reasonable API I think,
    /// and easy to do with Rust lifetimes), then we wouldn't need
    /// the [`Arc`] here.  But it's not the round-tripping through C
    /// that requires this, just how the API was designed.
    pool: Arc<MemPool<T>>,
    buf: Vec<T>,
    /// Declared after `buf` so the backing buffer is freed before the
    /// reservation releases its charge on drop/unwind.
    reservation: Option<PictureReservation>,
}

impl Rav1dPictureParameters {
    pub fn pic_len(&self, [y_stride, uv_stride]: [isize; 2]) -> Rav1dResult<[usize; 2]> {
        let ss_ver = (self.layout == Rav1dPixelLayout::I420) as u8;
        let aligned_h = self.h as usize + 127 & !127;
        let y_sz = y_stride
            .unsigned_abs()
            .checked_mul(aligned_h)
            .ok_or(ENOMEM)?;
        let uv_sz = uv_stride
            .unsigned_abs()
            .checked_mul(aligned_h >> ss_ver)
            .ok_or(ENOMEM)?;
        Ok([y_sz, uv_sz])
    }
}

/// # Safety
///
/// * `p_c` must be from a `&mut Dav1dPicture`.
#[cfg(use_c_ffi)]
unsafe extern "C" fn dav1d_default_picture_alloc(
    p_c: *mut Dav1dPicture,
    _cookie: Option<SendSyncNonNull<c_void>>,
) -> Dav1dResult {
    // The public callback has no owning-cookie API. It must work even when
    // function-pointer comparison does not recognize it as the default.
    // SAFETY: The pointer precondition is identical to this callback's.
    unsafe {
        Rav1dPicAllocator::default_picture_alloc_with_pool(p_c, Arc::new(MemPool::new()), None)
    }
    .into()
}

#[cfg(use_c_ffi)]
impl Rav1dPicAllocator {
    /// Allocate using a Rust-owned pool, without encoding its lifetime in a cookie.
    ///
    /// # Safety
    ///
    /// * `p_c` must be from a `&mut Dav1dPicture`.
    pub(crate) unsafe fn default_picture_alloc_with_pool(
        p_c: *mut Dav1dPicture,
        pool: Arc<MemPool<u8>>,
        budget: Option<&Arc<PictureBudget>>,
    ) -> Rav1dResult {
        // Read only the scalar picture parameters so early error returns never
        // touch or double-drop `p_c`'s `RawArc` header fields.
        let p_params = {
            // SAFETY: Guaranteed by safety preconditions.
            let p = unsafe { &(*p_c).p };
            Rav1dPictureParameters {
                w: p.w,
                h: p.h,
                layout: p.layout.try_into().unwrap(),
                bpc: p.bpc.try_into().unwrap(),
            }
        };
        let hbd = (p_params.bpc > 8) as c_int;
        let aligned_w = p_params.w + 127 & !127;
        let has_chroma = p_params.layout != Rav1dPixelLayout::I400;
        let ss_hor = (p_params.layout != Rav1dPixelLayout::I444) as c_int;
        let mut y_stride = (aligned_w << hbd) as ptrdiff_t;
        let mut uv_stride = if has_chroma { y_stride >> ss_hor } else { 0 };
        if y_stride & 1023 == 0 {
            y_stride += RAV1D_PICTURE_ALIGNMENT as isize;
        }
        if uv_stride & 1023 == 0 && has_chroma {
            uv_stride += RAV1D_PICTURE_ALIGNMENT as isize;
        }
        let stride = [y_stride, uv_stride];
        let [y_sz, uv_sz] = p_params.pic_len(stride)?;
        let pic_size = uv_sz
            .checked_mul(2)
            .and_then(|uv| y_sz.checked_add(uv))
            .ok_or(ENOMEM)?;
        // Reserve alignment slack (up to `RAV1D_PICTURE_ALIGNMENT - 1` bytes)
        // plus a full `RAV1D_PICTURE_ALIGNMENT` (64 bytes) of trailing padding
        // after `pic_size`, matching dav1d's `dav1d_alloc_aligned(pic_size +
        // DAV1D_PICTURE_ALIGNMENT, DAV1D_PICTURE_ALIGNMENT)` contract.
        // AVX2/NEON loop-restoration (SGR/Wiener) and MC kernels vector-read
        // into that trailing 64-byte padding on the last row of the last plane.
        let pic_cap = pic_size
            .checked_add(2 * RAV1D_PICTURE_ALIGNMENT)
            .ok_or(ENOMEM)?;
        // Reserve the complete picture before allocating its backing buffer.
        // The guard rolls back on every subsequent allocation error or unwind.
        let reservation = budget.map(|budget| budget.reserve(pic_cap)).transpose()?;
        let buf = if reservation.is_some() {
            let mut buf = Vec::new();
            buf.try_reserve_exact(pic_cap).map_err(|_| ENOMEM)?;
            buf.resize(pic_cap, 0);
            buf
        } else {
            pool.pop_init(pic_cap, 0).map_err(|_| ENOMEM)?
        };
        // We have to `Box` this because `Dav1dPicture::allocator_data` is only 8 bytes.
        let mut buf = Box::new(MemPoolBuf {
            pool,
            buf,
            reservation,
        });
        let data = &mut buf.buf[..pic_cap];
        // SAFETY: `Rav1dPicAllocator::alloc_picture_callback` requires that these are `RAV1D_PICTURE_ALIGNMENT`-aligned.
        let align_offset = data.as_ptr().align_offset(RAV1D_PICTURE_ALIGNMENT);
        let data = &mut data[align_offset..][..pic_size];

        let (data0, data12) = data.split_at_mut(y_sz);
        let (data1, data2) = data12.split_at_mut(uv_sz);
        // Note that `data[1]` and `data[2]`
        // were previously null instead of an empty slice when `!has_chroma`,
        // but this way is simpler and more uniform, especially when we move to slices.
        let data = [data0, data1, data2].map(|data| {
            if data.is_empty() {
                ptr::null_mut()
            } else {
                data.as_mut_ptr().cast()
            }
        });

        // SAFETY: Guaranteed by safety preconditions.
        let p_c = unsafe { &mut *p_c };
        p_c.stride = stride;
        p_c.data = data.map(NonNull::new);
        p_c.allocator_data = Some(SendSyncNonNull::from_box(buf).cast::<c_void>());

        Ok(())
    }
}

/// # Safety
///
/// * `p` is from a `&mut Dav1dPicture` initialized by the default allocation helper.
#[cfg(use_c_ffi)]
unsafe extern "C" fn dav1d_default_picture_release(
    p: *mut Dav1dPicture,
    _cookie: Option<SendSyncNonNull<c_void>>,
) {
    // SAFETY: Guaranteed by safety preconditions.
    let p = unsafe { &mut *p };
    let buf = p.allocator_data.unwrap().cast::<MemPoolBuf<u8>>();
    // SAFETY: The default helper stores SendSyncNonNull::from_box of a
    // Box<MemPoolBuf<u8>> in allocator_data. Both the public callback and the
    // pooled Rust allocation path use that helper and this release callback.
    let buf = unsafe { buf.into_box() };
    let MemPoolBuf {
        pool,
        buf,
        reservation,
    } = *buf;
    if reservation.is_none() {
        pool.push(buf);
    } else {
        drop(buf);
        drop(reservation);
    }
}

#[cfg(use_c_ffi)]
impl Default for Rav1dPicAllocator {
    fn default() -> Self {
        Self {
            cookie: None,
            default_pool: Some(Arc::new(MemPool::new())),
            budget: None,
            // SAFETY: `dav1d_default_picture_alloc` requires `p_c` be from a `&mut Dav1dPicture`,
            // `Self::alloc_picture_callback` safety preconditions guarantee that.
            alloc_picture_callback: dav1d_default_picture_alloc,
            // SAFETY: `dav1d_default_picture_release` requires `p` be from a `&mut Dav1dPicture`
            // initialized by `dav1d_default_picture_alloc`.
            // Since these `fn`s are private and we only use them here, that is guaranteed.
            release_picture_callback: dav1d_default_picture_release,
        }
    }
}

#[cfg(use_c_ffi)]
impl Rav1dPicAllocator {
    pub fn is_default(&self) -> bool {
        if self.default_pool.is_some() {
            return true;
        }
        // Recognition of callbacks imported from C only enables pool reuse.
        // False negatives are permitted by fn_addr_eq: the public callback
        // still allocates correctly without this optimization. Do not assert
        // equal results for independently compared allocation/release pointers.
        let alloc = fn_addr_eq(
            self.alloc_picture_callback,
            dav1d_default_picture_alloc
                as unsafe extern "C" fn(
                    *mut Dav1dPicture,
                    Option<SendSyncNonNull<c_void>>,
                ) -> Dav1dResult,
        );
        let release = fn_addr_eq(
            self.release_picture_callback,
            dav1d_default_picture_release
                as unsafe extern "C" fn(*mut Dav1dPicture, Option<SendSyncNonNull<c_void>>),
        );
        alloc && release
    }
}

fn picture_alloc_with_edges(
    logger: &Option<Rav1dLogger>,
    p: &mut Rav1dPicture,
    w: c_int,
    h: c_int,
    seq_hdr: Option<Arc<DRav1d<Rav1dSequenceHeader, Dav1dSequenceHeader>>>,
    frame_hdr: Option<Arc<DRav1d<Rav1dFrameHeader, Dav1dFrameHeader>>>,
    bpc: u8,
    p_allocator: &Rav1dPicAllocator,
    threading: Option<PictureThreading>,
) -> Rav1dResult {
    if p.data.is_some() {
        writeln!(logger, "Picture already allocated!",);
        return Err(EGeneric);
    }
    assert!(bpc > 0 && bpc <= 16);
    let mut pic = p_allocator.alloc_picture_data(w, h, seq_hdr.unwrap(), frame_hdr)?;
    if let Some(threading) = threading {
        // A fresh allocation owns this Arc exclusively. Publish the policy and
        // tracker mapping before returning any picture or reference to workers.
        let data = Arc::get_mut(pic.data.as_mut().expect("allocated picture data"))
            .expect("new picture data must be uniquely owned");
        for plane in &mut data.data {
            plane.set_threading_policy(threading);
        }
    }
    *p = pic;

    Ok(())
}

pub fn rav1d_picture_copy_props(
    p: &mut Rav1dPicture,
    content_light: Option<Arc<Rav1dContentLightLevel>>,
    mastering_display: Option<Arc<Rav1dMasteringDisplay>>,
    itut_t35: Arc<DRav1d<Box<[Rav1dITUTT35]>, Box<[Dav1dITUTT35]>>>,
    props: Rav1dDataProps,
) {
    p.m = props;
    p.content_light = content_light;
    p.mastering_display = mastering_display;
    p.itut_t35 = itut_t35;
}

// itut_t35 was taken out of the c.itut_t35 originally, but that violates Rust
// borrowing rules so we need to pass it to this function explicitly.
pub(crate) fn rav1d_thread_picture_alloc(
    fc: &[Rav1dFrameContext],
    threads: usize,
    logger: &Option<Rav1dLogger>,
    allocator: &Rav1dPicAllocator,
    content_light: Option<Arc<Rav1dContentLightLevel>>,
    mastering_display: Option<Arc<Rav1dMasteringDisplay>>,
    output_invisible_frames: bool,
    max_spatial_id: u8,
    frame_flags: &mut PictureFlags,
    f: &mut Rav1dFrameData,
    bpc: u8,
    itut_t35: Arc<Mutex<Vec<Rav1dITUTT35>>>,
) -> Rav1dResult {
    let p = &mut f.sr_cur;
    let have_frame_mt = fc.len() > 1;
    let frame_hdr = &***f.frame_hdr.as_ref().unwrap();
    picture_alloc_with_edges(
        logger,
        &mut p.p,
        frame_hdr.size.width[1],
        frame_hdr.size.height,
        f.seq_hdr.clone(),
        f.frame_hdr.clone(),
        bpc,
        allocator,
        Some(PictureThreading::new(
            threads,
            frame_hdr.tiling.cols as usize * frame_hdr.tiling.rows as usize,
        )),
    )?;

    rav1d_picture_copy_props(
        &mut p.p,
        content_light,
        mastering_display,
        Rav1dITUTT35::to_immut(itut_t35),
        f.tiles[0].data.m.clone(),
    );

    // Don't clear these flags from `c.frame_flags` if the frame is not going to be output.
    // This way they will be added to the next visible frame too.
    let flags_mask = if (frame_hdr.show_frame != 0 || output_invisible_frames)
        && max_spatial_id == frame_hdr.spatial_id
    {
        PictureFlags::empty()
    } else {
        PictureFlags::NEW_SEQUENCE | PictureFlags::NEW_OP_PARAMS_INFO
    };
    p.flags = *frame_flags;
    *frame_flags &= flags_mask;
    p.visible = frame_hdr.show_frame != 0;
    p.showable = frame_hdr.showable_frame != 0;
    p.progress = if have_frame_mt {
        Some(Default::default())
    } else {
        None
    };
    Ok(())
}

pub(crate) fn rav1d_picture_alloc_copy(
    logger: &Option<Rav1dLogger>,
    dst: &mut Rav1dPicture,
    w: c_int,
    src: &Rav1dPicture,
) -> Rav1dResult {
    picture_alloc_with_edges(
        logger,
        dst,
        w,
        src.p.h,
        src.seq_hdr.clone(),
        src.frame_hdr.clone(),
        src.p.bpc,
        &src.data.as_ref().unwrap().allocator,
        src.data.as_ref().unwrap().data[0].threading_policy(),
    )?;

    rav1d_picture_copy_props(
        dst,
        src.content_light.clone(),
        src.mastering_display.clone(),
        src.itut_t35.clone(),
        src.m.clone(),
    );
    dst.show_existing_frame = src.show_existing_frame;
    Ok(())
}
