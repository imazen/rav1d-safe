#![cfg_attr(not(use_asm), forbid(unsafe_code))]
use crate::include::common::bitdepth::AsPrimitive;
use crate::include::common::bitdepth::BitDepth;
use crate::include::common::bitdepth::DynEntry;
use crate::include::common::bitdepth::DynPixel;
use crate::include::common::bitdepth::DynScaling;
use crate::include::common::intops::iclip;
use crate::include::dav1d::headers::Dav1dFilmGrainData;
use crate::include::dav1d::headers::Rav1dFilmGrainData;
use crate::include::dav1d::headers::Rav1dPixelLayoutSubSampled;
use crate::include::dav1d::picture::PicOffset;
use crate::include::dav1d::picture::Rav1dPictureDataComponent;
use crate::src::cpu::CpuFlags;
use crate::src::enum_map::DefaultValue;
use crate::src::enum_map::enum_map;
use crate::src::enum_map::enum_map_ty;
use crate::src::ffi_safe::FFISafe;
use crate::src::internal::GrainLut;
use crate::src::strided::Strided as _;
use crate::src::tables::dav1d_gaussian_sequence;
use crate::src::wrap_fn_ptr::wrap_fn_ptr;
#[allow(non_camel_case_types)]
type intptr_t = isize;
#[allow(non_camel_case_types)]
type ptrdiff_t = isize;
use std::cmp;
use std::ffi::c_int;
use std::ffi::c_uint;
use std::mem;
use std::ops::Add;
use std::ops::Shl;
use std::ops::Shr;
#[cfg(use_asm)]
use std::ptr;

#[cfg(all(use_asm, not(any(target_arch = "riscv64", target_arch = "riscv32"))))]
use crate::include::common::bitdepth::bd_fn;

pub const GRAIN_WIDTH: usize = 82;
pub const GRAIN_HEIGHT: usize = 73;

pub const FG_BLOCK_SIZE: usize = 32;

const SUB_GRAIN_WIDTH: usize = 44;
const SUB_GRAIN_HEIGHT: usize = 38;

wrap_fn_ptr!(pub unsafe extern "C" fn generate_grain_y(
    buf: *mut GrainLut<DynEntry>,
    data: &Dav1dFilmGrainData,
    bitdepth_max: c_int,
) -> ());

impl generate_grain_y::Fn {
    #[allow(dead_code)]
    pub fn call<BD: BitDepth>(
        &self,
        buf: &mut GrainLut<BD::Entry>,
        data: &Rav1dFilmGrainData,
        bd: BD,
    ) {
        crate::cfg_if! {
            if #[cfg(use_asm)] {
                let buf = ptr::from_mut(buf).cast();
                let data = &data.clone().into();
                let bd = bd.into_c();
                // SAFETY: Fallback `fn generate_grain_y_rust` is safe; asm is supposed to do the same.
                unsafe { self.get()(buf, data, bd) }
            } else {
                generate_grain_y_direct::<BD>(buf, data, bd)
            }
        }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn generate_grain_uv(
    buf: *mut GrainLut<DynEntry>,
    buf_y: *const GrainLut<DynEntry>,
    data: &Dav1dFilmGrainData,
    uv: intptr_t,
    bitdepth_max: c_int,
) -> ());

impl generate_grain_uv::Fn {
    #[allow(dead_code)]
    pub fn call<BD: BitDepth>(
        &self,
        layout: Rav1dPixelLayoutSubSampled,
        buf: &mut GrainLut<BD::Entry>,
        buf_y: &GrainLut<BD::Entry>,
        data: &Rav1dFilmGrainData,
        is_uv: bool,
        bd: BD,
    ) {
        crate::cfg_if! {
            if #[cfg(use_asm)] {
                let _ = layout;
                let buf = ptr::from_mut(buf).cast();
                let buf_y = ptr::from_ref(buf_y).cast();
                let data = &data.clone().into();
                let uv = is_uv.into();
                let bd = bd.into_c();
                // SAFETY: Fallback `fn generate_grain_uv_rust` is safe; asm is supposed to do the same.
                unsafe { self.get()(buf, buf_y, data, uv, bd) }
            } else {
                generate_grain_uv_direct::<BD>(layout, buf, buf_y, data, is_uv, bd)
            }
        }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn fgy_32x32xn(
    dst_row_ptr: *mut DynPixel,
    src_row_ptr: *const DynPixel,
    stride: ptrdiff_t,
    data: &Dav1dFilmGrainData,
    pw: usize,
    scaling: *const DynScaling,
    grain_lut: *const GrainLut<DynEntry>,
    bh: c_int,
    row_num: c_int,
    bitdepth_max: c_int,
    _dst_row: *const FFISafe<PicOffset>,
    _src_src: *const FFISafe<PicOffset>,
) -> ());

impl fgy_32x32xn::Fn {
    #[allow(dead_code)]
    pub fn call<BD: BitDepth>(
        &self,
        dst: &Rav1dPictureDataComponent,
        src: &Rav1dPictureDataComponent,
        data: &Rav1dFilmGrainData,
        pw: usize,
        scaling: &BD::Scaling,
        grain_lut: &GrainLut<BD::Entry>,
        bh: usize,
        row_num: usize,
        bd: BD,
    ) {
        crate::cfg_if! {
            if #[cfg(use_asm)] {
                let row_strides = (row_num * FG_BLOCK_SIZE) as isize;
                let dst_row = dst.with_offset::<BD>() + row_strides * dst.pixel_stride::<BD>();
                let src_row = src.with_offset::<BD>() + row_strides * src.pixel_stride::<BD>();
                let dst_row_ptr = dst_row.as_mut_ptr::<BD>().cast();
                let src_row_ptr = src_row.as_ptr::<BD>().cast();
                let stride = dst.stride();
                let data = &data.clone().into();
                let scaling = ptr::from_ref(scaling).cast();
                let grain_lut = ptr::from_ref(grain_lut).cast();
                let bh = bh as c_int;
                let row_num = row_num as c_int;
                let bd = bd.into_c();
                let dst_row = FFISafe::new(&dst_row);
                let src_row = FFISafe::new(&src_row);
                // SAFETY: Fallback `fn fgy_32x32xn_rust` is safe; asm is supposed to do the same.
                unsafe {
                    self.get()(
                        dst_row_ptr,
                        src_row_ptr,
                        stride,
                        data,
                        pw,
                        scaling,
                        grain_lut,
                        bh,
                        row_num,
                        bd,
                        dst_row,
                        src_row,
                    )
                }
            } else {
                fgy_32x32xn_direct::<BD>(dst, src, data, pw, scaling, grain_lut, bh, row_num, bd)
            }
        }
    }
}

wrap_fn_ptr!(pub unsafe extern "C" fn fguv_32x32xn(
    dst_row_ptr: *mut DynPixel,
    src_row_ptr: *const DynPixel,
    stride: ptrdiff_t,
    data: &Dav1dFilmGrainData,
    pw: usize,
    scaling: *const DynScaling,
    grain_lut: *const GrainLut<DynEntry>,
    bh: c_int,
    row_num: c_int,
    luma_row_ptr: *const DynPixel,
    luma_stride: ptrdiff_t,
    uv_pl: c_int,
    is_id: c_int,
    bitdepth_max: c_int,
    _dst_row: *const FFISafe<PicOffset>,
    _src_row: *const FFISafe<PicOffset>,
    _luma_row: *const FFISafe<PicOffset>,
) -> ());

impl fguv_32x32xn::Fn {
    #[allow(dead_code)]
    pub fn call<BD: BitDepth>(
        &self,
        layout: Rav1dPixelLayoutSubSampled,
        dst: &Rav1dPictureDataComponent,
        src: &Rav1dPictureDataComponent,
        data: &Rav1dFilmGrainData,
        pw: usize,
        scaling: &BD::Scaling,
        grain_lut: &GrainLut<BD::Entry>,
        bh: usize,
        row_num: usize,
        luma: &Rav1dPictureDataComponent,
        is_uv: bool,
        is_id: bool,
        bd: BD,
    ) {
        crate::cfg_if! {
            if #[cfg(use_asm)] {
                let ss_y = (layout == Rav1dPixelLayoutSubSampled::I420) as usize;
                let row_strides = (row_num * FG_BLOCK_SIZE) as isize;
                let dst_row = dst.with_offset::<BD>() + (row_strides * dst.pixel_stride::<BD>() >> ss_y);
                let src_row = src.with_offset::<BD>() + (row_strides * src.pixel_stride::<BD>() >> ss_y);
                let dst_row_ptr = dst_row.as_mut_ptr::<BD>().cast();
                let src_row_ptr = src_row.as_ptr::<BD>().cast();
                let stride = dst.stride();
                let data = &data.clone().into();
                let scaling = (scaling as *const BD::Scaling).cast();
                let grain_lut = (grain_lut as *const GrainLut<BD::Entry>).cast();
                let bh = bh as c_int;
                let row_num = row_num as c_int;
                let luma_row = luma.with_offset::<BD>() + (row_strides * luma.pixel_stride::<BD>());
                let luma_row_ptr = luma_row.as_ptr::<BD>().cast();
                let luma_stride = luma.stride();
                let uv_pl = is_uv as c_int;
                let is_id = is_id as c_int;
                let bd = bd.into_c();
                let dst_row = FFISafe::new(&dst_row);
                let src_row = FFISafe::new(&src_row);
                let luma_row = FFISafe::new(&luma_row);
                // SAFETY: Fallback `fn fguv_32x32xn_rust` is safe; asm is supposed to do the same.
                unsafe {
                    self.get()(
                        dst_row_ptr,
                        src_row_ptr,
                        stride,
                        data,
                        pw,
                        scaling,
                        grain_lut,
                        bh,
                        row_num,
                        luma_row_ptr,
                        luma_stride,
                        uv_pl,
                        is_id,
                        bd,
                        dst_row,
                        src_row,
                        luma_row,
                    )
                }
            } else {
                fguv_32x32xn_direct::<BD>(layout, dst, src, data, pw, scaling, grain_lut, bh, row_num, luma, is_uv, is_id, bd)
            }
        }
    }
}

/// Direct dispatch for generate_grain_y - bypasses function pointer table.
#[cfg(not(use_asm))]
fn generate_grain_y_direct<BD: BitDepth>(
    buf: &mut GrainLut<BD::Entry>,
    data: &Rav1dFilmGrainData,
    bd: BD,
) {
    #[cfg(target_arch = "x86_64")]
    if crate::src::safe_simd::filmgrain::generate_grain_y_dispatch::<BD>(buf, data, bd) {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::src::safe_simd::filmgrain_arm::generate_grain_y_dispatch::<BD>(buf, data, bd) {
        return;
    }

    // Scalar fallback
    #[allow(unreachable_code)]
    generate_grain_y_rust(buf, data, bd);
}

/// Direct dispatch for generate_grain_uv - bypasses function pointer table.
#[cfg(not(use_asm))]
fn generate_grain_uv_direct<BD: BitDepth>(
    layout: Rav1dPixelLayoutSubSampled,
    buf: &mut GrainLut<BD::Entry>,
    buf_y: &GrainLut<BD::Entry>,
    data: &Rav1dFilmGrainData,
    is_uv: bool,
    bd: BD,
) {
    #[cfg(target_arch = "x86_64")]
    if crate::src::safe_simd::filmgrain::generate_grain_uv_dispatch::<BD>(
        layout, buf, buf_y, data, is_uv, bd,
    ) {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::src::safe_simd::filmgrain_arm::generate_grain_uv_dispatch::<BD>(
        layout, buf, buf_y, data, is_uv, bd,
    ) {
        return;
    }

    // Scalar fallback
    #[allow(unreachable_code)]
    {
        let (is_subx, is_suby) = match layout {
            Rav1dPixelLayoutSubSampled::I420 => (true, true),
            Rav1dPixelLayoutSubSampled::I422 => (true, false),
            Rav1dPixelLayoutSubSampled::I444 => (false, false),
        };
        generate_grain_uv_rust(buf, buf_y, data, is_uv, is_subx, is_suby, bd);
    }
}

/// Direct dispatch for fgy_32x32xn - bypasses function pointer table.
#[cfg(not(use_asm))]
fn fgy_32x32xn_direct<BD: BitDepth>(
    dst: &Rav1dPictureDataComponent,
    src: &Rav1dPictureDataComponent,
    data: &Rav1dFilmGrainData,
    pw: usize,
    scaling: &BD::Scaling,
    grain_lut: &GrainLut<BD::Entry>,
    bh: usize,
    row_num: usize,
    bd: BD,
) {
    #[cfg(target_arch = "x86_64")]
    if crate::src::safe_simd::filmgrain::fgy_32x32xn_dispatch::<BD>(
        dst, src, data, pw, scaling, grain_lut, bh, row_num, bd,
    ) {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::src::safe_simd::filmgrain_arm::fgy_32x32xn_dispatch::<BD>(
        dst, src, data, pw, scaling, grain_lut, bh, row_num, bd,
    ) {
        return;
    }

    // Scalar fallback
    #[allow(unreachable_code)]
    {
        let row_strides = (row_num * FG_BLOCK_SIZE) as isize;
        let dst_row = dst.with_offset::<BD>() + row_strides * dst.pixel_stride::<BD>();
        let src_row = src.with_offset::<BD>() + row_strides * src.pixel_stride::<BD>();
        fgy_32x32xn_rust(
            dst_row, src_row, data, pw, scaling, grain_lut, bh, row_num, bd,
        );
    }
}

/// Direct dispatch for fguv_32x32xn - bypasses function pointer table.
#[cfg(not(use_asm))]
fn fguv_32x32xn_direct<BD: BitDepth>(
    layout: Rav1dPixelLayoutSubSampled,
    dst: &Rav1dPictureDataComponent,
    src: &Rav1dPictureDataComponent,
    data: &Rav1dFilmGrainData,
    pw: usize,
    scaling: &BD::Scaling,
    grain_lut: &GrainLut<BD::Entry>,
    bh: usize,
    row_num: usize,
    luma: &Rav1dPictureDataComponent,
    is_uv: bool,
    is_id: bool,
    bd: BD,
) {
    #[cfg(target_arch = "x86_64")]
    if crate::src::safe_simd::filmgrain::fguv_32x32xn_dispatch::<BD>(
        layout, dst, src, data, pw, scaling, grain_lut, bh, row_num, luma, is_uv, is_id, bd,
    ) {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::src::safe_simd::filmgrain_arm::fguv_32x32xn_dispatch::<BD>(
        layout, dst, src, data, pw, scaling, grain_lut, bh, row_num, luma, is_uv, is_id, bd,
    ) {
        return;
    }

    // Scalar fallback
    #[allow(unreachable_code)]
    {
        let ss_y = (layout == Rav1dPixelLayoutSubSampled::I420) as usize;
        let row_strides = (row_num * FG_BLOCK_SIZE) as isize;
        let dst_row = dst.with_offset::<BD>() + (row_strides * dst.pixel_stride::<BD>() >> ss_y);
        let src_row = src.with_offset::<BD>() + (row_strides * src.pixel_stride::<BD>() >> ss_y);
        let luma_row = luma.with_offset::<BD>() + (row_strides * luma.pixel_stride::<BD>());
        let (is_sx, is_sy) = match layout {
            Rav1dPixelLayoutSubSampled::I420 => (true, true),
            Rav1dPixelLayoutSubSampled::I422 => (true, false),
            Rav1dPixelLayoutSubSampled::I444 => (false, false),
        };
        fguv_32x32xn_rust(
            dst_row, src_row, data, pw, scaling, grain_lut, bh, row_num, luma_row, is_uv, is_id,
            is_sx, is_sy, bd,
        );
    }
}

pub struct Rav1dFilmGrainDSPContext {
    pub generate_grain_y: generate_grain_y::Fn,
    pub generate_grain_uv: enum_map_ty!(Rav1dPixelLayoutSubSampled, generate_grain_uv::Fn),
    pub fgy_32x32xn: fgy_32x32xn::Fn,
    pub fguv_32x32xn: enum_map_ty!(Rav1dPixelLayoutSubSampled, fguv_32x32xn::Fn),
}

#[inline]
fn get_random_number(bits: u8, state: &mut c_uint) -> c_int {
    let r = *state;
    let bit = (r ^ (r >> 1) ^ (r >> 3) ^ (r >> 12)) & 1;
    *state = (r >> 1) | bit << 15;

    (*state >> (16 - bits) & ((1 << bits) - 1)) as c_int
}

#[inline]
fn round2<T>(x: T, shift: u8) -> T
where
    T: Add<Output = T> + From<u8> + Shl<u8, Output = T> + Shr<u8, Output = T>,
{
    (x + (T::from(1) << shift >> 1)) >> shift
}

/// For the returned `seed: [c_uint; 2]` array,
/// `seed[0]` contains the current row, and
/// `seed[1]` contains the previous row.
fn row_seed(rows: usize, row_num: usize, data: &Rav1dFilmGrainData) -> [c_uint; 2] {
    let mut seed = [0; 2];
    for (i, seed) in seed.iter_mut().enumerate().take(rows) {
        *seed = data.seed;
        *seed ^= ((((row_num - i) * 37 + 178) & 0xFF) << 8) as c_uint;
        *seed ^= (((row_num - i) * 173 + 105) & 0xFF) as c_uint;
    }
    seed
}

/// # Safety
///
/// Must be called by [`generate_grain_y::Fn::call`].
#[cfg(use_asm)]
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn generate_grain_y_c_erased<BD: BitDepth>(
    buf: *mut GrainLut<DynEntry>,
    data: &Dav1dFilmGrainData,
    bitdepth_max: c_int,
) {
    // SAFETY: Casting back to the original type from the `generate_grain_y::Fn::call`.
    let buf = unsafe { &mut *buf.cast() };
    let data = &data.clone().into();
    let bd = BD::from_c(bitdepth_max);
    generate_grain_y_rust(buf, data, bd)
}

const AR_PAD: usize = 3;

fn generate_grain_y_rust<BD: BitDepth>(
    buf: &mut GrainLut<BD::Entry>,
    data: &Rav1dFilmGrainData,
    bd: BD,
) {
    let bitdepth_min_8 = bd.bitdepth() - 8;
    let mut seed = data.seed;
    let shift = 4 - bitdepth_min_8 + data.grain_scale_shift;
    let grain_ctr = 128 << bitdepth_min_8;
    let grain_min = -grain_ctr;
    let grain_max = grain_ctr - 1;

    for row in &mut buf[..GRAIN_HEIGHT] {
        row[..GRAIN_WIDTH].fill_with(|| {
            let value = get_random_number(11, &mut seed);
            round2(dav1d_gaussian_sequence[value as usize], shift).as_::<BD::Entry>()
        });
    }

    // `ar_lag` is 2 bits; this tells the compiler it definitely is.
    // That also means `ar_lag <= ar_pad`.
    let ar_lag = data.ar_coeff_lag as usize & ((1 << 2) - 1);

    for y in 0..GRAIN_HEIGHT - AR_PAD {
        for x in 0..GRAIN_WIDTH - 2 * AR_PAD {
            let mut coeff = &data.ar_coeffs_y[..];
            let mut sum = 0;
            for (dy, buf_row) in buf[y..][AR_PAD - ar_lag..=AR_PAD].iter().enumerate() {
                for (dx, &buf_val) in buf_row[x..][AR_PAD - ar_lag..=AR_PAD + ar_lag]
                    .iter()
                    .enumerate()
                {
                    if dx == ar_lag && dy == ar_lag {
                        break;
                    }
                    sum += coeff[0] as c_int * buf_val.as_::<c_int>();
                    coeff = &coeff[1..];
                }
            }

            let buf_yx = &mut buf[y + AR_PAD][x + AR_PAD];
            let grain = (*buf_yx).as_::<c_int>() + round2(sum, data.ar_coeff_shift);
            *buf_yx = iclip(grain, grain_min, grain_max).as_::<BD::Entry>();
        }
    }
}

fn generate_grain_uv_rust<BD: BitDepth>(
    buf: &mut GrainLut<BD::Entry>,
    buf_y: &GrainLut<BD::Entry>,
    data: &Rav1dFilmGrainData,
    is_uv: bool,
    is_subx: bool,
    is_suby: bool,
    bd: BD,
) {
    let uv = is_uv as usize;

    struct IsSub {
        y: bool,
        x: bool,
    }

    impl IsSub {
        const fn chroma(&self) -> (usize, usize) {
            let h = if self.y {
                SUB_GRAIN_HEIGHT
            } else {
                GRAIN_HEIGHT
            };
            let w = if self.x { SUB_GRAIN_WIDTH } else { GRAIN_WIDTH };
            (h, w)
        }

        const fn len(&self) -> (usize, usize) {
            let (h, w) = self.chroma();
            (h - AR_PAD, w - 2 * AR_PAD)
        }

        const fn luma(&self, (y, x): (usize, usize)) -> (usize, usize) {
            (
                (y << self.y as usize) + AR_PAD,
                (x << self.x as usize) + AR_PAD,
            )
        }

        const fn buf_index(&self, (y, x): (usize, usize)) -> (usize, usize) {
            let (y, x) = self.luma((y, x));
            (y + self.y as usize, x + self.x as usize)
        }

        const fn max_buf_index(&self) -> (usize, usize) {
            let (y, x) = self.len();
            self.buf_index((y - 1, x - 1))
        }

        const fn check_buf_index<T, const Y: usize, const X: usize>(
            &self,
            _: &Option<[[T; X]; Y]>,
        ) {
            let (y, x) = self.max_buf_index();
            assert!(y < Y);
            assert!(x < X);
        }

        #[allow(dead_code)] // False positive; used in a `const`.
        const fn check_buf_index_all<T, const Y: usize, const X: usize>(buf: &Option<[[T; X]; Y]>) {
            Self { y: true, x: true }.check_buf_index(buf);
            Self { y: true, x: false }.check_buf_index(buf);
            Self { y: false, x: true }.check_buf_index(buf);
            Self { y: false, x: false }.check_buf_index(buf);
        }
    }

    let is_sub = IsSub {
        y: is_suby,
        x: is_subx,
    };

    let bitdepth_min_8 = bd.bitdepth() - 8;
    let mut seed = data.seed ^ if is_uv { 0x49d8 } else { 0xb524 };
    let shift = 4 - bitdepth_min_8 + data.grain_scale_shift;
    let grain_ctr = 128 << bitdepth_min_8;
    let grain_min = -grain_ctr;
    let grain_max = grain_ctr - 1;

    for row in &mut buf[..is_sub.chroma().0] {
        row[..is_sub.chroma().1].fill_with(|| {
            let value = get_random_number(11, &mut seed);
            round2(dav1d_gaussian_sequence[value as usize], shift).as_::<BD::Entry>()
        });
    }

    // `ar_lag` is 2 bits; this tells the compiler it definitely is.
    // That also means `ar_lag <= ar_pad`.
    let ar_lag = data.ar_coeff_lag as usize & ((1 << 2) - 1);

    for y in 0..is_sub.len().0 {
        for x in 0..is_sub.len().1 {
            let mut coeff = &data.ar_coeffs_uv[uv][..];
            let mut sum = 0;
            for (dy, buf_row) in buf[y..][AR_PAD - ar_lag..=AR_PAD].iter().enumerate() {
                for (dx, &buf_val) in buf_row[x..][AR_PAD - ar_lag..=AR_PAD + ar_lag]
                    .iter()
                    .enumerate()
                {
                    if dx == ar_lag && dy == ar_lag {
                        let mut luma = 0;
                        let (luma_y, luma_x) = is_sub.luma((y, x));
                        const _: () = IsSub::check_buf_index_all(&None::<GrainLut<()>>);
                        // The static check above proves these bounds at compile time.
                        assert!(luma_y < GRAIN_HEIGHT + 1 - 1);
                        assert!(luma_x < GRAIN_WIDTH - 1);
                        for i in 0..1 + is_sub.y as usize {
                            for j in 0..1 + is_sub.x as usize {
                                luma += buf_y[luma_y + i][luma_x + j].as_::<c_int>();
                            }
                        }
                        luma = round2(luma, is_sub.y as u8 + is_sub.x as u8);

                        sum += luma * coeff[0] as c_int;
                        break;
                    }
                    sum += coeff[0] as c_int * buf_val.as_::<c_int>();
                    coeff = &coeff[1..];
                }
            }

            let buf_yx = &mut buf[y + AR_PAD][x + AR_PAD];
            let grain = (*buf_yx).as_::<c_int>() + round2(sum, data.ar_coeff_shift);
            *buf_yx = iclip(grain, grain_min, grain_max).as_::<BD::Entry>();
        }
    }
}

/// # Safety
///
/// Must be called by [`generate_grain_uv::Fn::call`].
#[cfg(use_asm)]
#[deny(unsafe_op_in_unsafe_fn)]
#[inline(never)]
unsafe extern "C" fn generate_grain_uv_c_erased<
    BD: BitDepth,
    const NM: usize,
    const IS_SUBX: bool,
    const IS_SUBY: bool,
>(
    buf: *mut GrainLut<DynEntry>,
    buf_y: *const GrainLut<DynEntry>,
    data: &Dav1dFilmGrainData,
    uv: intptr_t,
    bitdepth_max: c_int,
) {
    // SAFETY: Casting back to the original type from the `generate_grain_uv::Fn::call`.
    let buf = unsafe { &mut *buf.cast() };
    // SAFETY: Casting back to the original type from the `generate_grain_uv::Fn::call`.
    let buf_y = unsafe { &*buf_y.cast() };
    let data = &data.clone().into();
    let is_uv = uv != 0;
    let bd = BD::from_c(bitdepth_max);
    generate_grain_uv_rust(buf, buf_y, data, is_uv, IS_SUBX, IS_SUBY, bd)
}

/// Sample from the correct block of a grain LUT,
/// while taking into account the offsets
/// provided by the offsets cache.
#[inline]
fn sample_lut<BD: BitDepth>(
    grain_lut: &GrainLut<BD::Entry>,
    offsets: &[[c_int; 2]; 2],
    is_subx: bool,
    is_suby: bool,
    is_bx: bool,
    is_by: bool,
    x: usize,
    y: usize,
) -> i32 {
    let [subx, suby, bx, by] = [is_subx, is_suby, is_bx, is_by].map(|it| it as usize);

    let randval = offsets[bx][by] as usize;
    let offx = 3 + (2 >> subx) * (3 + (randval >> 4));
    let offy = 3 + (2 >> suby) * (3 + (randval & ((1 << 4) - 1)));
    grain_lut[offy + y + (FG_BLOCK_SIZE >> suby) * by][offx + x + (FG_BLOCK_SIZE >> subx) * bx]
        .as_::<i32>()
}

/// # Safety
///
/// Must be called by [`fgy_32x32xn::Fn::call`].
#[cfg(use_asm)]
#[deny(unsafe_op_in_unsafe_fn)]
unsafe extern "C" fn fgy_32x32xn_c_erased<BD: BitDepth>(
    _dst_row_ptr: *mut DynPixel,
    _src_row_ptr: *const DynPixel,
    _stride: ptrdiff_t,
    data: &Dav1dFilmGrainData,
    pw: usize,
    scaling: *const DynScaling,
    grain_lut: *const GrainLut<DynEntry>,
    bh: c_int,
    row_num: c_int,
    bitdepth_max: c_int,
    dst_row: *const FFISafe<PicOffset>,
    src_row: *const FFISafe<PicOffset>,
) {
    // SAFETY: Was passed as `FFISafe::new(_)` in `fgy_32x32xn::Fn::call`.
    let [dst_row, src_row] = [dst_row, src_row].map(|it| *unsafe { FFISafe::get(it) });
    let data = &data.clone().into();
    // SAFETY: Casting back to the original type from the `fn` ptr call.
    let scaling = unsafe { &*scaling.cast() };
    // SAFETY: Casting back to the original type from the `fn` ptr call.
    let grain_lut = unsafe { &*grain_lut.cast() };
    let bh = bh as usize;
    let row_num = row_num as usize;
    let bd = BD::from_c(bitdepth_max);
    fgy_32x32xn_rust(
        dst_row, src_row, data, pw, scaling, grain_lut, bh, row_num, bd,
    )
}

fn fgy_32x32xn_rust<BD: BitDepth>(
    dst_row: PicOffset,
    src_row: PicOffset,
    data: &Rav1dFilmGrainData,
    pw: usize,
    scaling: &BD::Scaling,
    grain_lut: &GrainLut<BD::Entry>,
    bh: usize,
    row_num: usize,
    bd: BD,
) {
    let rows = 1 + (data.overlap_flag && row_num > 0) as usize;
    let bitdepth_min_8 = bd.bitdepth() - 8;
    let grain_ctr = 128 << bitdepth_min_8;
    let grain_min = -grain_ctr;
    let grain_max = grain_ctr - 1;

    let min_value;
    let max_value;
    if data.clip_to_restricted_range {
        min_value = 16 << bitdepth_min_8;
        max_value = 235 << bitdepth_min_8;
    } else {
        min_value = 0;
        max_value = bd.bitdepth_max().as_::<c_int>();
    }

    let mut seed = row_seed(rows, row_num, data);

    assert!(dst_row.stride() % (FG_BLOCK_SIZE * mem::size_of::<BD::Pixel>()) as isize == 0);

    let mut offsets: [[c_int; 2]; 2] = [[0; 2 /* row offset */]; 2 /* col offset */];

    // process this row in FG_BLOCK_SIZE^2 blocks
    for bx in (0..pw).step_by(FG_BLOCK_SIZE) {
        let bw = cmp::min(FG_BLOCK_SIZE, pw - bx);

        if data.overlap_flag && bx != 0 {
            // shift previous offsets left
            for i in 0..rows {
                offsets[1][i] = offsets[0][i];
            }
        }

        // update current offsets
        for i in 0..rows {
            offsets[0][i] = get_random_number(8, &mut seed[i]);
        }

        // x/y block offsets to compensate for overlapped regions
        let ystart = if data.overlap_flag && row_num != 0 {
            cmp::min(2, bh)
        } else {
            0
        };
        let xstart = if data.overlap_flag && bx != 0 {
            cmp::min(2, bw)
        } else {
            0
        };

        static W: [[c_int; 2]; 2] = [[27, 17], [17, 27]];

        let src_row_y = |y| {
            let row = src_row + y as isize * src_row.pixel_stride::<BD>();
            (row + bx).slice::<BD>(bw)
        };
        let dst_row_y = |y| {
            let row = dst_row + y as isize * dst_row.pixel_stride::<BD>();
            (row + bx).slice_mut::<BD>(bw)
        };

        let noise_y = |src: BD::Pixel, grain| {
            let noise = round2(
                scaling.as_ref()[Into::<usize>::into(src)] as c_int * grain,
                data.scaling_shift,
            );
            iclip(src.as_::<c_int>() + noise, min_value, max_value).as_::<BD::Pixel>()
        };

        for y in ystart..bh {
            let src = &*src_row_y(y);
            let dst = &mut *dst_row_y(y);

            // Non-overlapped image region (straightforward)
            for x in xstart..bw {
                let grain = sample_lut::<BD>(grain_lut, &offsets, false, false, false, false, x, y);
                dst[x] = noise_y(src[x], grain);
            }

            // Special case for overlapped column
            for x in 0..xstart {
                let grain = sample_lut::<BD>(grain_lut, &offsets, false, false, false, false, x, y);
                let old = sample_lut::<BD>(grain_lut, &offsets, false, false, true, false, x, y);
                let grain = round2(old * W[x][0] + grain * W[x][1], 5);
                let grain = iclip(grain, grain_min, grain_max);
                dst[x] = noise_y(src[x], grain);
            }
        }
        for y in 0..ystart {
            let src = &*src_row_y(y);
            let dst = &mut *dst_row_y(y);

            // Special case for overlapped row (sans corner)
            for x in xstart..bw {
                let grain = sample_lut::<BD>(grain_lut, &offsets, false, false, false, false, x, y);
                let old = sample_lut::<BD>(grain_lut, &offsets, false, false, false, true, x, y);
                let grain = round2(old * W[y][0] + grain * W[y][1], 5);
                let grain = iclip(grain, grain_min, grain_max);
                dst[x] = noise_y(src[x], grain);
            }

            // Special case for doubly-overlapped corner
            for x in 0..xstart {
                // Blend the top pixel with the top left block
                let top = sample_lut::<BD>(grain_lut, &offsets, false, false, false, true, x, y);
                let old = sample_lut::<BD>(grain_lut, &offsets, false, false, true, true, x, y);
                let top = round2(old * W[x][0] + top * W[x][1], 5);
                let top = iclip(top, grain_min, grain_max);

                // Blend the current pixel with the left block
                let grain = sample_lut::<BD>(grain_lut, &offsets, false, false, false, false, x, y);
                let old = sample_lut::<BD>(grain_lut, &offsets, false, false, true, false, x, y);

                // Mix the row rows together and apply grain
                let grain = round2(old * W[x][0] + grain * W[x][1], 5);
                let grain = iclip(grain, grain_min, grain_max);
                let grain = round2(top * W[y][0] + grain * W[y][1], 5);
                let grain = iclip(grain, grain_min, grain_max);
                dst[x] = noise_y(src[x], grain);
            }
        }
    }
}

fn fguv_32x32xn_rust<BD: BitDepth>(
    dst_row: PicOffset,
    src_row: PicOffset,
    data: &Rav1dFilmGrainData,
    pw: usize,
    scaling: &BD::Scaling,
    grain_lut: &GrainLut<BD::Entry>,
    bh: usize,
    row_num: usize,
    luma_row: PicOffset,
    is_uv: bool,
    is_id: bool,
    is_sx: bool,
    is_sy: bool,
    bd: BD,
) {
    let [uv, sx, sy] = [is_uv, is_sx, is_sy].map(|it| it as usize);

    let rows = 1 + (data.overlap_flag && row_num > 0) as usize;
    let bitdepth_min_8 = bd.bitdepth() - 8;
    let grain_ctr = 128 << bitdepth_min_8;
    let grain_min = -grain_ctr;
    let grain_max = grain_ctr - 1;

    let min_value;
    let max_value;
    if data.clip_to_restricted_range {
        min_value = 16 << bitdepth_min_8;
        max_value = (if is_id { 235 } else { 240 }) << bitdepth_min_8;
    } else {
        min_value = 0;
        max_value = bd.bitdepth_max().as_::<c_int>();
    }

    let mut seed = row_seed(rows, row_num, data);

    assert!(dst_row.stride() % (FG_BLOCK_SIZE * mem::size_of::<BD::Pixel>()) as isize == 0);

    let mut offsets: [[c_int; 2]; 2] = [[0; 2 /* row offset */]; 2 /* col offset */];

    // process this row in FG_BLOCK_SIZE^2 blocks (subsampled)
    for bx in (0..pw).step_by(FG_BLOCK_SIZE >> sx) {
        let bw = cmp::min(FG_BLOCK_SIZE >> sx, pw - bx);
        if data.overlap_flag && bx != 0 {
            // shift previous offsets left
            for i in 0..rows {
                offsets[1][i] = offsets[0][i];
            }
        }

        // update current offsets
        for i in 0..rows {
            offsets[0][i] = get_random_number(8, &mut seed[i]);
        }

        // x/y block offsets to compensate for overlapped regions
        let ystart = if data.overlap_flag && row_num != 0 {
            cmp::min(2 >> sy, bh)
        } else {
            0
        };
        let xstart = if data.overlap_flag && bx != 0 {
            cmp::min(2 >> sx, bw)
        } else {
            0
        };

        static W: [[[c_int; 2]; 2 /* off */]; 2 /* sub */] = [[[27, 17], [17, 27]], [[23, 22], [0; 2]]];

        let luma_row_uv = |y| {
            let row = luma_row + (y << sy) as isize * luma_row.pixel_stride::<BD>();
            (row + (bx << sx)).slice::<BD>(bw << sx)
        };
        let src_row_uv = |y| {
            let row = src_row + y as isize * src_row.pixel_stride::<BD>();
            (row + bx).slice::<BD>(bw)
        };
        let dst_row_uv = |y| {
            let row = dst_row + y as isize * dst_row.pixel_stride::<BD>();
            (row + bx).slice_mut::<BD>(bw)
        };

        let noise_uv = |src: BD::Pixel, grain, luma: &[BD::Pixel]| {
            let mut avg = luma[0];
            if is_sx {
                avg = ((avg.as_::<c_int>() + luma[1].as_::<c_int>() + 1) >> 1).as_::<BD::Pixel>();
            }
            let mut val = avg.as_::<c_int>();
            if !data.chroma_scaling_from_luma {
                let combined = avg.as_::<c_int>() * data.uv_luma_mult[uv]
                    + src.as_::<c_int>() * data.uv_mult[uv];
                val = bd
                    .iclip_pixel((combined >> 6) + data.uv_offset[uv] * (1 << bitdepth_min_8))
                    .as_::<c_int>();
            }
            // `val` isn't out of bounds, so we can
            // eliminate extra panicking code by bit-truncating `val`.
            let noise = round2(
                scaling.as_ref()[val as usize % scaling.as_ref().len()] as c_int * grain,
                data.scaling_shift,
            );
            iclip(src.as_::<c_int>() + noise, min_value, max_value).as_::<BD::Pixel>()
        };

        for y in ystart..bh {
            let luma = &*luma_row_uv(y);
            let src = &*src_row_uv(y);
            let dst = &mut *dst_row_uv(y);

            // Non-overlapped image region (straightforward)
            for x in xstart..bw {
                let grain = sample_lut::<BD>(grain_lut, &offsets, is_sx, is_sy, false, false, x, y);
                dst[x] = noise_uv(src[x], grain, &luma[x << sx..]);
            }

            // Special case for overlapped column
            for x in 0..xstart {
                let grain = sample_lut::<BD>(grain_lut, &offsets, is_sx, is_sy, false, false, x, y);
                let old = sample_lut::<BD>(grain_lut, &offsets, is_sx, is_sy, true, false, x, y);
                let grain = round2(old * W[sx][x][0] + grain * W[sx][x][1], 5);
                let grain = iclip(grain, grain_min, grain_max);
                dst[x] = noise_uv(src[x], grain, &luma[x << sx..]);
            }
        }
        for y in 0..ystart {
            let luma = &*luma_row_uv(y);
            let src = &*src_row_uv(y);
            let dst = &mut *dst_row_uv(y);

            // Special case for overlapped row (sans corner)
            for x in xstart..bw {
                let grain = sample_lut::<BD>(grain_lut, &offsets, is_sx, is_sy, false, false, x, y);
                let old = sample_lut::<BD>(grain_lut, &offsets, is_sx, is_sy, false, true, x, y);
                let grain = round2(old * W[sy][y][0] + grain * W[sy][y][1], 5);
                let grain = iclip(grain, grain_min, grain_max);
                dst[x] = noise_uv(src[x], grain, &luma[x << sx..]);
            }

            // Special case for doubly-overlapped corner
            for x in 0..xstart {
                // Blend the top pixel with the top left block
                let top = sample_lut::<BD>(grain_lut, &offsets, is_sx, is_sy, false, true, x, y);
                let old = sample_lut::<BD>(grain_lut, &offsets, is_sx, is_sy, true, true, x, y);
                let top = round2(old * W[sx][x][0] + top * W[sx][x][1], 5);
                let top = iclip(top, grain_min, grain_max);

                // Blend the current pixel with the left block
                let grain = sample_lut::<BD>(grain_lut, &offsets, is_sx, is_sy, false, false, x, y);
                let old = sample_lut::<BD>(grain_lut, &offsets, is_sx, is_sy, true, false, x, y);

                // Mix the row rows together and apply to image
                let grain = round2(old * W[sx][x][0] + grain * W[sx][x][1], 5);
                let grain = iclip(grain, grain_min, grain_max);
                let grain = round2(top * W[sy][y][0] + grain * W[sy][y][1], 5);
                let grain = iclip(grain, grain_min, grain_max);
                dst[x] = noise_uv(src[x], grain, &luma[x << sx..]);
            }
        }
    }
}

/// # Safety
///
/// Must be called by [`fguv_32x32xn::Fn::call`].
#[cfg(use_asm)]
#[deny(unsafe_op_in_unsafe_fn)]
#[inline(never)]
unsafe extern "C" fn fguv_32x32xn_c_erased<
    BD: BitDepth,
    const NM: usize,
    const IS_SX: bool,
    const IS_SY: bool,
>(
    _dst_row_ptr: *mut DynPixel,
    _src_row_ptr: *const DynPixel,
    _stride: ptrdiff_t,
    data: &Dav1dFilmGrainData,
    pw: usize,
    scaling: *const DynScaling,
    grain_lut: *const GrainLut<DynEntry>,
    bh: c_int,
    row_num: c_int,
    _luma_row_ptr: *const DynPixel,
    _luma_stride: ptrdiff_t,
    uv_pl: c_int,
    is_id: c_int,
    bitdepth_max: c_int,
    dst_row: *const FFISafe<PicOffset>,
    src_row: *const FFISafe<PicOffset>,
    luma_row: *const FFISafe<PicOffset>,
) {
    let [dst_row, src_row, luma_row] = [dst_row, src_row, luma_row].map(|row| {
        // SAFETY: Was passed as `FFISafe::new(_)` in `fguv_32x32xn::Fn::call`.
        *unsafe { FFISafe::get(row) }
    });
    let data = &data.clone().into();
    // SAFETY: Casting back to the original type from the `fn` ptr call.
    let scaling = unsafe { &*scaling.cast() };
    // SAFETY: Casting back to the original type from the `fn` ptr call.
    let grain_lut = unsafe { &*grain_lut.cast() };
    let bh = bh as usize;
    let row_num = row_num as usize;
    let uv_pl = uv_pl as usize;
    let is_id = is_id != 0;
    let bd = BD::from_c(bitdepth_max);
    fguv_32x32xn_rust(
        dst_row,
        src_row,
        data,
        pw,
        scaling,
        grain_lut,
        bh,
        row_num,
        luma_row,
        uv_pl != 0,
        is_id,
        IS_SX,
        IS_SY,
        bd,
    )
}

#[cfg(all(use_asm, any(target_arch = "arm", target_arch = "aarch64")))]
mod neon {
    use super::*;

    wrap_fn_ptr!(unsafe extern "C" fn fgy_32x32xn_neon(
        dst: *mut DynPixel,
        src: *const DynPixel,
        stride: ptrdiff_t,
        scaling: *const DynScaling,
        scaling_shift: c_int,
        grain_lut: *const GrainLut<DynEntry>,
        offsets: &[[c_int; 2]; 2],
        h: c_int,
        clip: ptrdiff_t,
        r#type: ptrdiff_t,
        bitdepth_max: c_int,
    ) -> ());

    impl fgy_32x32xn_neon::Fn {
        /// Use [`ptrdiff_t`] instead of [`c_int`] for the last few parameters,
        /// to get the same layout of parameters on the stack across platforms.
        fn call<BD: BitDepth>(
            &self,
            dst: *mut BD::Pixel,
            src: *const BD::Pixel,
            stride: isize,
            scaling: *const BD::Scaling,
            scaling_shift: u8,
            grain_lut: *const GrainLut<BD::Entry>,
            offsets: &[[c_int; 2]; 2],
            h: c_int,
            clip: bool,
            r#type: c_int,
            bd: BD,
        ) {
            let dst = dst.cast();
            let src = src.cast();
            let scaling = scaling.cast();
            let scaling_shift = scaling_shift as c_int;
            let grain_lut = grain_lut.cast();
            let clip = clip as ptrdiff_t;
            let r#type = r#type as ptrdiff_t;
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe {
                self.get()(
                    dst,
                    src,
                    stride,
                    scaling,
                    scaling_shift,
                    grain_lut,
                    offsets,
                    h,
                    clip,
                    r#type,
                    bd,
                )
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`fgy_32x32xn::Fn::call`].
    #[deny(unsafe_op_in_unsafe_fn)]
    pub unsafe extern "C" fn fgy_32x32xn_neon_erased<BD: BitDepth>(
        dst_row_ptr: *mut DynPixel,
        src_row_ptr: *const DynPixel,
        stride: ptrdiff_t,
        data: &Dav1dFilmGrainData,
        pw: usize,
        scaling: *const DynScaling,
        grain_lut: *const GrainLut<DynEntry>,
        bh: c_int,
        row_num: c_int,
        bitdepth_max: c_int,
        _dst_row: *const FFISafe<PicOffset>,
        _src_row: *const FFISafe<PicOffset>,
    ) {
        let dst_row = dst_row_ptr.cast();
        let src_row = src_row_ptr.cast();
        let data = &data.clone().into();
        let scaling = scaling.cast();
        let grain_lut = grain_lut.cast();
        let row_num = row_num as usize;
        let bd = BD::from_c(bitdepth_max);
        fgy_32x32xn_neon(
            dst_row, src_row, stride, data, pw, scaling, grain_lut, bh, row_num, bd,
        )
    }

    fn fgy_32x32xn_neon<BD: BitDepth>(
        dst_row: *mut BD::Pixel,
        src_row: *const BD::Pixel,
        stride: ptrdiff_t,
        data: &Rav1dFilmGrainData,
        pw: usize,
        scaling: *const BD::Scaling,
        grain_lut: *const GrainLut<BD::Entry>,
        bh: c_int,
        row_num: usize,
        bd: BD,
    ) {
        let rows = 1 + (data.overlap_flag && row_num > 0) as usize;

        let mut seed = row_seed(rows, row_num, data);

        let mut offsets: [[c_int; 2]; 2] = [[0; 2 /* row offset */]; 2 /* col offset */];

        // process this row in FG_BLOCK_SIZE^2 blocks
        for bx in (0..pw).step_by(FG_BLOCK_SIZE) {
            if data.overlap_flag && bx != 0 {
                // shift previous offsets left
                for i in 0..rows {
                    offsets[1][i] = offsets[0][i];
                }
            }

            // update current offsets
            for i in 0..rows {
                offsets[0][i] = get_random_number(8, &mut seed[i]);
            }

            let mut r#type = 0;
            if data.overlap_flag && row_num != 0 {
                r#type |= 1; // overlap y
            }
            if data.overlap_flag && bx != 0 {
                r#type |= 2; // overlap x
            }

            bd_fn!(fgy_32x32xn_neon::decl_fn, BD, fgy_32x32, neon).call(
                dst_row.wrapping_add(bx),
                src_row.wrapping_add(bx),
                stride,
                scaling,
                data.scaling_shift,
                grain_lut,
                &offsets,
                bh,
                data.clip_to_restricted_range,
                r#type,
                bd,
            )
        }
    }

    wrap_fn_ptr!(unsafe extern "C" fn fguv_32x32xn_neon(
        dst: *mut DynPixel,
        src: *const DynPixel,
        stride: ptrdiff_t,
        scaling: *const DynScaling,
        data: &Dav1dFilmGrainData,
        grain_lut: *const GrainLut<DynEntry>,
        luma_row: *const DynPixel,
        luma_stride: ptrdiff_t,
        offsets: &[[c_int; 2]; 2],
        h: ptrdiff_t,
        uv: ptrdiff_t,
        is_id: ptrdiff_t,
        r#type: ptrdiff_t,
        bitdepth_max: c_int,
    ) -> ());

    impl fguv_32x32xn_neon::Fn {
        /// Use [`ptrdiff_t`] instead of [`c_int`] for the last few parameters,
        /// to get the parameters on the stack with the same layout across platforms.
        fn call<BD: BitDepth>(
            &self,
            dst: *mut BD::Pixel,
            src: *const BD::Pixel,
            stride: ptrdiff_t,
            scaling: *const BD::Scaling,
            data: &Dav1dFilmGrainData,
            grain_lut: *const GrainLut<BD::Entry>,
            luma_row: *const BD::Pixel,
            luma_stride: ptrdiff_t,
            offsets: &[[c_int; 2]; 2],
            h: c_int,
            uv: c_int,
            is_id: c_int,
            r#type: c_int,
            bd: BD,
        ) {
            let dst = dst.cast();
            let src = src.cast();
            let scaling = scaling.cast();
            let grain_lut = grain_lut.cast();
            let luma_row = luma_row.cast();
            let h = h as ptrdiff_t;
            let uv = uv as ptrdiff_t;
            let is_id = is_id as ptrdiff_t;
            let r#type = r#type as ptrdiff_t;
            let bd = bd.into_c();
            // SAFETY: asm should be safe.
            unsafe {
                self.get()(
                    dst,
                    src,
                    stride,
                    scaling,
                    data,
                    grain_lut,
                    luma_row,
                    luma_stride,
                    offsets,
                    h,
                    uv,
                    is_id,
                    r#type,
                    bd,
                )
            }
        }
    }

    /// # Safety
    ///
    /// Must be called by [`fguv_32x32xn::Fn::call`].
    #[deny(unsafe_op_in_unsafe_fn)]
    pub unsafe extern "C" fn fguv_32x32xn_neon_erased<
        BD: BitDepth,
        const NM: usize,
        const IS_SX: bool,
        const IS_SY: bool,
    >(
        dst_row_ptr: *mut DynPixel,
        src_row_ptr: *const DynPixel,
        stride: ptrdiff_t,
        data: &Dav1dFilmGrainData,
        pw: usize,
        scaling: *const DynScaling,
        grain_lut: *const GrainLut<DynEntry>,
        bh: c_int,
        row_num: c_int,
        luma_row_ptr: *const DynPixel,
        luma_stride: ptrdiff_t,
        uv: c_int,
        is_id: c_int,
        bitdepth_max: c_int,
        _dst_row: *const FFISafe<PicOffset>,
        _src_row: *const FFISafe<PicOffset>,
        _luma_row: *const FFISafe<PicOffset>,
    ) {
        let dst_row = dst_row_ptr.cast();
        let src_row = src_row_ptr.cast();
        let data_c = data;
        let data = &data.clone().into();
        let scaling = scaling.cast();
        let grain_lut = grain_lut.cast();
        let row_num = row_num as usize;
        let luma_row = luma_row_ptr.cast();
        let bd = BD::from_c(bitdepth_max);
        fguv_32x32xn_neon::<_, NM, IS_SX, IS_SY>(
            dst_row,
            src_row,
            stride,
            data,
            data_c,
            pw,
            scaling,
            grain_lut,
            bh,
            row_num,
            luma_row,
            luma_stride,
            uv,
            is_id,
            bd,
        )
    }

    fn fguv_32x32xn_neon<BD: BitDepth, const NM: usize, const IS_SX: bool, const IS_SY: bool>(
        dst_row: *mut BD::Pixel,
        src_row: *const BD::Pixel,
        stride: ptrdiff_t,
        data: &Rav1dFilmGrainData,
        data_c: &Dav1dFilmGrainData,
        pw: usize,
        scaling: *const BD::Scaling,
        grain_lut: *const GrainLut<BD::Entry>,
        bh: c_int,
        row_num: usize,
        luma_row: *const BD::Pixel,
        luma_stride: ptrdiff_t,
        uv: c_int,
        is_id: c_int,
        bd: BD,
    ) {
        let [sx, _sy] = [IS_SX, IS_SY].map(|it| it as usize);

        let rows = 1 + (data.overlap_flag && row_num > 0) as usize;

        let mut seed = row_seed(rows, row_num, data);

        let mut offsets: [[c_int; 2]; 2] = [[0; 2 /* row offset */]; 2 /* col offset */];

        // process this row in FG_BLOCK_SIZE^2 blocks (subsampled)
        for bx in (0..pw).step_by(FG_BLOCK_SIZE >> sx) {
            if data.overlap_flag && bx != 0 {
                // shift previous offsets left
                for i in 0..rows {
                    offsets[1][i] = offsets[0][i];
                }
            }

            // update current offsets
            for i in 0..rows {
                offsets[0][i] = get_random_number(8, &mut seed[i]);
            }

            let mut r#type = 0;
            if data.overlap_flag && row_num != 0 {
                r#type |= 1; // overlap y
            }
            if data.overlap_flag && bx != 0 {
                r#type |= 2; // overlap x
            }
            if data.chroma_scaling_from_luma {
                r#type |= 4;
            }
            (match NM {
                420 => bd_fn!(fguv_32x32xn_neon::decl_fn, BD, fguv_32x32_420, neon),
                422 => bd_fn!(fguv_32x32xn_neon::decl_fn, BD, fguv_32x32_422, neon),
                444 => bd_fn!(fguv_32x32xn_neon::decl_fn, BD, fguv_32x32_444, neon),
                _ => unreachable!(),
            })
            .call(
                dst_row.wrapping_add(bx),
                src_row.wrapping_add(bx),
                stride,
                scaling,
                data_c,
                grain_lut,
                luma_row.wrapping_add(bx << sx),
                luma_stride,
                &offsets,
                bh,
                uv,
                is_id,
                r#type,
                bd,
            )
        }
    }
}

impl Rav1dFilmGrainDSPContext {
    pub const fn default<BD: BitDepth>() -> Self {
        crate::cfg_if! {
            if #[cfg(use_asm)] {
                Self {
                    generate_grain_y: generate_grain_y::Fn::new(generate_grain_y_c_erased::<BD>),
                    generate_grain_uv: enum_map!(Rav1dPixelLayoutSubSampled => generate_grain_uv::Fn; match key {
                        I420 => generate_grain_uv::Fn::new(generate_grain_uv_c_erased::<BD, 420, true, true>),
                        I422 => generate_grain_uv::Fn::new(generate_grain_uv_c_erased::<BD, 422, true, false>),
                        I444 => generate_grain_uv::Fn::new(generate_grain_uv_c_erased::<BD, 444, false, false>),
                    }),
                    fgy_32x32xn: fgy_32x32xn::Fn::new(fgy_32x32xn_c_erased::<BD>),
                    fguv_32x32xn: enum_map!(Rav1dPixelLayoutSubSampled => fguv_32x32xn::Fn; match key {
                        I420 => fguv_32x32xn::Fn::new(fguv_32x32xn_c_erased::<BD, 420, true, true>),
                        I422 => fguv_32x32xn::Fn::new(fguv_32x32xn_c_erased::<BD, 422, true, false>),
                        I444 => fguv_32x32xn::Fn::new(fguv_32x32xn_c_erased::<BD, 444, false, false>),
                    }),
                }
            } else {
                Self {
                    generate_grain_y: generate_grain_y::Fn::DEFAULT,
                    generate_grain_uv: enum_map!(Rav1dPixelLayoutSubSampled => generate_grain_uv::Fn; match key {
                        I420 => generate_grain_uv::Fn::DEFAULT,
                        I422 => generate_grain_uv::Fn::DEFAULT,
                        I444 => generate_grain_uv::Fn::DEFAULT,
                    }),
                    fgy_32x32xn: fgy_32x32xn::Fn::DEFAULT,
                    fguv_32x32xn: enum_map!(Rav1dPixelLayoutSubSampled => fguv_32x32xn::Fn; match key {
                        I420 => fguv_32x32xn::Fn::DEFAULT,
                        I422 => fguv_32x32xn::Fn::DEFAULT,
                        I444 => fguv_32x32xn::Fn::DEFAULT,
                    }),
                }
            }
        }
    }

    #[cfg(all(use_asm, any(target_arch = "x86", target_arch = "x86_64")))]
    #[inline(always)]
    const fn init_x86<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::SSSE3) {
            return self;
        }

        self.generate_grain_y = bd_fn!(generate_grain_y::decl_fn, BD, generate_grain_y, ssse3);
        self.generate_grain_uv = enum_map!(Rav1dPixelLayoutSubSampled => generate_grain_uv::Fn; match key {
            I420 => bd_fn!(generate_grain_uv::decl_fn, BD, generate_grain_uv_420, ssse3),
            I422 => bd_fn!(generate_grain_uv::decl_fn, BD, generate_grain_uv_422, ssse3),
            I444 => bd_fn!(generate_grain_uv::decl_fn, BD, generate_grain_uv_444, ssse3),
        });

        self.fgy_32x32xn = bd_fn!(fgy_32x32xn::decl_fn, BD, fgy_32x32xn, ssse3);
        self.fguv_32x32xn = enum_map!(Rav1dPixelLayoutSubSampled => fguv_32x32xn::Fn; match key {
            I420 => bd_fn!(fguv_32x32xn::decl_fn, BD, fguv_32x32xn_i420, ssse3),
            I422 => bd_fn!(fguv_32x32xn::decl_fn, BD, fguv_32x32xn_i422, ssse3),
            I444 => bd_fn!(fguv_32x32xn::decl_fn, BD, fguv_32x32xn_i444, ssse3),
        });

        #[cfg(target_arch = "x86_64")]
        {
            if !flags.contains(CpuFlags::AVX2) {
                return self;
            }

            self.generate_grain_y = bd_fn!(generate_grain_y::decl_fn, BD, generate_grain_y, avx2);
            self.generate_grain_uv = enum_map!(Rav1dPixelLayoutSubSampled => generate_grain_uv::Fn; match key {
                I420 => bd_fn!(generate_grain_uv::decl_fn, BD, generate_grain_uv_420, avx2),
                I422 => bd_fn!(generate_grain_uv::decl_fn, BD, generate_grain_uv_422, avx2),
                I444 => bd_fn!(generate_grain_uv::decl_fn, BD, generate_grain_uv_444, avx2),
            });

            if !flags.contains(CpuFlags::SLOW_GATHER) {
                self.fgy_32x32xn = bd_fn!(fgy_32x32xn::decl_fn, BD, fgy_32x32xn, avx2);
                self.fguv_32x32xn = enum_map!(Rav1dPixelLayoutSubSampled => fguv_32x32xn::Fn; match key {
                    I420 => bd_fn!(fguv_32x32xn::decl_fn, BD, fguv_32x32xn_i420, avx2),
                    I422 => bd_fn!(fguv_32x32xn::decl_fn, BD, fguv_32x32xn_i422, avx2),
                    I444 => bd_fn!(fguv_32x32xn::decl_fn, BD, fguv_32x32xn_i444, avx2),
                });
            }

            if !flags.contains(CpuFlags::AVX512ICL) {
                return self;
            }

            if BD::BITDEPTH == 8 || !flags.contains(CpuFlags::SLOW_GATHER) {
                self.fgy_32x32xn = bd_fn!(fgy_32x32xn::decl_fn, BD, fgy_32x32xn, avx512icl);
                self.fguv_32x32xn = enum_map!(Rav1dPixelLayoutSubSampled => fguv_32x32xn::Fn; match key {
                    I420 => bd_fn!(fguv_32x32xn::decl_fn, BD, fguv_32x32xn_i420, avx512icl),
                    I422 => bd_fn!(fguv_32x32xn::decl_fn, BD, fguv_32x32xn_i422, avx512icl),
                    I444 => bd_fn!(fguv_32x32xn::decl_fn, BD, fguv_32x32xn_i444, avx512icl),
                });
            }
        }

        self
    }

    #[cfg(all(use_asm, any(target_arch = "arm", target_arch = "aarch64")))]
    #[inline(always)]
    const fn init_arm<BD: BitDepth>(mut self, flags: CpuFlags) -> Self {
        if !flags.contains(CpuFlags::NEON) {
            return self;
        }

        self.generate_grain_y = bd_fn!(generate_grain_y::decl_fn, BD, generate_grain_y, neon);
        self.generate_grain_uv = enum_map!(Rav1dPixelLayoutSubSampled => generate_grain_uv::Fn; match key {
            I420 => bd_fn!(generate_grain_uv::decl_fn, BD, generate_grain_uv_420, neon),
            I422 => bd_fn!(generate_grain_uv::decl_fn, BD, generate_grain_uv_422, neon),
            I444 => bd_fn!(generate_grain_uv::decl_fn, BD, generate_grain_uv_444, neon),
        });

        self.fgy_32x32xn = fgy_32x32xn::Fn::new(neon::fgy_32x32xn_neon_erased::<BD>);
        self.fguv_32x32xn = enum_map!(Rav1dPixelLayoutSubSampled => fguv_32x32xn::Fn; match key {
            I420 => fguv_32x32xn::Fn::new(neon::fguv_32x32xn_neon_erased::<BD, 420, true, true>),
            I422 => fguv_32x32xn::Fn::new(neon::fguv_32x32xn_neon_erased::<BD, 422, true, false>),
            I444 => fguv_32x32xn::Fn::new(neon::fguv_32x32xn_neon_erased::<BD, 444, false, false>),
        });

        self
    }

    #[inline(always)]
    const fn init<BD: BitDepth>(self, flags: CpuFlags) -> Self {
        #[cfg(use_asm)]
        {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                return self.init_x86::<BD>(flags);
            }
            #[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
            {
                return self.init_arm::<BD>(flags);
            }
        }

        #[allow(unreachable_code)] // Reachable on some #[cfg]s.
        {
            let _ = flags;
            self
        }
    }

    pub const fn new<BD: BitDepth>(flags: CpuFlags) -> Self {
        Self::default::<BD>().init::<BD>(flags)
    }
}

#[cfg(all(
    test,
    not(use_c_ffi),
    any(target_arch = "aarch64", all(target_arch = "x86_64", not(use_asm)))
))]
mod row_tests {
    use super::*;
    use crate::include::common::bitdepth::{BitDepth8, BitDepth16};
    use crate::include::dav1d::picture::set_tile_threading;
    use crate::src::align::ArrayDefault;
    #[cfg(target_arch = "aarch64")]
    use crate::src::safe_simd::filmgrain_arm::{fguv_32x32xn_dispatch, fgy_32x32xn_dispatch};

    fn check<BD: BitDepth>(bd: BD) {
        let _tokens = crate::src::safe_simd::token_test_lock();
        set_tile_threading(true);
        let max = bd.bitdepth_max().as_::<i32>();
        let mut scaling = BD::Scaling::default();
        for (i, s) in scaling.as_mut().iter_mut().enumerate() {
            *s = (i * 37 % 256) as u8;
        }
        let mut lut = GrainLut::<BD::Entry>::default();
        for (y, row) in lut.iter_mut().enumerate() {
            for (x, entry) in row.iter_mut().enumerate() {
                *entry = (((x * 19 + y * 43) % 255) as i32 - 127).as_();
            }
        }
        // A partial block and a wide still, first/overlapped bands, full/tail rows.
        for (pw, bh, row_num) in [(65, 32, 0), (65, 1, 1), (3841, 17, 1)] {
            for flags in 0..8 {
                let data = Rav1dFilmGrainData {
                    seed: 173,
                    scaling_shift: 8,
                    overlap_flag: flags & 1 != 0,
                    clip_to_restricted_range: flags & 2 != 0,
                    chroma_scaling_from_luma: flags & 4 != 0,
                    uv_mult: [31, 47],
                    uv_luma_mult: [37, 29],
                    uv_offset: [-7, 13],
                    ..Default::default()
                };
                for (layout, sx, sy) in [
                    (Rav1dPixelLayoutSubSampled::I420, 1, 1),
                    (Rav1dPixelLayoutSubSampled::I422, 1, 0),
                    (Rav1dPixelLayoutSubSampled::I444, 0, 0),
                ] {
                    let stride = (pw + 63) & !31;
                    let luma_stride = ((pw << sx) + 95) & !31;
                    let first = row_num * FG_BLOCK_SIZE;
                    let n = stride * (first + 32);
                    let mut source: Vec<BD::Pixel> = (0..n)
                        .map(|i| ((i * 17 % (max as usize + 1)) as i32).as_())
                        .collect();
                    let src = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut source, stride);
                    let mut lumap: Vec<BD::Pixel> = (0..luma_stride * (first + 64))
                        .map(|i| ((i * 29 % (max as usize + 1)) as i32).as_())
                        .collect();
                    let luma = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut lumap, luma_stride);
                    let mut actual = vec![BD::Pixel::from(0xA5); n];
                    let mut expected = actual.clone();
                    let dst = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut actual, stride);
                    let reference =
                        Rav1dPictureDataComponent::wrap_buf::<BD>(&mut expected, stride);
                    let offset = (first * stride) as isize;
                    // A band hull would include this padding pixel even in release.
                    let padding = dst.slice_mut::<BD, _>((first * stride + pw.., ..1));
                    #[cfg(target_arch = "aarch64")]
                    assert!(fgy_32x32xn_dispatch::<BD>(
                        &dst, &src, &data, pw, &scaling, &lut, bh, row_num, bd,
                    ));
                    #[cfg(target_arch = "x86_64")]
                    fgy_32x32xn_direct::<BD>(
                        &dst, &src, &data, pw, &scaling, &lut, bh, row_num, bd,
                    );
                    drop(padding);
                    fgy_32x32xn_rust::<BD>(
                        reference.with_offset::<BD>() + offset,
                        src.with_offset::<BD>() + offset,
                        &data,
                        pw,
                        &scaling,
                        &lut,
                        bh,
                        row_num,
                        bd,
                    );
                    dst.copy_pixels_to::<BD>(&mut actual);
                    reference.copy_pixels_to::<BD>(&mut expected);
                    assert_eq!(
                        bytemuck::cast_slice::<_, u8>(&actual),
                        bytemuck::cast_slice::<_, u8>(&expected),
                        "luma {pw} flags={flags}"
                    );

                    for is_uv in [false, true] {
                        let first = first >> sy;
                        let offset = (first * stride) as isize;
                        let padding = dst.slice_mut::<BD, _>((first * stride + pw.., ..1));
                        #[cfg(target_arch = "aarch64")]
                        assert!(fguv_32x32xn_dispatch::<BD>(
                            layout,
                            &dst,
                            &src,
                            &data,
                            pw,
                            &scaling,
                            &lut,
                            (bh + sy) >> sy,
                            row_num,
                            &luma,
                            is_uv,
                            flags & 2 != 0,
                            bd,
                        ));
                        #[cfg(target_arch = "x86_64")]
                        fguv_32x32xn_direct::<BD>(
                            layout,
                            &dst,
                            &src,
                            &data,
                            pw,
                            &scaling,
                            &lut,
                            (bh + sy) >> sy,
                            row_num,
                            &luma,
                            is_uv,
                            flags & 2 != 0,
                            bd,
                        );
                        drop(padding);
                        fguv_32x32xn_rust::<BD>(
                            reference.with_offset::<BD>() + offset,
                            src.with_offset::<BD>() + offset,
                            &data,
                            pw,
                            &scaling,
                            &lut,
                            (bh + sy) >> sy,
                            row_num,
                            luma.with_offset::<BD>()
                                + (row_num * FG_BLOCK_SIZE * luma_stride) as isize,
                            is_uv,
                            flags & 2 != 0,
                            sx != 0,
                            sy != 0,
                            bd,
                        );
                        dst.copy_pixels_to::<BD>(&mut actual);
                        reference.copy_pixels_to::<BD>(&mut expected);
                        assert_eq!(
                            bytemuck::cast_slice::<_, u8>(&actual),
                            bytemuck::cast_slice::<_, u8>(&expected),
                            "chroma {pw} flags={flags} sx={sx} sy={sy}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn filmgrain_rows_match_scalar_8bit() {
        check(BitDepth8::new(()));
    }

    #[test]
    fn filmgrain_rows_match_scalar_10bit() {
        check(BitDepth16::new(1023));
    }

    #[test]
    fn filmgrain_rows_match_scalar_12bit() {
        check(BitDepth16::new(4095));
    }
}

/// Regression tests targeting film-grain `scaling` LUT boundary gathers.
///
/// The x86 AVX2 `fgy_32x32xn` and `fguv_32x32xn` kernels (8bpc and 16bpc)
/// gather 1-byte entries using 4-byte `vpgatherdd` at both `[scaling + idx - 2]`
/// (reads 2 bytes before `scaling[0]` when `idx == 0`) and `[scaling + idx + 0]`
/// (reads 3 bytes past `scaling[SCALING_SIZE - 1]` when `idx == max`).
///
/// Exercising both `grain.scaling[0]` and `grain.scaling[2]` from a freshly
/// allocated `GrainBD::<BD>::default()` with extreme pixel values (`0, 1,
/// max - 2, max - 1, max`) forces both boundary reads under Valgrind while
/// verifying bit-exact parity against the scalar reference.
#[cfg(test)]
mod scaling_bounds_tests {
    use super::*;
    #[cfg(feature = "bitdepth_8")]
    use crate::include::common::bitdepth::BitDepth8;
    #[cfg(feature = "bitdepth_16")]
    use crate::include::common::bitdepth::BitDepth16;
    use crate::src::align::AlignedVec64;
    use crate::src::internal::{GrainBD, Rav1dBitDepthDSPContext};

    fn check_scaling_boundaries<BD: BitDepth>(bd: BD, bpc: u8, extremes: &[i32]) {
        let dsp = &Rav1dBitDepthDSPContext::get(bpc).unwrap().fg;
        let mut grain = GrainBD::<BD>::default();

        // Populate all 3 scaling planes and grain LUTs with non-trivial values.
        for (p, plane) in grain.scaling.iter_mut().enumerate() {
            for (i, slot) in plane.as_mut().iter_mut().enumerate() {
                *slot = ((i * 29 + p * 73 + 17) & 0xff) as u8;
            }
        }
        for (p, lut) in grain.grain_lut.iter_mut().enumerate() {
            for (y, row) in lut.iter_mut().enumerate() {
                for (x, entry) in row.iter_mut().enumerate() {
                    *entry = (((x * 19 + y * 43 + p * 11) % 255) as i32 - 127).as_();
                }
            }
        }

        // 128 px stride x 64 rows -> 8192 B (8bpc) / 16384 B (16bpc), 64-byte aligned
        // and a multiple of 4096 B so `wrap_buf` works under both default and `c-ffi`/`asm`.
        const STRIDE: usize = 128;
        const ROWS: usize = 64;
        const LEN: usize = STRIDE * ROWS;
        let pw = 64;
        let bh = 32;

        let make_aligned = |fill: &dyn Fn(usize) -> BD::Pixel| {
            let mut v = AlignedVec64::<BD::Pixel>::new();
            v.resize(LEN, 0i32.as_());
            for (i, px) in v.iter_mut().enumerate() {
                *px = fill(i);
            }
            v
        };

        let mut src_buf = make_aligned(&|i| extremes[i % extremes.len()].as_());
        let mut luma_buf = make_aligned(&|i| extremes[(i + 1) % extremes.len()].as_());
        let src = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut src_buf, STRIDE);
        let luma = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut luma_buf, STRIDE);

        for overlap_flag in [false, true] {
            let row_num = usize::from(overlap_flag);
            let data = Rav1dFilmGrainData {
                seed: 7391,
                scaling_shift: 8,
                overlap_flag,
                clip_to_restricted_range: false,
                chroma_scaling_from_luma: false,
                // AV1 spec: `uv_mult` is signed 8-bit `[-128, 127]`; `64` gives
                // `val = (src * 64) >> 6 == src`, so extreme pixels `0` and `max`
                // hit both `scaling[0]` (`[scaling - 2]`) and `scaling[max]` (`[scaling + max]`).
                uv_mult: [64, 64],
                uv_luma_mult: [0, 0],
                uv_offset: [0, 0],
                ..Default::default()
            };

            // Exercise BOTH `scaling[0]` (triggers `[scaling - 2]` before allocation start)
            // and `scaling[2]` (triggers `[scaling + MAX]` 3 bytes past last plane).
            for plane_idx in [0usize, 2] {
                let mut actual_buf = make_aligned(&|_| 0i32.as_());
                let mut expected_buf = make_aligned(&|_| 0i32.as_());
                let dst = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut actual_buf, STRIDE);
                let ref_dst = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut expected_buf, STRIDE);

                dsp.fgy_32x32xn.call(
                    &dst,
                    &src,
                    &data,
                    pw,
                    &grain.scaling[plane_idx],
                    &grain.grain_lut[0],
                    bh,
                    row_num,
                    bd,
                );
                let row_off = (row_num * FG_BLOCK_SIZE * STRIDE) as isize;
                fgy_32x32xn_rust::<BD>(
                    ref_dst.with_offset::<BD>() + row_off,
                    src.with_offset::<BD>() + row_off,
                    &data,
                    pw,
                    &grain.scaling[plane_idx],
                    &grain.grain_lut[0],
                    bh,
                    row_num,
                    bd,
                );
                let got = dst.slice::<BD, _>(..);
                let want = ref_dst.slice::<BD, _>(..);
                assert_eq!(
                    bytemuck::cast_slice::<_, u8>(&*got),
                    bytemuck::cast_slice::<_, u8>(&*want),
                    "fgy_32x32xn bpc={bpc} plane={plane_idx} overlap={overlap_flag}"
                );
            }

            // Exercise `fguv_32x32xn` across all chroma layouts and both
            // `chroma_scaling_from_luma` modes with `scaling[0]` and `scaling[2]`.
            for (layout, sx, sy) in [
                (Rav1dPixelLayoutSubSampled::I420, 1usize, 1usize),
                (Rav1dPixelLayoutSubSampled::I422, 1, 0),
                (Rav1dPixelLayoutSubSampled::I444, 0, 0),
            ] {
                for chroma_from_luma in [false, true] {
                    let mut uv_data = data.clone();
                    uv_data.chroma_scaling_from_luma = chroma_from_luma;
                    let cpw = pw >> sx;
                    let cbh = bh >> sy;
                    let plane_idx = if chroma_from_luma { 0 } else { 2 };
                    let is_uv = !chroma_from_luma;

                    let mut actual_buf = make_aligned(&|_| 0i32.as_());
                    let mut expected_buf = make_aligned(&|_| 0i32.as_());
                    let dst = Rav1dPictureDataComponent::wrap_buf::<BD>(&mut actual_buf, STRIDE);
                    let ref_dst =
                        Rav1dPictureDataComponent::wrap_buf::<BD>(&mut expected_buf, STRIDE);

                    dsp.fguv_32x32xn[layout].call(
                        layout,
                        &dst,
                        &src,
                        &uv_data,
                        cpw,
                        &grain.scaling[plane_idx],
                        &grain.grain_lut[1 + usize::from(is_uv)],
                        cbh,
                        row_num,
                        &luma,
                        is_uv,
                        false,
                        bd,
                    );
                    let c_row_off = ((row_num * FG_BLOCK_SIZE >> sy) * STRIDE) as isize;
                    let y_row_off = (row_num * FG_BLOCK_SIZE * STRIDE) as isize;
                    fguv_32x32xn_rust::<BD>(
                        ref_dst.with_offset::<BD>() + c_row_off,
                        src.with_offset::<BD>() + c_row_off,
                        &uv_data,
                        cpw,
                        &grain.scaling[plane_idx],
                        &grain.grain_lut[1 + usize::from(is_uv)],
                        cbh,
                        row_num,
                        luma.with_offset::<BD>() + y_row_off,
                        is_uv,
                        false,
                        sx != 0,
                        sy != 0,
                        bd,
                    );
                    let got = dst.slice::<BD, _>(..);
                    let want = ref_dst.slice::<BD, _>(..);
                    assert_eq!(
                        bytemuck::cast_slice::<_, u8>(&*got),
                        bytemuck::cast_slice::<_, u8>(&*want),
                        "fguv_32x32xn bpc={bpc} sx={sx} sy={sy} from_luma={chroma_from_luma} overlap={overlap_flag}"
                    );
                }
            }
        }
    }

    #[cfg(feature = "bitdepth_8")]
    #[test]
    fn fgy_and_fguv_scaling_extremes_8bpc() {
        check_scaling_boundaries(BitDepth8::new(()), 8, &[0, 1, 253, 254, 255]);
    }

    #[cfg(feature = "bitdepth_16")]
    #[test]
    fn fgy_and_fguv_scaling_extremes_10bpc() {
        check_scaling_boundaries(BitDepth16::new(1023), 10, &[0, 1, 1021, 1022, 1023]);
    }

    #[cfg(feature = "bitdepth_16")]
    #[test]
    fn fgy_and_fguv_scaling_extremes_12bpc() {
        check_scaling_boundaries(BitDepth16::new(4095), 12, &[0, 1, 4093, 4094, 4095]);
    }
}
