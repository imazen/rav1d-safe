#![forbid(unsafe_code)]

use crate::include::common::bitdepth::BPC;
use crate::include::common::bitdepth::BitDepth;
use crate::include::common::intops::ulog2;
use crate::include::dav1d::headers::Rav1dPixelLayout;
use crate::include::dav1d::picture::PicOffset;
use crate::src::align::Align16;
use crate::src::align::Aligned;
use crate::src::align::AlignedVec64;
use crate::src::cdef::CdefEdgeFlags;
use crate::src::disjoint_mut::DisjointMut;
use crate::src::internal::Rav1dContext;
use crate::src::internal::Rav1dFrameData;
use crate::src::internal::Rav1dTaskContext;
use crate::src::pic_or_buf::PicOrBuf;
use crate::src::strided::Strided as _;
use crate::src::strided::WithStride;
use crate::src::with_offset::WithOffset;
use bitflags::bitflags;
#[allow(non_camel_case_types)]
type ptrdiff_t = isize;
use std::cmp;
use std::ffi::c_int;
use std::ffi::c_uint;

bitflags! {
    #[derive(Clone, Copy)]
    struct Backup2x8Flags: u8 {
        const Y = 1 << 0;
        const UV = 1 << 1;
    }
}

impl Backup2x8Flags {
    pub const fn select(&self, select: bool) -> Self {
        if select { *self } else { Self::empty() }
    }
}

/// `dst_buf` is a buffer of [`BitDepth::Pixel`] elements.
fn backup2lines<BD: BitDepth>(
    dst_buf: &DisjointMut<AlignedVec64<u8>>,
    dst_off: [usize; 3],
    src: [PicOffset; 3],
    layout: Rav1dPixelLayout,
) {
    // Copy 2 rows per-row to avoid stride-wide guards overlapping with
    // concurrent tile threads' mutable guards. `dst_off` is already adjusted
    // for negative strides in `decode.rs` (`cdef_line`), so stepping `row`
    // in `0..2` by `row * stride` walks rows 6 and 7 (luma) and 2,3 or 6,7
    // (chroma) identically for both stride signs.
    let y_stride = src[0].pixel_stride::<BD>();
    let abs_stride = y_stride.unsigned_abs();
    let y_src = src[0] + 6 * y_stride;
    for row in 0..2 {
        let src_row = y_src + (row as isize * y_stride);
        let dst_row_off = dst_off[0].wrapping_add_signed(row as isize * y_stride);
        BD::pixel_copy(
            &mut dst_buf.mut_slice_as((dst_row_off.., ..abs_stride)),
            &src_row.slice::<BD>(abs_stride),
            abs_stride,
        );
    }

    if layout == Rav1dPixelLayout::I400 {
        return;
    }

    for pl in 1..3 {
        let uv_stride = src[pl].pixel_stride::<BD>();
        let uv_abs_stride = uv_stride.unsigned_abs();
        let uv_src_strides = match layout {
            Rav1dPixelLayout::I420 => 2,
            _ => 6,
        };
        let uv_src = src[pl] + uv_src_strides * uv_stride;
        for row in 0..2 {
            let src_row = uv_src + (row as isize * uv_stride);
            let dst_row_off = dst_off[pl].wrapping_add_signed(row as isize * uv_stride);
            BD::pixel_copy(
                &mut dst_buf.mut_slice_as((dst_row_off.., ..uv_abs_stride)),
                &src_row.slice::<BD>(uv_abs_stride),
                uv_abs_stride,
            );
        }
    }
}

#[inline(always)]
fn backup2x8<BD: BitDepth>(
    dst: &mut [[[BD::Pixel; 2]; 8]; 3],
    src: &[PicOffset; 3],
    x_off: c_int,
    layout: Rav1dPixelLayout,
    flag: Backup2x8Flags,
) {
    let x_off = x_off as isize;

    if flag.contains(Backup2x8Flags::Y) {
        // 8 rows x 2 pixels: `for_rows` decides whether that is 8 registrations
        // or one, on the same `tile_threading_active()` latch as `block_mut`.
        (src[0] + (x_off - 2)).for_rows::<BD, _>(2, 8, |y, row| {
            let y_dst = &mut dst[0][y];
            let y_len = y_dst.len();
            BD::pixel_copy(y_dst, row, y_len);
        });
    }

    if layout == Rav1dPixelLayout::I400 || !flag.contains(Backup2x8Flags::UV) {
        return;
    }

    let ss_ver = (layout == Rav1dPixelLayout::I420) as c_int;
    let ss_hor = (layout != Rav1dPixelLayout::I444) as c_int;

    let x_off = x_off >> ss_hor;
    let uv_rows = 8usize >> ss_ver;
    for pl in 1..3 {
        (src[pl] + (x_off - 2)).for_rows::<BD, _>(2, uv_rows, |y, row| {
            let uv_dst = &mut dst[pl][y];
            let uv_len = uv_dst.len();
            BD::pixel_copy(uv_dst, row, uv_len);
        });
    }
}

fn adjust_strength(strength: u8, var: c_uint) -> c_int {
    if var == 0 {
        return 0;
    }

    let i = if var >> 6 != 0 {
        cmp::min(ulog2(var >> 6), 12 as c_int)
    } else {
        0
    };

    strength as c_int * (4 + i) + 8 >> 4
}

#[cfg(all(
    target_arch = "x86_64",
    feature = "bitdepth_8",
    not(use_asm),
    not(feature = "__simd_test")
))]
pub(crate) use strip_8bpc::CdefStripScratch;

#[cfg(all(
    target_arch = "x86_64",
    feature = "bitdepth_8",
    not(use_asm),
    not(feature = "__simd_test")
))]
mod strip_8bpc {
    use super::*;
    use crate::include::common::bitdepth::BitDepth8;

    /// Per-worker reusable scratch for strip-staged 8bpc AVX2 CDEF.
    #[derive(Default)]
    pub(crate) struct CdefStripScratch {
        active: Vec<ActiveCdefBlock>,
        strip_u16: Vec<u16>,
        out_u8: Vec<u8>,
        runs: Vec<(usize, usize)>,
    }

    impl CdefStripScratch {
        /// Pre-reserve all buffers for a strip of up to `n_blocks` 8px blocks.
        /// Returns `false` on allocation failure so the caller can fall back to the
        /// block-by-block path without partial writes.
        fn try_ensure_capacity(&mut self, n_blocks: usize) -> bool {
            let Some(max_strip_stride) = n_blocks
                .checked_mul(8)
                .and_then(|v| v.checked_add(4 + 8 + 7))
                .map(|v| v & !7)
            else {
                return false;
            };
            let Some(max_strip_u16) = max_strip_stride.checked_mul(12) else {
                return false;
            };
            let Some(max_out_u8) = n_blocks.checked_mul(8 * 8) else {
                return false;
            };
            if self.active.capacity() < n_blocks
                && self
                    .active
                    .try_reserve(n_blocks - self.active.len())
                    .is_err()
            {
                return false;
            }
            if self.runs.capacity() < n_blocks
                && self.runs.try_reserve(n_blocks - self.runs.len()).is_err()
            {
                return false;
            }
            if self.strip_u16.len() < max_strip_u16 {
                if self
                    .strip_u16
                    .try_reserve(max_strip_u16 - self.strip_u16.len())
                    .is_err()
                {
                    return false;
                }
                self.strip_u16.resize(max_strip_u16, CDEF_VERY_LARGE_U16);
            }
            if self.out_u8.len() < max_out_u8 {
                if self
                    .out_u8
                    .try_reserve(max_out_u8 - self.out_u8.len())
                    .is_err()
                {
                    return false;
                }
                self.out_u8.resize(max_out_u8, 0);
            }
            true
        }
    }

    #[derive(Clone, Copy)]
    struct ActiveCdefBlock {
        blk_idx: u16,
        y_pri_lvl: u8,
        y_sec_lvl: u8,
        uv_pri_lvl: u8,
        uv_sec_lvl: u8,
        dir: u8,
    }

    const CDEF_VERY_LARGE_U16: u16 = 0xC000;

    #[inline]
    fn widen_row_u8_to_u16(dst_row: &mut [u16], copy_col: usize, src: &[u8]) {
        let n = src.len();
        if copy_col > 0 {
            dst_row[..copy_col].fill(CDEF_VERY_LARGE_U16);
        }
        dst_row[copy_col..copy_col + n]
            .iter_mut()
            .zip(src)
            .for_each(|(d, &s)| *d = s as u16);
        dst_row[copy_col + n..].fill(CDEF_VERY_LARGE_U16);
    }

    type CdefLineBufRef<'a> = (&'a DisjointMut<AlignedVec64<u8>>, usize);

    enum CdefBotSource<'a> {
        None,
        Pic(PicOffset<'a>),
        LineBuf(CdefLineBufRef<'a>),
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_strip_plane_8bpc(
        strip_u16: &mut [u16],
        pic_row0: PicOffset,
        stride: ptrdiff_t,
        top_buf: Option<CdefLineBufRef>,
        bot_src: CdefBotSource,
        min_blk: usize,
        max_blk: usize,
        n_blocks: usize,
        bw_px: usize,
        bh_px: usize,
        need_halo: bool,
    ) -> usize {
        let x_start = min_blk * bw_px;
        let span_w = (max_blk - min_blk) * bw_px;
        let left_pad = if min_blk > 0 { 2usize } else { 0 };
        let right_pad = if max_blk < n_blocks { 2usize } else { 0 };
        let read_x = x_start - left_pad;
        let read_len = left_pad + span_w + right_pad;
        let copy_col = 2 - left_pad;
        // +4 for left/right 2px halo, +8 guard elements for 8-lane SIMD loads on 4px-wide blocks.
        let strip_stride = (span_w + 4 + 8 + 7) & !7;

        // Center rows: 1 single-row DisjointMut slice per picture row (MAX_ROWS_TT == 1).
        for y in 0..bh_px {
            let row_pic = pic_row0 + (y as isize * stride) + read_x as isize;
            let src = row_pic.slice::<BitDepth8>(read_len);
            let dst_off = (2 + y) * strip_stride;
            widen_row_u8_to_u16(
                &mut strip_u16[dst_off..dst_off + strip_stride],
                copy_col,
                &src[..read_len],
            );
        }

        if !need_halo {
            return strip_stride;
        }

        // Top 2 halo rows: ALWAYS from cdef_line_buf / lr_line_buf (never picture).
        if let Some((buf, top_base)) = top_buf {
            let row0_start = top_base.wrapping_add(read_x);
            for dy in 0..2usize {
                let off = row0_start.wrapping_add_signed(dy as isize * stride);
                let src = buf.slice_as::<_, u8>((off.., ..read_len));
                let dst_off = dy * strip_stride;
                widen_row_u8_to_u16(
                    &mut strip_u16[dst_off..dst_off + strip_stride],
                    copy_col,
                    &src[..read_len],
                );
            }
        } else {
            strip_u16[..2 * strip_stride].fill(CDEF_VERY_LARGE_U16);
        }

        // Bottom 2 halo rows: picture (1 single-row slice per row) or line buffer.
        match bot_src {
            CdefBotSource::Pic(bot_pic) => {
                for dy in 0..2usize {
                    let row_pic = bot_pic + (dy as isize * stride) + read_x as isize;
                    let src = row_pic.slice::<BitDepth8>(read_len);
                    let dst_off = (2 + bh_px + dy) * strip_stride;
                    widen_row_u8_to_u16(
                        &mut strip_u16[dst_off..dst_off + strip_stride],
                        copy_col,
                        &src[..read_len],
                    );
                }
            }
            CdefBotSource::LineBuf((buf, bot_base)) => {
                let row0_start = bot_base.wrapping_add(read_x);
                for dy in 0..2usize {
                    let off = row0_start.wrapping_add_signed(dy as isize * stride);
                    let src = buf.slice_as::<_, u8>((off.., ..read_len));
                    let dst_off = (2 + bh_px + dy) * strip_stride;
                    widen_row_u8_to_u16(
                        &mut strip_u16[dst_off..dst_off + strip_stride],
                        copy_col,
                        &src[..read_len],
                    );
                }
            }
            CdefBotSource::None => {
                let dst_off = (2 + bh_px) * strip_stride;
                strip_u16[dst_off..dst_off + 2 * strip_stride].fill(CDEF_VERY_LARGE_U16);
            }
        }

        strip_stride
    }

    fn writeback_runs_8bpc(
        runs: &[(usize, usize)],
        out_u8: &[u8],
        out_stride: usize,
        pic_row0: PicOffset,
        stride: ptrdiff_t,
        x_start: usize,
        bh_px: usize,
    ) {
        for &(rx0, rx1) in runs {
            let run_len = rx1 - rx0;
            let frame_x = x_start + rx0;
            for y in 0..bh_px {
                let dst_row = pic_row0 + (y as isize * stride) + frame_x as isize;
                let src_off = y * out_stride + rx0;
                dst_row
                    .slice_mut::<BitDepth8>(run_len)
                    .copy_from_slice(&out_u8[src_off..src_off + run_len]);
            }
        }
    }

    #[inline]
    fn push_active_run(runs: &mut Vec<(usize, usize)>, x_local: usize, bw_px: usize) {
        if let Some(last) = runs.last_mut()
            && last.1 == x_local
        {
            last.1 = x_local + bw_px;
        } else {
            runs.push((x_local, x_local + bw_px));
        }
    }

    /// Compute the top and bottom 2-row halo sources for plane `pl` (`0` = Y, `1..=2` = UV).
    ///
    /// Preserves the concurrency halo invariants:
    /// - `sbrow_start && by == by_start`: top comes from `cdef_lpf_line`/`lr_lpf_line` (never picture).
    /// - `!sbrow_start && by + 2 >= by_end`: bottom comes from `cdef_lpf_line`/`lr_lpf_line` (never picture).
    #[allow(clippy::too_many_arguments)]
    fn cdef_strip_halo_sources<'a>(
        f: &'a Rav1dFrameData,
        pic_row0: PicOffset<'a>,
        pl: usize,
        stride: ptrdiff_t,
        bh_px: isize,
        have_tt: bool,
        sb128: u8,
        resize: bool,
        sbrow_start: bool,
        by: c_int,
        by_start: c_int,
        by_end: c_int,
        sby: c_int,
        tf: bool,
        have_top: bool,
        have_bot: bool,
    ) -> (Option<CdefLineBufRef<'a>>, CdefBotSource<'a>) {
        let cdef_line_rows = if pl == 0 { 4 } else { 8 };
        let top = if have_top {
            if have_tt && sbrow_start && by == by_start {
                if resize {
                    Some((
                        &f.lf.cdef_line_buf,
                        f.lf.cdef_lpf_line[pl]
                            .wrapping_add_signed(((sby - 1) * 4) as isize * stride),
                    ))
                } else {
                    let line = sby * (4 << sb128) - 4;
                    Some((
                        &f.lf.lr_line_buf,
                        f.lf.lr_lpf_line[pl].wrapping_add_signed(line as isize * stride),
                    ))
                }
            } else {
                Some((
                    &f.lf.cdef_line_buf,
                    f.lf.cdef_line[tf as usize][pl].wrapping_add_signed(
                        have_tt as isize * (sby * cdef_line_rows) as isize * stride,
                    ),
                ))
            }
        } else {
            None
        };

        let bot = if have_bot {
            if have_tt && !sbrow_start && by + 2 >= by_end {
                if resize {
                    CdefBotSource::LineBuf((
                        &f.lf.cdef_line_buf,
                        f.lf.cdef_lpf_line[pl].wrapping_add_signed((sby * 4 + 2) as isize * stride),
                    ))
                } else {
                    let line = sby * (4 << sb128) + 4 * sb128 as c_int + 2;
                    CdefBotSource::LineBuf((
                        &f.lf.lr_line_buf,
                        f.lf.lr_lpf_line[pl].wrapping_add_signed(line as isize * stride),
                    ))
                }
            } else {
                CdefBotSource::Pic(pic_row0 + bh_px * stride)
            }
        } else {
            CdefBotSource::None
        };

        (top, bot)
    }

    #[cfg(test)]
    static STRIP_AVX2_CALLS: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    #[allow(clippy::too_many_arguments)]
    pub(super) fn rav1d_cdef_brow_staged_8bpc(
        token: archmage::prelude::Desktop64,
        c: &Rav1dContext,
        tc: &mut Rav1dTaskContext,
        f: &Rav1dFrameData,
        p: [PicOffset; 3],
        lflvl_offset: i32,
        by_start: c_int,
        by_end: c_int,
        sbrow_start: bool,
        sby: c_int,
    ) -> bool {
        use crate::src::safe_simd::cdef::strip_avx2::{
            cdef_filter_strip_avx2_8bpc, cdef_find_dir_strip_avx2_8bpc, cdef_strip_directions,
        };

        let n_blocks = (f.bw as usize).div_ceil(2);
        let scratch = &mut tc.cdef_strip;
        if !scratch.try_ensure_capacity(n_blocks) {
            return false;
        }
        #[cfg(test)]
        STRIP_AVX2_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        let mut edges: CdefEdgeFlags = if by_start > 0 {
            CdefEdgeFlags::HAVE_BOTTOM | CdefEdgeFlags::HAVE_TOP
        } else {
            CdefEdgeFlags::HAVE_BOTTOM
        };
        let mut ptrs = p;
        let sbsz = 16;
        let sb64w = f.sb128w << 1;
        let frame_hdr = &***f.frame_hdr.as_ref().unwrap();
        let damping = frame_hdr.cdef.damping as c_int;
        let layout: Rav1dPixelLayout = f.cur.p.layout;
        let ss_ver = (layout == Rav1dPixelLayout::I420) as c_int;
        let ss_hor = (layout != Rav1dPixelLayout::I444) as c_int;
        let uv_bw = 8usize >> ss_hor;
        let uv_bh = 8usize >> ss_ver;

        static UV_DIRS: [[u8; 8]; 2] = [[0, 1, 2, 3, 4, 5, 6, 7], [7, 0, 2, 4, 5, 6, 6, 6]];
        let uv_dir: &[u8; 8] = &UV_DIRS[(layout == Rav1dPixelLayout::I422) as usize];

        let have_tt = c.tc.len() > 1;
        let sb128 = f.seq_hdr.as_ref().unwrap().sb128;
        let resize = frame_hdr.size.width[0] != frame_hdr.size.width[1];
        let y_stride: ptrdiff_t = BitDepth8::pxstride(f.cur.stride[0]);
        let uv_stride: ptrdiff_t = BitDepth8::pxstride(f.cur.stride[1]);

        for by in (by_start..by_end).step_by(2) {
            let tf = tc.top_pre_cdef_toggle != 0;
            let by_idx = (by & 30) >> 1;
            if by + 2 >= f.bh {
                edges.remove(CdefEdgeFlags::HAVE_BOTTOM);
            }

            if (!have_tt || sbrow_start || (by + 2) < by_end)
                && edges.contains(CdefEdgeFlags::HAVE_BOTTOM)
            {
                let cdef_top_bak = [
                    f.lf.cdef_line[!tf as usize][0]
                        .wrapping_add_signed(have_tt as isize * sby as isize * 4 * y_stride),
                    f.lf.cdef_line[!tf as usize][1]
                        .wrapping_add_signed(have_tt as isize * sby as isize * 8 * uv_stride),
                    f.lf.cdef_line[!tf as usize][2]
                        .wrapping_add_signed(have_tt as isize * sby as isize * 8 * uv_stride),
                ];
                backup2lines::<BitDepth8>(&f.lf.cdef_line_buf, cdef_top_bak, ptrs, layout);
            }

            // Collect active CDEF blocks in this horizontal strip.
            scratch.active.clear();
            let mut y_min_blk = usize::MAX;
            let mut y_max_blk = 0usize;
            let mut uv_min_blk = usize::MAX;
            let mut uv_max_blk = 0usize;
            let mut any_y_dir = false;
            let mut any_y_filt = false;
            let mut any_uv_filt = false;

            for sbx in 0..sb64w {
                let sb128x = sbx >> 1;
                let sb64_idx = ((by & sbsz) >> 3) + (sbx & 1);
                let cdef_idx = f.lf.mask[(lflvl_offset + sb128x) as usize].cdef_idx
                    [sb64_idx as usize]
                    .get() as c_int;
                if cdef_idx == -1 {
                    continue;
                }
                let y_lvl = frame_hdr.cdef.y_strength[cdef_idx as usize];
                let uv_lvl = frame_hdr.cdef.uv_strength[cdef_idx as usize];
                if y_lvl == 0 && uv_lvl == 0 {
                    continue;
                }

                let noskip_row =
                    &f.lf.mask[(lflvl_offset + sb128x) as usize].noskip_mask[by_idx as usize];
                let noskip_mask = (noskip_row[1].get() as u32) << 16 | noskip_row[0].get() as u32;
                if noskip_mask == 0 {
                    continue;
                }

                let y_pri_lvl = y_lvl >> 2;
                let mut y_sec_lvl = y_lvl & 3;
                y_sec_lvl += (y_sec_lvl == 3) as u8;

                let uv_pri_lvl = uv_lvl >> 2;
                let mut uv_sec_lvl = uv_lvl & 3;
                uv_sec_lvl += (uv_sec_lvl == 3) as u8;

                let need_dir = y_pri_lvl != 0 || uv_pri_lvl != 0;
                let need_y = y_lvl != 0;
                let need_uv = uv_lvl != 0 && layout != Rav1dPixelLayout::I400;

                for bx in (sbx * sbsz..cmp::min((sbx + 1) * sbsz, f.bw)).step_by(2) {
                    let bx_mask: u32 = 3 << (bx & 30);
                    if noskip_mask & bx_mask == 0 {
                        continue;
                    }
                    let blk_idx = (bx >> 1) as usize;
                    if need_dir || need_y {
                        if blk_idx < y_min_blk {
                            y_min_blk = blk_idx;
                        }
                        y_max_blk = blk_idx + 1;
                        any_y_dir |= need_dir;
                        any_y_filt |= need_y;
                    }
                    if need_uv {
                        if blk_idx < uv_min_blk {
                            uv_min_blk = blk_idx;
                        }
                        uv_max_blk = blk_idx + 1;
                        any_uv_filt = true;
                    }
                    scratch.active.push(ActiveCdefBlock {
                        blk_idx: blk_idx as u16,
                        y_pri_lvl,
                        y_sec_lvl,
                        uv_pri_lvl,
                        uv_sec_lvl,
                        dir: 0,
                    });
                }
            }

            let have_top = edges.contains(CdefEdgeFlags::HAVE_TOP);
            let have_bot = edges.contains(CdefEdgeFlags::HAVE_BOTTOM);

            // Pass 1: Y plane (direction search + optional luma filtering).
            if any_y_dir || any_y_filt {
                let (y_top, y_bot) = cdef_strip_halo_sources(
                    f,
                    ptrs[0],
                    0,
                    y_stride,
                    8,
                    have_tt,
                    sb128,
                    resize,
                    sbrow_start,
                    by,
                    by_start,
                    by_end,
                    sby,
                    tf,
                    have_top,
                    have_bot,
                );

                let strip_stride = stage_strip_plane_8bpc(
                    &mut scratch.strip_u16,
                    ptrs[0],
                    y_stride,
                    y_top,
                    y_bot,
                    y_min_blk,
                    y_max_blk,
                    n_blocks,
                    8,
                    8,
                    any_y_filt,
                );

                let out_stride = (y_max_blk - y_min_blk) * 8;
                if any_y_filt {
                    scratch.runs.clear();
                }
                let dirs = cdef_strip_directions(strip_stride);

                for blk in &mut scratch.active {
                    let idx = blk.blk_idx as usize;
                    let need_dir = blk.y_pri_lvl != 0 || blk.uv_pri_lvl != 0;
                    let need_y = blk.y_pri_lvl != 0 || blk.y_sec_lvl != 0;
                    if !need_dir && !need_y {
                        continue;
                    }
                    let x_local = (idx - y_min_blk) * 8;
                    let base_off = 2 * strip_stride + 2 + x_local;

                    let mut variance = 0;
                    let dir = if need_dir {
                        let d = cdef_find_dir_strip_avx2_8bpc(
                            token,
                            &scratch.strip_u16,
                            base_off,
                            strip_stride,
                            &mut variance,
                        );
                        blk.dir = d as u8;
                        d as usize
                    } else {
                        0
                    };

                    let (pri, sec, fdir) = if blk.y_pri_lvl != 0 {
                        (
                            adjust_strength(blk.y_pri_lvl, variance),
                            blk.y_sec_lvl as c_int,
                            dir,
                        )
                    } else {
                        (0, blk.y_sec_lvl as c_int, 0)
                    };
                    if pri != 0 || sec != 0 {
                        cdef_filter_strip_avx2_8bpc(
                            token,
                            &scratch.strip_u16,
                            base_off,
                            strip_stride,
                            &dirs,
                            &mut scratch.out_u8,
                            x_local,
                            out_stride,
                            8,
                            8,
                            fdir,
                            pri,
                            sec,
                            damping,
                        );
                        push_active_run(&mut scratch.runs, x_local, 8);
                    }
                }

                if any_y_filt && !scratch.runs.is_empty() {
                    writeback_runs_8bpc(
                        &scratch.runs,
                        &scratch.out_u8,
                        out_stride,
                        ptrs[0],
                        y_stride,
                        y_min_blk * 8,
                        8,
                    );
                }
            }

            // Pass 2: U and V planes (if any chroma CDEF active).
            if any_uv_filt {
                let out_stride = (uv_max_blk - uv_min_blk) * uv_bw;

                for pl in 1..=2 {
                    let (uv_top, uv_bot) = cdef_strip_halo_sources(
                        f,
                        ptrs[pl],
                        pl,
                        uv_stride,
                        uv_bh as isize,
                        have_tt,
                        sb128,
                        resize,
                        sbrow_start,
                        by,
                        by_start,
                        by_end,
                        sby,
                        tf,
                        have_top,
                        have_bot,
                    );

                    let strip_stride = stage_strip_plane_8bpc(
                        &mut scratch.strip_u16,
                        ptrs[pl],
                        uv_stride,
                        uv_top,
                        uv_bot,
                        uv_min_blk,
                        uv_max_blk,
                        n_blocks,
                        uv_bw,
                        uv_bh,
                        true,
                    );
                    let dirs = cdef_strip_directions(strip_stride);
                    scratch.runs.clear();

                    for blk in &scratch.active {
                        if blk.uv_pri_lvl == 0 && blk.uv_sec_lvl == 0 {
                            continue;
                        }
                        let x_local = (blk.blk_idx as usize - uv_min_blk) * uv_bw;
                        let base_off = 2 * strip_stride + 2 + x_local;
                        let uvdir = if blk.uv_pri_lvl != 0 {
                            uv_dir[blk.dir as usize] as usize
                        } else {
                            0
                        };

                        cdef_filter_strip_avx2_8bpc(
                            token,
                            &scratch.strip_u16,
                            base_off,
                            strip_stride,
                            &dirs,
                            &mut scratch.out_u8,
                            x_local,
                            out_stride,
                            uv_bw,
                            uv_bh,
                            uvdir,
                            blk.uv_pri_lvl as c_int,
                            blk.uv_sec_lvl as c_int,
                            damping - 1,
                        );
                        push_active_run(&mut scratch.runs, x_local, uv_bw);
                    }

                    if !scratch.runs.is_empty() {
                        writeback_runs_8bpc(
                            &scratch.runs,
                            &scratch.out_u8,
                            out_stride,
                            ptrs[pl],
                            uv_stride,
                            uv_min_blk * uv_bw,
                            uv_bh,
                        );
                    }
                }
            }

            ptrs[0] += 8 * ptrs[0].pixel_stride::<BitDepth8>();
            ptrs[1] += 8 * (ptrs[1].pixel_stride::<BitDepth8>() >> ss_ver);
            ptrs[2] += 8 * (ptrs[2].pixel_stride::<BitDepth8>() >> ss_ver);
            tc.top_pre_cdef_toggle ^= 1 as c_int;
            edges.insert(CdefEdgeFlags::HAVE_TOP);
        }
        true
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Directly tests `stage_strip_plane_8bpc` and `writeback_runs_8bpc` across
        /// positive and negative picture strides, all 3 `CdefBotSource` variants
        /// (`Pic`, `LineBuf`, `None`), `top_buf = Some/None`, left/right frame
        /// boundaries, and sparse split active runs.
        #[cfg(not(use_c_ffi))]
        #[test]
        fn stage_and_writeback_strip_parity() {
            use crate::include::dav1d::picture::Rav1dPictureDataComponent;
            use crate::include::dav1d::picture::Rav1dPictureDataComponentInner;
            use crate::src::disjoint_mut::dm_new;

            const STRIDE: usize = 64;
            const ROWS: usize = 16;
            const N_BLOCKS: usize = 8; // 64 px wide in 8px blocks

            for &neg_stride in &[false, true] {
                let stride: ptrdiff_t = if neg_stride {
                    -(STRIDE as ptrdiff_t)
                } else {
                    STRIDE as ptrdiff_t
                };
                let mut pic_bytes = vec![0u8; ROWS * STRIDE];
                for (i, b) in pic_bytes.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(37) + 13) & 0xFF) as u8;
                }
                let comp = Rav1dPictureDataComponent::from_parts(
                    Rav1dPictureDataComponentInner::from_slice_copy(&pic_bytes),
                    stride,
                );
                // `comp.with_offset()` starts at row 0 (positive stride) or row ROWS-1
                // (negative stride), so `+ 4 * stride` lands at buffer row 4 or 11.
                let row0_idx = if neg_stride { ROWS - 1 - 4 } else { 4 };
                let pic_row0 = comp.with_offset::<BitDepth8>() + 4 * stride;

                let mut line_vec = AlignedVec64::new();
                line_vec.resize(8 * STRIDE, 0u8);
                for (i, b) in line_vec.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(73) + 5) & 0xFF) as u8;
                }
                let line_buf = dm_new(line_vec);
                let top_base = if neg_stride { 3 * STRIDE } else { STRIDE };
                let bot_base = if neg_stride { 6 * STRIDE } else { 4 * STRIDE };

                let mut strip_u16 = vec![CDEF_VERY_LARGE_U16; 12 * 128];

                for &(min_blk, max_blk) in &[(0usize, 8usize), (0, 3), (2, 6), (5, 8)] {
                    for &has_top in &[false, true] {
                        for bot_kind in 0..3u8 {
                            let top_buf = has_top.then_some((&line_buf, top_base));
                            let bot_src = match bot_kind {
                                0 => CdefBotSource::None,
                                1 => CdefBotSource::Pic(pic_row0 + 8 * stride),
                                _ => CdefBotSource::LineBuf((&line_buf, bot_base)),
                            };
                            let sstride = stage_strip_plane_8bpc(
                                &mut strip_u16,
                                pic_row0,
                                stride,
                                top_buf,
                                bot_src,
                                min_blk,
                                max_blk,
                                N_BLOCKS,
                                8,
                                8,
                                true,
                            );
                            let span_w = (max_blk - min_blk) * 8;
                            let left_pad = if min_blk > 0 { 2usize } else { 0 };
                            let right_pad = if max_blk < N_BLOCKS { 2usize } else { 0 };
                            let read_x = min_blk * 8 - left_pad;
                            let copy_col = 2 - left_pad;

                            // Verify center 8 rows + left/right padding sentinels.
                            for y in 0..8usize {
                                let row_off = (2 + y) * sstride;
                                for c in 0..copy_col {
                                    assert_eq!(strip_u16[row_off + c], CDEF_VERY_LARGE_U16);
                                }
                                let pic_r = (row0_idx as isize
                                    + y as isize * if neg_stride { -1 } else { 1 })
                                    as usize;
                                for dx in 0..left_pad + span_w + right_pad {
                                    assert_eq!(
                                        strip_u16[row_off + copy_col + dx],
                                        pic_bytes[pic_r * STRIDE + read_x + dx] as u16
                                    );
                                }
                                assert_eq!(
                                    strip_u16[row_off + copy_col + left_pad + span_w + right_pad],
                                    CDEF_VERY_LARGE_U16
                                );
                            }
                            // Verify top 2 halo rows.
                            for dy in 0..2usize {
                                let row_off = dy * sstride;
                                if !has_top {
                                    assert!(
                                        strip_u16[row_off..row_off + sstride]
                                            .iter()
                                            .all(|&v| v == CDEF_VERY_LARGE_U16)
                                    );
                                } else {
                                    let lb_off = top_base
                                        .wrapping_add(read_x)
                                        .wrapping_add_signed(dy as isize * stride);
                                    let lb = line_buf.slice_as::<_, u8>((
                                        lb_off..,
                                        ..left_pad + span_w + right_pad,
                                    ));
                                    for dx in 0..left_pad + span_w + right_pad {
                                        assert_eq!(
                                            strip_u16[row_off + copy_col + dx],
                                            lb[dx] as u16
                                        );
                                    }
                                }
                            }
                            // Verify bottom 2 halo rows.
                            for dy in 0..2usize {
                                let row_off = (10 + dy) * sstride;
                                match bot_kind {
                                    0 => assert!(
                                        strip_u16[row_off..row_off + sstride]
                                            .iter()
                                            .all(|&v| v == CDEF_VERY_LARGE_U16)
                                    ),
                                    1 => {
                                        let pic_r = (row0_idx as isize
                                            + (8 + dy) as isize * if neg_stride { -1 } else { 1 })
                                            as usize;
                                        for dx in 0..left_pad + span_w + right_pad {
                                            assert_eq!(
                                                strip_u16[row_off + copy_col + dx],
                                                pic_bytes[pic_r * STRIDE + read_x + dx] as u16
                                            );
                                        }
                                    }
                                    _ => {
                                        let lb_off = bot_base
                                            .wrapping_add(read_x)
                                            .wrapping_add_signed(dy as isize * stride);
                                        let lb = line_buf.slice_as::<_, u8>((
                                            lb_off..,
                                            ..left_pad + span_w + right_pad,
                                        ));
                                        for dx in 0..left_pad + span_w + right_pad {
                                            assert_eq!(
                                                strip_u16[row_off + copy_col + dx],
                                                lb[dx] as u16
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Verify sparse writeback_runs_8bpc writes only active runs and leaves gaps untouched.
                let mut runs = Vec::new();
                push_active_run(&mut runs, 0, 8);
                push_active_run(&mut runs, 8, 8); // coalesces to (0, 16)
                push_active_run(&mut runs, 24, 8); // leaves gap [16..24) untouched
                assert_eq!(runs, vec![(0, 16), (24, 32)]);

                let out_stride = 32usize;
                let mut out_u8 = vec![0u8; 8 * out_stride];
                for (i, b) in out_u8.iter_mut().enumerate() {
                    *b = ((i + 0xA0) & 0xFF) as u8;
                }
                let x_start = 8usize;
                writeback_runs_8bpc(&runs, &out_u8, out_stride, pic_row0, stride, x_start, 8);

                for y in 0..8usize {
                    let row_pic = pic_row0 + (y as isize * stride);
                    let row_guard = row_pic.slice::<BitDepth8>(STRIDE);
                    let orig_r =
                        (row0_idx as isize + y as isize * if neg_stride { -1 } else { 1 }) as usize;
                    for x in 0..STRIDE {
                        let expected = if (x >= x_start && x < x_start + 16)
                            || (x >= x_start + 24 && x < x_start + 32)
                        {
                            out_u8[y * out_stride + (x - x_start)]
                        } else {
                            pic_bytes[orig_r * STRIDE + x]
                        };
                        assert_eq!(row_guard[x], expected, "neg={neg_stride} ({x},{y})");
                    }
                }
            }
        }

        /// Exercises `rav1d_cdef_brow_staged_8bpc` end-to-end even on AVX-512 hosts
        /// by using `for_each_token_permutation` to disable AVX-512 while keeping
        /// AVX2 enabled, checking byte-exact parity against scalar on multi-tile,
        /// superres/resize, monochrome (I400), I444, and inter committed vectors.
        #[test]
        fn staged_cdef_avx2_only_matches_scalar_on_committed_vectors() {
            use crate::{Decoder, Planes, Settings, Strictness};
            use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

            const VECTORS: &[(&str, &[u8])] = &[
                (
                    "tile_threading_cdef_lpf_race",
                    include_bytes!("../tests/crash_vectors/tile_threading_cdef_lpf_race.obu"),
                ),
                (
                    "i8_420_tiles2x2_128x128",
                    include_bytes!("../tests/gen_vectors/i8_420_tiles2x2_128x128.obu"),
                ),
                (
                    "i8_420_sr12_128x128",
                    include_bytes!("../tests/gen_vectors/i8_420_sr12_128x128.obu"),
                ),
                (
                    "i8_mono_p8_q30_diag_96x96",
                    include_bytes!("../tests/gen_vectors/i8_mono_p8_q30_diag_96x96.obu"),
                ),
                (
                    "i8_444_p8_q30_diag_96x96",
                    include_bytes!("../tests/gen_vectors/i8_444_p8_q30_diag_96x96.obu"),
                ),
                (
                    "v8_420_shift8_tiles2x2_128x128",
                    include_bytes!("../tests/gen_vectors/v8_420_shift8_tiles2x2_128x128.obu"),
                ),
            ];

            fn decode_all_bytes(data: &[u8], threads: u32) -> Vec<u8> {
                let mut settings = Settings::default();
                settings.strictness = Strictness::Lenient;
                settings.threads = threads;
                settings.max_frame_delay = 1;
                let mut dec = Decoder::with_settings(settings).expect("decoder init");
                let mut out = Vec::new();
                let mut collect = |frame: crate::Frame| {
                    if let Planes::Depth8(p) = frame.planes() {
                        for row in p.y().rows() {
                            out.extend_from_slice(row);
                        }
                        if let Some(u) = p.u() {
                            for row in u.rows() {
                                out.extend_from_slice(row);
                            }
                        }
                        if let Some(v) = p.v() {
                            for row in v.rows() {
                                out.extend_from_slice(row);
                            }
                        }
                    }
                };
                if let Some(frame) = dec.decode(data).expect("decode") {
                    collect(frame);
                }
                for frame in dec.flush().expect("flush") {
                    collect(frame);
                }
                assert!(!out.is_empty());
                out
            }

            let mut saw_avx2 = false;
            let mut scalar_ref: Option<Vec<Vec<u8>>> = None;
            let mut avx2_only_out: Option<Vec<(Vec<u8>, Vec<u8>)>> = None;
            let mut avx2_strip_hits = 0usize;

            let _ = for_each_token_permutation(CompileTimePolicy::WarnStderr, |_| {
                let has_avx2 = crate::src::cpu::summon_avx2().is_some();
                let has_avx512 = crate::src::cpu::summon_avx512().is_some();
                if has_avx2 {
                    saw_avx2 = true;
                }
                if !has_avx2 && scalar_ref.is_none() {
                    scalar_ref = Some(
                        VECTORS
                            .iter()
                            .map(|(_, data)| decode_all_bytes(data, 1))
                            .collect(),
                    );
                } else if has_avx2 && !has_avx512 && avx2_only_out.is_none() {
                    let before = STRIP_AVX2_CALLS.load(std::sync::atomic::Ordering::Relaxed);
                    avx2_only_out = Some(
                        VECTORS
                            .iter()
                            .map(|(_, data)| (decode_all_bytes(data, 1), decode_all_bytes(data, 4)))
                            .collect(),
                    );
                    avx2_strip_hits =
                        STRIP_AVX2_CALLS.load(std::sync::atomic::Ordering::Relaxed) - before;
                }
            });

            let scalar_ref = scalar_ref.expect("scalar permutation must run");
            if saw_avx2 {
                let avx2_only_out =
                    avx2_only_out.expect("AVX2-without-AVX-512 permutation must run");
                assert!(
                    avx2_strip_hits > 0,
                    "AVX2-without-AVX-512 permutation must execute the strip CDEF path"
                );
                for (i, (name, _)) in VECTORS.iter().enumerate() {
                    assert_eq!(avx2_only_out[i].0, scalar_ref[i], "{name} t=1 mismatch");
                    assert_eq!(avx2_only_out[i].1, scalar_ref[i], "{name} t=4 mismatch");
                }
            }
        }

        #[test]
        fn strip_scratch_oom_returns_false_without_panicking() {
            let mut scratch = CdefStripScratch::default();
            assert!(!scratch.try_ensure_capacity(usize::MAX));
            assert!(!scratch.try_ensure_capacity(usize::MAX / 8));
            assert!(!scratch.try_ensure_capacity(usize::MAX / 64));
            assert!(scratch.try_ensure_capacity(8));
            assert!(!scratch.try_ensure_capacity(usize::MAX / 64));
        }

        #[cfg(not(use_c_ffi))]
        #[test]
        fn backup2lines_feeds_next_strip_for_both_stride_signs_and_layouts() {
            use crate::include::dav1d::picture::{
                Rav1dPictureDataComponent, Rav1dPictureDataComponentInner,
            };
            use crate::src::disjoint_mut::dm_new;

            const Y_STRIDE: usize = 128;
            const UV_STRIDE: usize = 64;
            const CANARY: u8 = 0xEE;

            for layout in [
                Rav1dPixelLayout::I420,
                Rav1dPixelLayout::I422,
                Rav1dPixelLayout::I444,
            ] {
                let uv_abs_stride = if layout == Rav1dPixelLayout::I444 {
                    Y_STRIDE
                } else {
                    UV_STRIDE
                };
                let uv_bh: usize = if layout == Rav1dPixelLayout::I420 {
                    4
                } else {
                    8
                };
                let uv_bw: usize = if layout == Rav1dPixelLayout::I444 {
                    8
                } else {
                    4
                };
                let uv_src_row0: usize = if layout == Rav1dPixelLayout::I420 {
                    2
                } else {
                    6
                };

                for sbh in [1usize, 2usize] {
                    for neg_stride in [false, true] {
                        let y_stride = if neg_stride {
                            -(Y_STRIDE as isize)
                        } else {
                            Y_STRIDE as isize
                        };
                        let uv_stride = if neg_stride {
                            -(uv_abs_stride as isize)
                        } else {
                            uv_abs_stride as isize
                        };

                        // Build 16-row Y and UV pictures where each logical row
                        // `r` has distinct byte values `r * 11 + x`.
                        let y_rows = 16usize;
                        let uv_rows = if layout == Rav1dPixelLayout::I420 {
                            8usize
                        } else {
                            16usize
                        };
                        let mut y_bytes = vec![0u8; y_rows * Y_STRIDE];
                        for r in 0..y_rows {
                            let phys = if neg_stride { y_rows - 1 - r } else { r };
                            for x in 0..Y_STRIDE {
                                y_bytes[phys * Y_STRIDE + x] = ((r * 11 + x + 1) & 0xFF) as u8;
                            }
                        }
                        let mut u_bytes = vec![0u8; uv_rows * uv_abs_stride];
                        let mut v_bytes = vec![0u8; uv_rows * uv_abs_stride];
                        for r in 0..uv_rows {
                            let phys = if neg_stride { uv_rows - 1 - r } else { r };
                            for x in 0..uv_abs_stride {
                                u_bytes[phys * uv_abs_stride + x] = ((r * 17 + x + 3) & 0xFF) as u8;
                                v_bytes[phys * uv_abs_stride + x] = ((r * 23 + x + 7) & 0xFF) as u8;
                            }
                        }

                        let y_comp = Rav1dPictureDataComponent::from_parts(
                            Rav1dPictureDataComponentInner::from_slice_copy(&y_bytes),
                            y_stride,
                        );
                        let u_comp = Rav1dPictureDataComponent::from_parts(
                            Rav1dPictureDataComponentInner::from_slice_copy(&u_bytes),
                            uv_stride,
                        );
                        let v_comp = Rav1dPictureDataComponent::from_parts(
                            Rav1dPictureDataComponentInner::from_slice_copy(&v_bytes),
                            uv_stride,
                        );

                        // Mirror `src/decode.rs:4640-4670` cdef_line_buf layout.
                        let alloc_sz = 32 + Y_STRIDE * 4 * sbh + uv_abs_stride * 8 * sbh;
                        let mut lb_vec = AlignedVec64::new();
                        lb_vec.resize(alloc_sz, CANARY);
                        let line_buf = dm_new(lb_vec);

                        let base0 = 32usize;
                        let y_line = if neg_stride {
                            [
                                base0.wrapping_add_signed(-(y_stride * (sbh as isize * 4 - 1))),
                                base0.wrapping_add_signed(-(y_stride * (sbh as isize * 4 - 3))),
                            ]
                        } else {
                            [base0, base0 + 2 * Y_STRIDE]
                        };
                        let uv_base = base0 + Y_STRIDE * 4 * sbh;
                        let uv_line = if neg_stride {
                            [
                                [
                                    uv_base
                                        .wrapping_add_signed(-(uv_stride * (sbh as isize * 8 - 1))),
                                    uv_base
                                        .wrapping_add_signed(-(uv_stride * (sbh as isize * 8 - 3))),
                                ],
                                [
                                    uv_base
                                        .wrapping_add_signed(-(uv_stride * (sbh as isize * 8 - 5))),
                                    uv_base
                                        .wrapping_add_signed(-(uv_stride * (sbh as isize * 8 - 7))),
                                ],
                            ]
                        } else {
                            [
                                [uv_base, uv_base + 2 * uv_abs_stride],
                                [uv_base + 4 * uv_abs_stride, uv_base + 6 * uv_abs_stride],
                            ]
                        };

                        let ptrs = [
                            y_comp.with_offset::<BitDepth8>(),
                            u_comp.with_offset::<BitDepth8>(),
                            v_comp.with_offset::<BitDepth8>(),
                        ];
                        for sby in 0..sbh {
                            for tf in [false, true] {
                                let slot = !tf as usize;
                                let dst_off = [
                                    y_line[slot].wrapping_add_signed(sby as isize * 4 * y_stride),
                                    uv_line[slot][0]
                                        .wrapping_add_signed(sby as isize * 8 * uv_stride),
                                    uv_line[slot][1]
                                        .wrapping_add_signed(sby as isize * 8 * uv_stride),
                                ];
                                backup2lines::<BitDepth8>(&line_buf, dst_off, ptrs, layout);

                                // Feed the backed-up lines directly into `stage_strip_plane_8bpc`
                                // for the next strip (starting at row 8 luma / row uv_bh chroma).
                                let mut strip_u16 = vec![CDEF_VERY_LARGE_U16; 12 * 160];
                                let y_sstride = stage_strip_plane_8bpc(
                                    &mut strip_u16,
                                    ptrs[0] + 8 * y_stride,
                                    y_stride,
                                    Some((&line_buf, dst_off[0])),
                                    CdefBotSource::None,
                                    0,
                                    8,
                                    8,
                                    8,
                                    8,
                                    true,
                                );
                                for dy in 0..2usize {
                                    for x in 0..64usize {
                                        let expected = (((6 + dy) * 11 + x + 1) & 0xFF) as u16;
                                        assert_eq!(
                                            strip_u16[dy * y_sstride + 2 + x],
                                            expected,
                                            "Y halo mismatch sbh={sbh} neg={neg_stride} sby={sby} tf={tf} dy={dy} x={x}"
                                        );
                                    }
                                }

                                let uv_sstride = stage_strip_plane_8bpc(
                                    &mut strip_u16,
                                    ptrs[1] + uv_bh as isize * uv_stride,
                                    uv_stride,
                                    Some((&line_buf, dst_off[1])),
                                    CdefBotSource::None,
                                    0,
                                    8,
                                    8,
                                    uv_bw,
                                    uv_bh,
                                    true,
                                );
                                for dy in 0..2usize {
                                    for x in 0..8 * uv_bw {
                                        let expected =
                                            (((uv_src_row0 + dy) * 17 + x + 3) & 0xFF) as u16;
                                        assert_eq!(
                                            strip_u16[dy * uv_sstride + 2 + x],
                                            expected,
                                            "U halo mismatch layout={} sbh={sbh} neg={neg_stride} sby={sby} tf={tf} dy={dy} x={x}",
                                            layout as u8,
                                        );
                                    }
                                }

                                // Leading 32-byte canary before cdef_line slots stays untouched.
                                assert!(
                                    line_buf
                                        .slice_as::<_, u8>(0..32)
                                        .iter()
                                        .all(|&b| b == CANARY),
                                    "leading canary clobbered neg={neg_stride} sbh={sbh}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(crate) fn rav1d_cdef_brow<BD: BitDepth>(
    c: &Rav1dContext,
    tc: &mut Rav1dTaskContext,
    f: &Rav1dFrameData,
    p: [PicOffset; 3],
    lflvl_offset: i32,
    by_start: c_int,
    by_end: c_int,
    sbrow_start: bool,
    sby: c_int,
) {
    // Strip-staged 8bpc AVX2 CDEF: keep AArch64 NEON and x86 AVX-512 on their
    // dedicated tuned kernels, and fall back cleanly to the block path on OOM.
    #[cfg(all(
        target_arch = "x86_64",
        feature = "bitdepth_8",
        not(use_asm),
        not(feature = "__simd_test")
    ))]
    if matches!(BD::BPC, BPC::BPC8)
        && crate::src::cpu::summon_avx512().is_none()
        && let Some(token) = crate::src::cpu::summon_avx2()
        && strip_8bpc::rav1d_cdef_brow_staged_8bpc(
            token,
            c,
            tc,
            f,
            p,
            lflvl_offset,
            by_start,
            by_end,
            sbrow_start,
            sby,
        )
    {
        return;
    }

    let bd = BD::from_c(f.bitdepth_max);

    let bitdepth_min_8 = match BD::BPC {
        BPC::BPC8 => 0,
        BPC::BPC16 => f.cur.p.bpc - 8,
    };
    let mut edges: CdefEdgeFlags = if by_start > 0 {
        CdefEdgeFlags::HAVE_BOTTOM | CdefEdgeFlags::HAVE_TOP
    } else {
        CdefEdgeFlags::HAVE_BOTTOM
    };
    let mut ptrs = p;
    let sbsz = 16;
    let sb64w = f.sb128w << 1;
    let frame_hdr = &***f.frame_hdr.as_ref().unwrap();
    let damping = frame_hdr.cdef.damping + bitdepth_min_8;
    let layout: Rav1dPixelLayout = f.cur.p.layout;
    let uv_idx = (Rav1dPixelLayout::I444 as c_uint).wrapping_sub(layout as c_uint) as c_int;
    let ss_ver = (layout == Rav1dPixelLayout::I420) as c_int;
    let ss_hor = (layout != Rav1dPixelLayout::I444) as c_int;

    static UV_DIRS: [[u8; 8]; 2] = [[0, 1, 2, 3, 4, 5, 6, 7], [7, 0, 2, 4, 5, 6, 6, 6]];
    let uv_dir: &[u8; 8] = &UV_DIRS[(layout == Rav1dPixelLayout::I422) as usize];

    let have_tt = c.tc.len() > 1;
    let sb128 = f.seq_hdr.as_ref().unwrap().sb128;
    let resize = frame_hdr.size.width[0] != frame_hdr.size.width[1];
    let y_stride: ptrdiff_t = BD::pxstride(f.cur.stride[0]);
    let uv_stride: ptrdiff_t = BD::pxstride(f.cur.stride[1]);

    let mut bit = false;
    for by in (by_start..by_end).step_by(2) {
        let tf = tc.top_pre_cdef_toggle != 0;
        let by_idx = (by & 30) >> 1;
        if by + 2 >= f.bh {
            edges.remove(CdefEdgeFlags::HAVE_BOTTOM);
        }

        if (!have_tt || sbrow_start || (by + 2) < by_end)
            && edges.contains(CdefEdgeFlags::HAVE_BOTTOM)
        {
            // backup pre-filter data for next iteration
            let cdef_top_bak = [
                f.lf.cdef_line[!tf as usize][0]
                    .wrapping_add_signed(have_tt as isize * sby as isize * 4 * y_stride),
                f.lf.cdef_line[!tf as usize][1]
                    .wrapping_add_signed(have_tt as isize * sby as isize * 8 * uv_stride),
                f.lf.cdef_line[!tf as usize][2]
                    .wrapping_add_signed(have_tt as isize * sby as isize * 8 * uv_stride),
            ];
            backup2lines::<BD>(&f.lf.cdef_line_buf, cdef_top_bak, ptrs, layout);
        }

        let mut lr_bak: Align16<_> =
            Aligned::new([[[[0.into(); 2 /* x */]; 8 /* y */]; 3 /* plane */ ]; 2 /* idx */]);
        let mut iptrs = ptrs;
        edges.remove(CdefEdgeFlags::HAVE_LEFT);
        edges.insert(CdefEdgeFlags::HAVE_RIGHT);
        let mut prev_flag = Backup2x8Flags::empty();
        let mut last_skip = true;
        for sbx in 0..sb64w {
            let sb128x = sbx >> 1;
            let sb64_idx = ((by & sbsz) >> 3) + (sbx & 1);
            let cdef_idx = f.lf.mask[(lflvl_offset + sb128x) as usize].cdef_idx[sb64_idx as usize]
                .get() as c_int;
            if cdef_idx == -1
                || frame_hdr.cdef.y_strength[cdef_idx as usize] == 0
                    && frame_hdr.cdef.uv_strength[cdef_idx as usize] == 0
            {
                last_skip = true;
            } else {
                // Create a complete 32-bit mask for the sb row ahead of time.
                let noskip_row =
                    &f.lf.mask[(lflvl_offset + sb128x) as usize].noskip_mask[by_idx as usize];
                let noskip_mask = (noskip_row[1].get() as u32) << 16 | noskip_row[0].get() as u32;

                let y_lvl = frame_hdr.cdef.y_strength[cdef_idx as usize];
                let uv_lvl = frame_hdr.cdef.uv_strength[cdef_idx as usize];
                let flag =
                    Backup2x8Flags::Y.select(y_lvl != 0) | Backup2x8Flags::UV.select(uv_lvl != 0);

                let y_pri_lvl = (y_lvl >> 2) << bitdepth_min_8;
                let mut y_sec_lvl = y_lvl & 3;
                y_sec_lvl += (y_sec_lvl == 3) as u8;
                y_sec_lvl <<= bitdepth_min_8;

                let uv_pri_lvl = (uv_lvl >> 2) << bitdepth_min_8;
                let mut uv_sec_lvl = uv_lvl & 3;
                uv_sec_lvl += (uv_sec_lvl == 3) as u8;
                uv_sec_lvl <<= bitdepth_min_8;

                let mut bptrs = iptrs;
                for bx in (sbx * sbsz..cmp::min((sbx + 1) * sbsz, f.bw)).step_by(2) {
                    if bx + 2 >= f.bw {
                        edges.remove(CdefEdgeFlags::HAVE_RIGHT);
                    }

                    // check if this 8x8 block had any coded coefficients; if not, go to the next block
                    let bx_mask: u32 = 3 << (bx & 30);
                    if noskip_mask & bx_mask == 0 {
                        last_skip = true;
                    } else {
                        let do_left = if last_skip {
                            flag
                        } else {
                            (prev_flag ^ flag) & flag
                        };
                        prev_flag = flag;
                        if !do_left.is_empty() && edges.contains(CdefEdgeFlags::HAVE_LEFT) {
                            // we didn't backup the prefilter data because it wasn't
                            // there, so do it here instead
                            backup2x8::<BD>(&mut lr_bak[bit as usize], &bptrs, 0, layout, do_left);
                        }
                        if edges.contains(CdefEdgeFlags::HAVE_RIGHT) {
                            // backup pre-filter data for next iteration
                            backup2x8::<BD>(&mut lr_bak[!bit as usize], &bptrs, 8, layout, flag);
                        }

                        let mut variance = 0;
                        let dir = if y_pri_lvl != 0 || uv_pri_lvl != 0 {
                            f.dsp.cdef.dir.call::<BD>(bptrs[0], &mut variance, bd)
                        } else {
                            0
                        };

                        let top_bot = if !have_tt {
                            None
                        } else if sbrow_start && by == by_start {
                            let top = if resize {
                                WithOffset {
                                    data: &f.lf.cdef_line_buf,
                                    offset: f.lf.cdef_lpf_line[0],
                                } + ((sby - 1) * 4) as isize * y_stride
                                    + (bx * 4) as isize
                            } else {
                                WithOffset {
                                    data: &f.lf.lr_line_buf,
                                    offset: f.lf.lr_lpf_line[0],
                                } + (sby * (4 << sb128) - 4) as isize * y_stride
                                    + (bx * 4) as isize
                            };
                            let bottom = bptrs[0] + (8 * y_stride);
                            Some((top, WithOffset::pic(bottom)))
                        } else if !sbrow_start && by + 2 >= by_end {
                            let top = WithOffset {
                                data: &f.lf.cdef_line_buf,
                                offset: f.lf.cdef_line[tf as usize][0],
                            } + (sby * 4) as isize * y_stride
                                + (bx * 4) as isize;
                            let buf = if resize {
                                WithOffset {
                                    data: &f.lf.cdef_line_buf,
                                    offset: f.lf.cdef_lpf_line[0],
                                } + (sby * 4 + 2) as isize * y_stride
                                    + (bx * 4) as isize
                            } else {
                                let line = sby * (4 << sb128) + 4 * sb128 as c_int + 2;
                                WithOffset {
                                    data: &f.lf.lr_line_buf,
                                    offset: f.lf.lr_lpf_line[0],
                                } + line as isize * y_stride
                                    + (bx * 4) as isize
                            };
                            Some((
                                top,
                                WithOffset {
                                    data: PicOrBuf::Buf(WithStride {
                                        buf: buf.data,
                                        stride: y_stride,
                                    }),
                                    offset: buf.offset,
                                },
                            ))
                        } else {
                            None
                        };

                        let (top, bot) = top_bot.unwrap_or_else(|| {
                            let top = WithOffset {
                                data: &f.lf.cdef_line_buf,
                                offset: f.lf.cdef_line[tf as usize][0],
                            } + have_tt as isize * (sby * 4) as isize * y_stride
                                + (bx * 4) as isize;
                            let bottom = bptrs[0] + (8 * y_stride);
                            (top, WithOffset::pic(bottom))
                        });

                        if y_pri_lvl != 0 {
                            let adj_y_pri_lvl = adjust_strength(y_pri_lvl, variance);
                            if adj_y_pri_lvl != 0 || y_sec_lvl != 0 {
                                f.dsp.cdef.fb[0].call::<BD>(
                                    0,
                                    bptrs[0],
                                    &lr_bak[bit as usize][0],
                                    top,
                                    bot,
                                    adj_y_pri_lvl,
                                    y_sec_lvl,
                                    dir,
                                    damping,
                                    edges,
                                    bd,
                                );
                            }
                        } else if y_sec_lvl != 0 {
                            f.dsp.cdef.fb[0].call::<BD>(
                                0,
                                bptrs[0],
                                &lr_bak[bit as usize][0],
                                top,
                                bot,
                                0,
                                y_sec_lvl,
                                0,
                                damping,
                                edges,
                                bd,
                            );
                        }
                        if uv_lvl != 0 {
                            if !(layout != Rav1dPixelLayout::I400) {
                                unreachable!();
                            }
                            let uvdir = if uv_pri_lvl != 0 {
                                uv_dir[dir as usize] as c_int
                            } else {
                                0
                            };
                            for pl in 1..=2 {
                                let top_bot = if !have_tt {
                                    None
                                } else if sbrow_start && by == by_start {
                                    let top = if resize {
                                        WithOffset {
                                            data: &f.lf.cdef_line_buf,
                                            offset: f.lf.cdef_lpf_line[pl],
                                        } + ((sby - 1) * 4) as isize * uv_stride
                                            + (bx * 4 >> ss_hor) as isize
                                    } else {
                                        let line = sby * (4 << sb128) - 4;
                                        WithOffset {
                                            data: &f.lf.lr_line_buf,
                                            offset: f.lf.lr_lpf_line[pl],
                                        } + line as isize * uv_stride
                                            + (bx * 4 >> ss_hor) as isize
                                    };
                                    let bottom = bptrs[pl] + ((8 >> ss_ver) * uv_stride);
                                    Some((top, WithOffset::pic(bottom)))
                                } else if !sbrow_start && by + 2 >= by_end {
                                    let top = WithOffset {
                                        data: &f.lf.cdef_line_buf,
                                        offset: f.lf.cdef_line[tf as usize][pl],
                                    } + (sby * 8) as isize * uv_stride
                                        + (bx * 4 >> ss_hor) as isize;
                                    let buf = if resize {
                                        WithOffset {
                                            data: &f.lf.cdef_line_buf,
                                            offset: f.lf.cdef_lpf_line[pl],
                                        } + (sby * 4 + 2) as isize * uv_stride
                                            + (bx * 4 >> ss_hor) as isize
                                    } else {
                                        let line = sby * (4 << sb128) + 4 * sb128 as c_int + 2;
                                        WithOffset {
                                            data: &f.lf.lr_line_buf,
                                            offset: f.lf.lr_lpf_line[pl],
                                        } + line as isize * uv_stride
                                            + (bx * 4 >> ss_hor) as isize
                                    };
                                    Some((
                                        top,
                                        WithOffset {
                                            data: PicOrBuf::Buf(WithStride {
                                                buf: buf.data,
                                                stride: uv_stride,
                                            }),
                                            offset: buf.offset,
                                        },
                                    ))
                                } else {
                                    None
                                };

                                let (top, bot) = top_bot.unwrap_or_else(|| {
                                    let top = WithOffset {
                                        data: &f.lf.cdef_line_buf,
                                        offset: f.lf.cdef_line[tf as usize][pl],
                                    } + have_tt as isize * (sby * 8) as isize * uv_stride
                                        + (bx * 4 >> ss_hor) as isize;
                                    let bottom = bptrs[pl] + ((8 >> ss_ver) * uv_stride);
                                    (top, WithOffset::pic(bottom))
                                });

                                f.dsp.cdef.fb[uv_idx as usize].call::<BD>(
                                    uv_idx as usize,
                                    bptrs[pl],
                                    &lr_bak[bit as usize][pl],
                                    top,
                                    bot,
                                    uv_pri_lvl.into(),
                                    uv_sec_lvl,
                                    uvdir,
                                    damping - 1,
                                    edges,
                                    bd,
                                );
                            }
                        }
                        bit = !bit;
                        last_skip = false;
                    }
                    bptrs[0] += 8usize;
                    bptrs[1] += 8usize >> ss_hor;
                    bptrs[2] += 8usize >> ss_hor;
                    edges.insert(CdefEdgeFlags::HAVE_LEFT);
                }
            }
            iptrs[0] += sbsz as usize * 4;
            iptrs[1] += sbsz as usize * 4 >> ss_hor;
            iptrs[2] += sbsz as usize * 4 >> ss_hor;
            edges.insert(CdefEdgeFlags::HAVE_LEFT);
        }
        ptrs[0] += 8 * ptrs[0].pixel_stride::<BD>();
        ptrs[1] += 8 * (ptrs[1].pixel_stride::<BD>() >> ss_ver);
        ptrs[2] += 8 * (ptrs[2].pixel_stride::<BD>() >> ss_ver);
        tc.top_pre_cdef_toggle ^= 1 as c_int;
        edges.insert(CdefEdgeFlags::HAVE_TOP);
    }
}
