#![forbid(unsafe_code)]

use crate::include::common::bitdepth::BPC;
use crate::include::common::bitdepth::BitDepth;
use crate::include::dav1d::headers::Rav1dMatrixCoefficients;
use crate::include::dav1d::headers::Rav1dPixelLayout;
use crate::include::dav1d::picture::AlignedPixelChunk;
use crate::include::dav1d::picture::PicOffset;
use crate::include::dav1d::picture::Rav1dPicture;
use crate::include::dav1d::picture::Rav1dPictureDataComponent;
use crate::src::align::ArrayDefault;
use crate::src::error::Rav1dError::ENOMEM;
use crate::src::error::Rav1dResult;
use crate::src::filmgrain::FG_BLOCK_SIZE;
use crate::src::filmgrain::Rav1dFilmGrainDSPContext;
use crate::src::internal::GrainBD;
use crate::src::strided::Strided as _;
#[cfg(use_c_ffi)]
use bytemuck::{Zeroable, cast_slice_mut};
use std::cmp;
use std::mem;

fn generate_scaling<BD: BitDepth>(bd: BD, points: &[[u8; 2]]) -> BD::Scaling {
    let mut scaling_array = ArrayDefault::default();

    if points.is_empty() {
        return scaling_array;
    }

    let shift_x = bd.bitdepth() - 8;
    let scaling_size = 1 << bd.bitdepth();
    let scaling = scaling_array.as_mut();

    // Fill up the preceding entries with the initial value
    scaling[..(points[0][0] as usize) << shift_x].fill(points[0][1]);

    // Linearly interpolate the values in the middle
    for ps in points.windows(2) {
        // TODO(kkysen) use array_windows when stabilized
        let [p0, p1] = ps.try_into().unwrap();
        let bx = p0[0] as usize;
        let by = p0[1] as isize;
        let ex = p1[0] as usize;
        let ey = p1[1] as isize;
        let dx = ex - bx;
        let dy = ey - by;
        assert!(dx > 0);
        let delta = dy * ((0x10000 + (dx >> 1)) / dx) as isize;
        let mut d = 0x8000;
        for x in 0..dx {
            scaling[bx + x << shift_x] = (by + (d >> 16)) as u8;
            d += delta;
        }
    }

    // Fill up the remaining entries with the final value
    let n = (points[points.len() - 1][0] as usize) << shift_x;
    scaling[n..][..scaling_size - n].fill(points[points.len() - 1][1]);

    if BD::BPC != BPC::BPC8 {
        let pad = 1 << shift_x;
        let rnd = pad >> 1;
        for ps in points.windows(2) {
            // TODO(kkysen) use array_windows when stabilized
            let [p0, p1] = ps.try_into().unwrap();
            let bx = (p0[0] as usize) << shift_x;
            let ex = (p1[0] as usize) << shift_x;
            let dx = ex - bx;
            for x in (0..dx).step_by(pad) {
                let range = scaling[bx + x + pad] as isize - scaling[(bx + x) as usize] as isize;
                let mut r = rnd as isize;
                for n in 1..pad {
                    r += range;
                    scaling[bx + x + n] = (scaling[bx + x] as isize + (r >> shift_x)) as u8;
                }
            }
        }
    }

    scaling_array
}

pub(crate) fn rav1d_prep_grain<BD: BitDepth>(
    dsp: &Rav1dFilmGrainDSPContext,
    out: &mut Rav1dPicture,
    r#in: &Rav1dPicture,
    grain: &mut GrainBD<BD>,
) {
    let GrainBD { grain_lut, scaling } = grain;
    let frame_hdr = &***out.frame_hdr.as_ref().unwrap();
    let data = &frame_hdr.film_grain.data;
    let bitdepth_max = (1 << out.p.bpc) - 1;
    let bd = BD::from_c(bitdepth_max);
    let layout = || r#in.p.layout.try_into().unwrap();

    // Generate grain LUTs as needed
    let [grain_lut_0, grain_lut_1, grain_lut_2] = &mut **grain_lut;
    dsp.generate_grain_y.call(grain_lut_0, data, bd);
    if data.num_uv_points[0] != 0 || data.chroma_scaling_from_luma {
        dsp.generate_grain_uv[layout()].call(layout(), grain_lut_1, grain_lut_0, data, false, bd);
    }
    if data.num_uv_points[1] != 0 || data.chroma_scaling_from_luma {
        dsp.generate_grain_uv[layout()].call(layout(), grain_lut_2, grain_lut_0, data, true, bd);
    }

    // Generate scaling LUTs as needed
    let bd = BD::from_c((1 << r#in.p.bpc) - 1);
    scaling[0] = generate_scaling::<BD>(bd, &data.y_points[..data.num_y_points as usize]);
    scaling[1] = generate_scaling::<BD>(bd, &data.uv_points[0][..data.num_uv_points[0] as usize]);
    scaling[2] = generate_scaling::<BD>(bd, &data.uv_points[1][..data.num_uv_points[1] as usize]);

    // Copy over the non-modified planes
    // TODO: eliminate in favor of per-plane refs
    assert!(out.stride[0] == r#in.stride[0]);
    let has_chroma = r#in.p.layout != Rav1dPixelLayout::I400 && !data.chroma_scaling_from_luma;
    if has_chroma {
        assert!(out.stride[1] == r#in.stride[1]);
    }
    let num_points = [
        data.num_y_points,
        data.num_uv_points[0],
        data.num_uv_points[1],
    ];
    let [in_data, out_data] = [r#in, out].map(|p| &p.data.as_ref().unwrap().data);
    for i in 0..3 {
        if (i == 0 || has_chroma) && num_points[i] == 0 {
            out_data[i].copy_from(&in_data[i]);
        }
    }
}

fn fill_odd_width_luma_band<BD: BitDepth>(
    padded_px: &mut [BD::Pixel],
    luma_base_row: PicOffset,
    w: usize,
    bh: usize,
    ss_y: usize,
    stride_px: usize,
) {
    for y in 0..bh {
        let src_row = (luma_base_row + (y as isize * (luma_base_row.pixel_stride::<BD>() << ss_y)))
            .slice::<BD>(w);
        let dst_off = (y << ss_y) * stride_px;
        let dst_row = &mut padded_px[dst_off..dst_off + w + 1];
        dst_row[..w].copy_from_slice(&src_row[..w]);
        dst_row[w] = dst_row[w - 1];
    }
}

#[cfg(not(use_c_ffi))]
fn alloc_odd_width_luma_band<BD: BitDepth>(
    w: usize,
) -> Rav1dResult<(Rav1dPictureDataComponent, usize)> {
    let px_size = mem::size_of::<BD::Pixel>();
    let stride_px = w
        .checked_add(1)
        .and_then(|n| n.checked_next_multiple_of(64))
        .ok_or(ENOMEM)?;
    // Always allocate a full FG_BLOCK_SIZE (32) physical luma rows: x86
    // AVX2/AVX-512 and ARM64 NEON assembly kernels read 2..=4 chroma rows per
    // loop iteration, relying on dav1d's 32-row grain block padding.
    let n_rows = FG_BLOCK_SIZE;
    let usable_px = n_rows.checked_mul(stride_px).ok_or(ENOMEM)?;
    let align = mem::size_of::<AlignedPixelChunk>();
    let need = usable_px
        .checked_mul(px_size)
        .and_then(|bytes| bytes.checked_add(align - 1))
        .ok_or(ENOMEM)?;
    let mut vec = Vec::new();
    vec.try_reserve_exact(need).map_err(|_| ENOMEM)?;
    vec.resize(need, 0u8);
    let comp = Rav1dPictureDataComponent::wrap_owned_scratch::<BD>(vec, usable_px, stride_px);
    Ok((comp, stride_px))
}

#[cfg(use_c_ffi)]
fn alloc_odd_width_luma_band_storage<BD: BitDepth>(
    storage: &mut Vec<AlignedPixelChunk>,
    w: usize,
) -> Rav1dResult<usize> {
    let px_size = mem::size_of::<BD::Pixel>();
    let stride_px = w
        .checked_add(1)
        .and_then(|n| n.checked_next_multiple_of(64))
        .ok_or(ENOMEM)?;
    // Always allocate a full FG_BLOCK_SIZE (32) physical luma rows: x86
    // AVX2/AVX-512 and ARM64 NEON assembly kernels read 2..=4 chroma rows per
    // loop iteration, relying on dav1d's 32-row grain block padding.
    let n_rows = FG_BLOCK_SIZE;
    let stride_bytes = stride_px.checked_mul(px_size).ok_or(ENOMEM)?;
    let n_chunks = n_rows
        .checked_mul(stride_bytes / mem::size_of::<AlignedPixelChunk>())
        .ok_or(ENOMEM)?;
    storage.try_reserve_exact(n_chunks).map_err(|_| ENOMEM)?;
    storage.resize(n_chunks, AlignedPixelChunk::zeroed());
    Ok(stride_px)
}

pub(crate) fn rav1d_apply_grain_row<BD: BitDepth>(
    dsp: &Rav1dFilmGrainDSPContext,
    out: &Rav1dPicture,
    r#in: &Rav1dPicture,
    grain: &GrainBD<BD>,
    row: usize,
) -> Rav1dResult {
    // Synthesize grain for the affected planes
    let GrainBD { grain_lut, scaling } = grain;
    let seq_hdr = &***out.seq_hdr.as_ref().unwrap();
    let frame_hdr = &***out.frame_hdr.as_ref().unwrap();
    let data = &frame_hdr.film_grain.data;
    let data_c = &data.clone();
    let in_data = &r#in.data.as_ref().unwrap().data;
    let out_data = &out.data.as_ref().unwrap().data;
    let w = out.p.w as usize;
    let h = out.p.h as usize;

    let ss_y = (r#in.p.layout == Rav1dPixelLayout::I420) as usize;
    let ss_x = (r#in.p.layout != Rav1dPixelLayout::I444) as usize;
    let cpw = w + ss_x >> ss_x;
    let is_id = seq_hdr.mtrx == Rav1dMatrixCoefficients::IDENTITY;
    let bitdepth_max = (1 << out.p.bpc) - 1;
    let bd = BD::from_c(bitdepth_max);

    if data.num_y_points != 0 {
        let bh = cmp::min(h - row * FG_BLOCK_SIZE, FG_BLOCK_SIZE);
        dsp.fgy_32x32xn.call(
            &out_data[0],
            &in_data[0],
            data,
            w,
            &scaling[0],
            &*grain_lut[0],
            bh,
            row,
            bd,
        );
    }

    if data.num_uv_points[0] == 0 && data.num_uv_points[1] == 0 && !data.chroma_scaling_from_luma {
        return Ok(());
    }

    let bh = cmp::min(h - row * FG_BLOCK_SIZE, FG_BLOCK_SIZE) + ss_y >> ss_y;
    if bh == 0 {
        return Ok(());
    }

    let luma_base_row = in_data[0].with_offset::<BD>()
        + (row * FG_BLOCK_SIZE) as isize * in_data[0].pixel_stride::<BD>();

    // For odd-width horizontally subsampled formats (I420/I422), chroma grain
    // averages luma[w - 1] with luma[w] on the rightmost chroma column. Never
    // mutate `in_data[0]` (which is frozen / shared across frame threads); stage
    // a single-allocation 64B-aligned 32-row padded luma band with column
    // `w - 1` duplicated into `w`. Only the `bh` rows at `y << ss_y` need
    // copying (`fguv_32x32xn` advances luma by `luma_stride << ss_y` per chroma
    // row and never reads odd luma rows in I420), while the remaining physical
    // rows up to `FG_BLOCK_SIZE` stay zero-initialized so 2-row/4-row-unrolled
    // assembly kernels never read past the allocation on partial bottom bands.
    // Keep `_padded_storage` declared before `padded_luma` so under `use_c_ffi`
    // the zero-copy borrowed buffer outlives `padded_luma`.
    #[cfg(use_c_ffi)]
    let mut _padded_storage: Vec<AlignedPixelChunk> = Vec::new();
    let padded_luma: Option<Rav1dPictureDataComponent> = if w & ss_x != 0 {
        #[cfg(not(use_c_ffi))]
        {
            let (mut comp, stride_px) = alloc_odd_width_luma_band::<BD>(w)?;
            fill_odd_width_luma_band::<BD>(
                comp.usable_pixels_mut::<BD>(),
                luma_base_row,
                w,
                bh,
                ss_y,
                stride_px,
            );
            Some(comp)
        }
        #[cfg(use_c_ffi)]
        {
            let stride_px = alloc_odd_width_luma_band_storage::<BD>(&mut _padded_storage, w)?;
            let padded_px: &mut [BD::Pixel] = cast_slice_mut(&mut _padded_storage);
            fill_odd_width_luma_band::<BD>(padded_px, luma_base_row, w, bh, ss_y, stride_px);
            Some(Rav1dPictureDataComponent::wrap_buf::<BD>(
                padded_px, stride_px,
            ))
        }
    } else {
        None
    };

    let luma_row = match &padded_luma {
        Some(padded) => padded.with_offset::<BD>(),
        None => luma_base_row,
    };

    let layout = r#in.p.layout.try_into().unwrap();
    if data.chroma_scaling_from_luma {
        for pl in 0..2 {
            dsp.fguv_32x32xn[layout].call(
                layout,
                &out_data[1 + pl],
                &in_data[1 + pl],
                data,
                cpw,
                &scaling[0],
                &*grain_lut[1 + pl],
                bh,
                row,
                luma_row,
                pl != 0,
                is_id,
                bd,
            );
        }
    } else {
        for pl in 0..2 {
            if data.num_uv_points[pl] != 0 {
                dsp.fguv_32x32xn[layout].call(
                    layout,
                    &out_data[1 + pl],
                    &in_data[1 + pl],
                    data_c,
                    cpw,
                    &scaling[1 + pl],
                    &*grain_lut[1 + pl],
                    bh,
                    row,
                    luma_row,
                    pl != 0,
                    is_id,
                    bd,
                );
            }
        }
    }
    Ok(())
}

pub(crate) fn rav1d_apply_grain<BD: BitDepth>(
    dsp: &Rav1dFilmGrainDSPContext,
    out: &mut Rav1dPicture,
    r#in: &Rav1dPicture,
) -> Rav1dResult {
    let mut grain = Default::default();
    let rows = (out.p.h as usize).div_ceil(FG_BLOCK_SIZE);

    rav1d_prep_grain::<BD>(dsp, out, r#in, &mut grain);
    for row in 0..rows {
        rav1d_apply_grain_row::<BD>(dsp, out, r#in, &grain, row)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "bitdepth_8")]
    use crate::include::common::bitdepth::AsPrimitive;
    use crate::include::common::bitdepth::{BitDepth8, BitDepth16};
    #[cfg(feature = "bitdepth_8")]
    use crate::include::dav1d::headers::{
        DRav1d, Rav1dFilmGrainData, Rav1dFrameHeader, Rav1dPixelLayout, Rav1dSequenceHeader,
    };
    #[cfg(feature = "bitdepth_8")]
    use crate::include::dav1d::picture::Rav1dPicAllocator;
    #[cfg(feature = "bitdepth_8")]
    use crate::src::cpu::rav1d_get_cpu_flags;
    #[cfg(feature = "bitdepth_8")]
    use crate::src::picture::rav1d_picture_alloc_copy;
    #[cfg(feature = "bitdepth_8")]
    use std::sync::Arc;

    #[test]
    fn odd_width_band_allocation_returns_enomem_instead_of_panicking() {
        #[cfg(not(use_c_ffi))]
        {
            assert_eq!(
                alloc_odd_width_luma_band::<BitDepth8>(usize::MAX).err(),
                Some(ENOMEM)
            );
            assert_eq!(
                alloc_odd_width_luma_band::<BitDepth8>(usize::MAX / 64).err(),
                Some(ENOMEM)
            );
            assert_eq!(
                alloc_odd_width_luma_band::<BitDepth16>(usize::MAX / 128).err(),
                Some(ENOMEM)
            );
        }
        #[cfg(use_c_ffi)]
        {
            let mut storage = Vec::new();
            assert_eq!(
                alloc_odd_width_luma_band_storage::<BitDepth8>(&mut storage, usize::MAX).err(),
                Some(ENOMEM)
            );
            assert_eq!(
                alloc_odd_width_luma_band_storage::<BitDepth8>(&mut storage, usize::MAX / 64).err(),
                Some(ENOMEM)
            );
            assert_eq!(
                alloc_odd_width_luma_band_storage::<BitDepth16>(&mut storage, usize::MAX / 128)
                    .err(),
                Some(ENOMEM)
            );
        }
    }

    #[cfg(feature = "bitdepth_8")]
    fn make_grain_data(overlap: bool, csfl: bool) -> Rav1dFilmGrainData {
        let mut data = Rav1dFilmGrainData {
            seed: 0x1234,
            num_y_points: 2,
            num_uv_points: [2, 2],
            scaling_shift: 8,
            ar_coeff_lag: 0,
            ar_coeff_shift: 6,
            grain_scale_shift: 0,
            uv_mult: [64, 48],
            uv_luma_mult: [96, 80],
            uv_offset: [-12, 18],
            overlap_flag: overlap,
            clip_to_restricted_range: false,
            chroma_scaling_from_luma: csfl,
            ..Default::default()
        };
        data.y_points[0] = [0, 32];
        data.y_points[1] = [255, 64];
        data.uv_points[0][0] = [0, 28];
        data.uv_points[0][1] = [255, 56];
        data.uv_points[1][0] = [0, 24];
        data.uv_points[1][1] = [255, 48];
        data
    }

    #[cfg(feature = "bitdepth_8")]
    fn base_headers() -> (Rav1dSequenceHeader, Rav1dFrameHeader) {
        use crate::include::dav1d::data::Rav1dData;
        use crate::include::dav1d::dav1d::Rav1dSettings;
        use crate::src::c_arc::CArc;
        use crate::src::c_box::CBox;
        use crate::src::lib::{rav1d_close, rav1d_get_picture, rav1d_open, rav1d_send_data};

        let settings = Rav1dSettings {
            n_threads: 1,
            max_frame_delay: 1,
            ..Default::default()
        };
        let (ctx, _handles) = rav1d_open(&settings).expect("open decoder");
        let bytes: Box<[u8]> =
            include_bytes!("../tests/crash_vectors/tile_threading_cdef_lpf_race.obu")
                .to_vec()
                .into_boxed_slice();
        let mut data = Rav1dData::from(CArc::wrap(CBox::from_box(bytes)).expect("wrap"));
        rav1d_send_data(&ctx, &mut data).expect("send");
        let mut pic = Rav1dPicture::default();
        rav1d_get_picture(&ctx, &mut pic).expect("get_picture");
        let res = (
            pic.seq_hdr.as_ref().unwrap().rav1d.clone(),
            pic.frame_hdr.as_ref().unwrap().rav1d.clone(),
        );
        rav1d_close(ctx);
        res
    }

    #[cfg(feature = "bitdepth_8")]
    fn check_odd_width_case<BD: BitDepth>(
        base_seq: &Rav1dSequenceHeader,
        base_frame: &Rav1dFrameHeader,
        bpc: u8,
        layout: Rav1dPixelLayout,
        w: i32,
        h: i32,
        overlap: bool,
        csfl: bool,
    ) {
        let max_val = (1usize << bpc) - 1;
        let mut seq_hdr = base_seq.clone();
        seq_hdr.layout = layout;
        seq_hdr.hbd = match bpc {
            8 => 0,
            10 => 1,
            12 => 2,
            _ => unreachable!(),
        };
        let mut frame_hdr = base_frame.clone();
        frame_hdr.film_grain.present = 1;
        frame_hdr.film_grain.data = make_grain_data(overlap, csfl);
        let seq_hdr = Arc::new(DRav1d::from_rav1d(seq_hdr));
        let frame_hdr = Arc::new(DRav1d::from_rav1d(frame_hdr));

        let alloc = Rav1dPicAllocator::default();
        let in_pic = alloc
            .alloc_picture_data(w, h, seq_hdr, Some(frame_hdr))
            .expect("alloc input picture");

        let ss_x = (layout != Rav1dPixelLayout::I444) as usize;
        let ss_y = (layout == Rav1dPixelLayout::I420) as usize;
        let wu = w as usize;
        let hu = h as usize;
        let cw = (wu + ss_x) >> ss_x;
        let ch = (hu + ss_y) >> ss_y;

        // Populate deterministic non-trivial pixel values across all three planes.
        {
            let planes = &in_pic.data.as_ref().unwrap().data;
            for (pl, (pw, ph)) in [(wu, hu), (cw, ch), (cw, ch)].into_iter().enumerate() {
                let stride = planes[pl].pixel_stride::<BD>();
                for y in 0..ph {
                    let row =
                        (planes[pl].with_offset::<BD>() + y as isize * stride).slice_mut::<BD>(pw);
                    let mut row = row;
                    for x in 0..pw {
                        row[x] = (((x * 13 + y * 29 + pl * 7 + 5) % (max_val + 1)) as i32).as_();
                    }
                }
            }
        }

        // Snapshot input luma bytes and freeze input planes (mirrors completed refp).
        let mut in_luma_before = Vec::with_capacity(wu * hu);
        {
            let y_plane = &in_pic.data.as_ref().unwrap().data[0];
            let stride = y_plane.pixel_stride::<BD>();
            for y in 0..hu {
                let row = (y_plane.with_offset::<BD>() + y as isize * stride).slice::<BD>(wu);
                in_luma_before.extend_from_slice(&row[..wu]);
            }
            for pl in 0..3 {
                in_pic.data.as_ref().unwrap().data[pl].dm().freeze();
            }
        }

        let mut out_active = Rav1dPicture::default();
        rav1d_picture_alloc_copy(&None, &mut out_active, w, &in_pic).expect("alloc out_active");
        let dsp_active = Rav1dFilmGrainDSPContext::new::<BD>(rav1d_get_cpu_flags());
        rav1d_apply_grain::<BD>(&dsp_active, &mut out_active, &in_pic).expect("apply active");

        // Compare against default DSP (scalar under `use_asm`).
        let mut out_ref = Rav1dPicture::default();
        rav1d_picture_alloc_copy(&None, &mut out_ref, w, &in_pic).expect("alloc out_ref");
        let dsp_ref = Rav1dFilmGrainDSPContext::default::<BD>();
        rav1d_apply_grain::<BD>(&dsp_ref, &mut out_ref, &in_pic).expect("apply ref");

        // Verify visible pixels match bit-for-bit across Y, U, V.
        let active_planes = &out_active.data.as_ref().unwrap().data;
        let ref_planes = &out_ref.data.as_ref().unwrap().data;
        for (pl, (pw, ph)) in [(wu, hu), (cw, ch), (cw, ch)].into_iter().enumerate() {
            let s_act = active_planes[pl].pixel_stride::<BD>();
            let s_ref = ref_planes[pl].pixel_stride::<BD>();
            for y in 0..ph {
                let r_act =
                    (active_planes[pl].with_offset::<BD>() + y as isize * s_act).slice::<BD>(pw);
                let r_ref =
                    (ref_planes[pl].with_offset::<BD>() + y as isize * s_ref).slice::<BD>(pw);
                assert_eq!(
                    bytemuck::cast_slice::<_, u8>(&r_act[..pw]),
                    bytemuck::cast_slice::<_, u8>(&r_ref[..pw]),
                    "mismatch bpc={bpc} layout={} {w}x{h} overlap={overlap} csfl={csfl} pl={pl} y={y}",
                    layout as u8,
                );
            }
        }

        // Verify frozen input luma plane is completely unmodified.
        let y_plane = &in_pic.data.as_ref().unwrap().data[0];
        let stride = y_plane.pixel_stride::<BD>();
        for y in 0..hu {
            let row = (y_plane.with_offset::<BD>() + y as isize * stride).slice::<BD>(wu);
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(&row[..wu]),
                bytemuck::cast_slice::<_, u8>(&in_luma_before[y * wu..(y + 1) * wu]),
                "input luma modified at y={y}"
            );
        }
    }

    #[cfg(feature = "bitdepth_8")]
    #[test]
    fn odd_width_partial_height_chroma_grain_all_tails() {
        let (base_seq, base_frame) = base_headers();
        // Cover every remaining band height 1..=32 on row 1 (h = 33..=64) at
        // odd width 63, plus boundary widths 1, 31, 33, 65, 127 on short and
        // multi-band heights, across I420/I422, 8/10/12-bit, overlap on/off.
        for layout in [Rav1dPixelLayout::I420, Rav1dPixelLayout::I422] {
            for h in 33..=64 {
                for overlap in [false, true] {
                    #[cfg(feature = "bitdepth_8")]
                    check_odd_width_case::<BitDepth8>(
                        &base_seq,
                        &base_frame,
                        8,
                        layout,
                        63,
                        h,
                        overlap,
                        h & 1 != 0,
                    );
                    #[cfg(feature = "bitdepth_16")]
                    if h <= 40 || h >= 61 {
                        check_odd_width_case::<BitDepth16>(
                            &base_seq,
                            &base_frame,
                            10,
                            layout,
                            63,
                            h,
                            overlap,
                            false,
                        );
                        check_odd_width_case::<BitDepth16>(
                            &base_seq,
                            &base_frame,
                            12,
                            layout,
                            63,
                            h,
                            overlap,
                            true,
                        );
                    }
                }
            }
            for w in [1, 31, 33, 65, 127] {
                for h in [1, 2, 3, 5, 31, 33, 35] {
                    #[cfg(feature = "bitdepth_8")]
                    check_odd_width_case::<BitDepth8>(
                        &base_seq,
                        &base_frame,
                        8,
                        layout,
                        w,
                        h,
                        true,
                        false,
                    );
                    #[cfg(feature = "bitdepth_16")]
                    check_odd_width_case::<BitDepth16>(
                        &base_seq,
                        &base_frame,
                        10,
                        layout,
                        w,
                        h,
                        true,
                        true,
                    );
                }
            }
        }
    }
}
