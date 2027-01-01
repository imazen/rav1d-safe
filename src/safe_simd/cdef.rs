//! Safe SIMD implementations for CDEF (Constrained Directional Enhancement Filter)
//!
//! CDEF applies direction-dependent filtering to remove coding artifacts
//! while preserving edges.

#![deny(unsafe_code)]
#![allow(unused_imports)]
#![allow(dead_code)]

#[cfg(target_arch = "x86_64")]
use archmage::{Desktop64, Server64, SimdToken, arcane, rite};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use std::ffi::c_int;
use std::ffi::c_uint;

use crate::include::common::bitdepth::AsPrimitive;
use crate::include::common::bitdepth::BitDepth;
use crate::include::common::bitdepth::DynPixel;
use crate::include::common::bitdepth::LeftPixelRow2px;
use crate::include::common::intops::apply_sign;
use crate::include::dav1d::picture::PicOffset;
use crate::src::align::AlignedVec64;
use crate::src::cdef::CdefBottom;
use crate::src::cdef::CdefEdgeFlags;
use crate::src::cdef::CdefTop;
use crate::src::disjoint_mut::DisjointMut;
use crate::src::ffi_safe::FFISafe;
use crate::src::pic_or_buf::PicOrBuf;
use crate::src::safe_simd::pixel_access::Flex;
use crate::src::strided::Strided as _;
use crate::src::tables::dav1d_cdef_directions;
use crate::src::with_offset::WithOffset;
#[allow(non_camel_case_types)]
type ptrdiff_t = isize;
use std::cmp;

// ============================================================================
// CONSTRAIN FUNCTION (SIMD)
// ============================================================================

/// SIMD version of constrain for AVX2
/// Processes 16 i16 values at once
/// Formula: sign(diff) * min(|diff|, max(0, threshold - (|diff| >> shift)))
#[cfg(target_arch = "x86_64")]
#[rite]
fn constrain_avx2(_t: Desktop64, diff: __m256i, threshold: __m256i, shift: __m128i) -> __m256i {
    let zero = _mm256_setzero_si256();

    // Compute absolute value
    let adiff = _mm256_abs_epi16(diff);

    // Compute threshold - (adiff >> shift)
    let shifted = _mm256_sra_epi16(adiff, shift);
    let term = _mm256_sub_epi16(threshold, shifted);

    // max(0, term)
    let max_term = _mm256_max_epi16(term, zero);

    // min(adiff, max_term)
    let result_abs = _mm256_min_epi16(adiff, max_term);

    // Apply sign of original diff
    // If diff >= 0: result = result_abs
    // If diff < 0: result = -result_abs
    let sign_mask = _mm256_cmpgt_epi16(zero, diff);
    let neg_result = _mm256_sub_epi16(zero, result_abs);
    _mm256_blendv_epi8(result_abs, neg_result, sign_mask)
}

/// 128-bit constrain — processes 8 i16 values at once (one row of 8 pixels).
#[cfg(target_arch = "x86_64")]
#[rite]
fn constrain_128(_t: Desktop64, diff: __m128i, threshold: __m128i, shift: __m128i) -> __m128i {
    let zero = _mm_setzero_si128();
    let adiff = _mm_abs_epi16(diff);
    let shifted = _mm_sra_epi16(adiff, shift);
    let term = _mm_sub_epi16(threshold, shifted);
    let max_term = _mm_max_epi16(term, zero);
    let result_abs = _mm_min_epi16(adiff, max_term);
    let sign_mask = _mm_cmpgt_epi16(zero, diff);
    let neg_result = _mm_sub_epi16(zero, result_abs);
    _mm_blendv_epi8(result_abs, neg_result, sign_mask)
}

/// 512-bit constrain — processes 32 i16 values at once (four rows of 8 pixels,
/// one row per 128-bit lane). Bit-identical to `constrain_128` per lane:
/// `sign(diff) * min(|diff|, max(0, threshold - (|diff| >> shift)))`.
///
/// AVX-512 has no `blendv`; the sign select uses a mask register
/// (`_mm512_cmpgt_epi16_mask` + `_mm512_mask_blend_epi16`), which is exactly
/// equivalent to the `_mm_blendv_epi8(result_abs, neg_result, sign_mask)` in
/// `constrain_128` because the mask is per-16-bit-lane (`zero > diff`).
#[cfg(target_arch = "x86_64")]
#[rite]
fn constrain_avx512(_t: Server64, diff: __m512i, threshold: __m512i, shift: __m128i) -> __m512i {
    let zero = _mm512_setzero_si512();
    let adiff = _mm512_abs_epi16(diff);
    let shifted = _mm512_sra_epi16(adiff, shift);
    let term = _mm512_sub_epi16(threshold, shifted);
    let max_term = _mm512_max_epi16(term, zero);
    let result_abs = _mm512_min_epi16(adiff, max_term);
    let neg_result = _mm512_sub_epi16(zero, result_abs);
    // sign_mask = (0 > diff) per i16 lane → negate where diff < 0
    let sign: __mmask32 = _mm512_cmpgt_epi16_mask(zero, diff);
    _mm512_mask_blend_epi16(sign, result_abs, neg_result)
}

/// Assemble a `__m512i` of 4 rows × 8 u16 from the tmp buffer, one row per
/// 128-bit lane. `lane[j]` holds `tmp[idx_base + (y0 + j) * TMP_STRIDE + disp .. +8]`.
/// `disp` is the (signed) directional-tap displacement, constant across rows.
#[cfg(target_arch = "x86_64")]
#[rite]
fn load4rows_8bpc(_t: Server64, tmp: &[u16], idx_base: isize, disp: isize, rows: usize) -> __m512i {
    use super::pixel_access::loadu_128;
    // Always load `rows` lanes; remaining lanes are zero (unused for w/h tail).
    let load_lane = |j: usize| -> __m128i {
        let i = (idx_base + (j as isize) * (TMP_STRIDE as isize) + disp) as usize;
        loadu_128!(&tmp[i..i + 8], [u16; 8])
    };
    let l0 = load_lane(0);
    let l1 = if rows > 1 {
        load_lane(1)
    } else {
        _mm_setzero_si128()
    };
    let l2 = if rows > 2 {
        load_lane(2)
    } else {
        _mm_setzero_si128()
    };
    let l3 = if rows > 3 {
        load_lane(3)
    } else {
        _mm_setzero_si128()
    };
    let v = _mm512_castsi128_si512(l0);
    let v = _mm512_inserti32x4::<1>(v, l1);
    let v = _mm512_inserti32x4::<2>(v, l2);
    _mm512_inserti32x4::<3>(v, l3)
}

/// AVX-512 CDEF filter for 8bpc — processes 4 rows of 8 pixels per iteration
/// (32 i16 in one `__m512i`, one row per 128-bit lane). Bit-identical to the
/// per-row 128-bit `cdef_filter_block_simd_8bpc` because every lane runs the
/// same arithmetic on the same data the SSE path would touch for that row.
///
/// Block coverage: 8x8 → two 4-row groups; 4x8 → two 4-row groups (only the
/// low 4 columns of each row are stored); 4x4 → one 4-row group.
#[cfg(target_arch = "x86_64")]
#[arcane]
fn cdef_filter_block_simd_8bpc_avx512(
    t: Server64,
    tmp: &[u16],
    tmp_offset: usize,
    dst: PicOffset,
    _stride: isize,
    w: usize,
    h: usize,
    dir: usize,
    pri_strength: c_int,
    sec_strength: c_int,
    damping: c_int,
) {
    use super::pixel_access::storei32;
    use crate::include::common::bitdepth::BitDepth8;

    let zero = _mm512_setzero_si512();

    crate::include::dav1d::picture::with_cdef_guard_mut::<BitDepth8, _>(
        &dst,
        w,
        h,
        |bytes, offset, stride| {
            let pri_tap0 = 4 - (pri_strength & 1);
            let pri_shift = if pri_strength != 0 {
                cmp::max(0, damping - pri_strength.ilog2() as c_int)
            } else {
                0
            };
            let pri_thresh = _mm512_set1_epi16(pri_strength as i16);
            let pri_shift_v = _mm_cvtsi32_si128(pri_shift);

            let have_sec = sec_strength != 0;
            let sec_shift = if have_sec {
                damping - sec_strength.ilog2() as c_int
            } else {
                0
            };
            let sec_thresh = _mm512_set1_epi16(sec_strength as i16);
            let sec_shift_v = _mm_cvtsi32_si128(sec_shift);
            // Both primary and secondary present → min/max clamping is applied.
            let do_clamp = pri_strength != 0 && have_sec;

            // Process the block in groups of up to 4 rows.
            let mut y0 = 0usize;
            while y0 < h {
                let rows = cmp::min(4, h - y0);
                let base = (tmp_offset + y0 * TMP_STRIDE) as isize;

                let px = load4rows_8bpc(t, tmp, base, 0, rows);
                let mut sum = zero;
                let mut min_v = px;
                let mut max_v = px;

                if pri_strength != 0 {
                    let mut pri_tap_k = pri_tap0;
                    for k in 0..2 {
                        let off = dav1d_cdef_directions[dir + 2][k] as isize;
                        let p0 = load4rows_8bpc(t, tmp, base, off, rows);
                        let p1 = load4rows_8bpc(t, tmp, base, -off, rows);

                        let c0 =
                            constrain_avx512(t, _mm512_sub_epi16(p0, px), pri_thresh, pri_shift_v);
                        let c1 =
                            constrain_avx512(t, _mm512_sub_epi16(p1, px), pri_thresh, pri_shift_v);

                        let tap_v = _mm512_set1_epi16(pri_tap_k as i16);
                        sum = _mm512_add_epi16(
                            sum,
                            _mm512_mullo_epi16(tap_v, _mm512_add_epi16(c0, c1)),
                        );
                        pri_tap_k = pri_tap_k & 3 | 2;

                        if do_clamp {
                            min_v = _mm512_min_epu16(min_v, _mm512_min_epu16(p0, p1));
                            max_v = _mm512_max_epi16(max_v, _mm512_max_epi16(p0, p1));
                        }
                    }
                }

                if have_sec {
                    for k in 0..2 {
                        let off2 = dav1d_cdef_directions[dir + 4][k] as isize;
                        let off3 = dav1d_cdef_directions[dir + 0][k] as isize;
                        let s0 = load4rows_8bpc(t, tmp, base, off2, rows);
                        let s1 = load4rows_8bpc(t, tmp, base, -off2, rows);
                        let s2 = load4rows_8bpc(t, tmp, base, off3, rows);
                        let s3 = load4rows_8bpc(t, tmp, base, -off3, rows);

                        let sec_tap_k = (2 - k as i32) as i16;
                        let sec_tap_v = _mm512_set1_epi16(sec_tap_k);
                        let ds0 =
                            constrain_avx512(t, _mm512_sub_epi16(s0, px), sec_thresh, sec_shift_v);
                        let ds1 =
                            constrain_avx512(t, _mm512_sub_epi16(s1, px), sec_thresh, sec_shift_v);
                        let ds2 =
                            constrain_avx512(t, _mm512_sub_epi16(s2, px), sec_thresh, sec_shift_v);
                        let ds3 =
                            constrain_avx512(t, _mm512_sub_epi16(s3, px), sec_thresh, sec_shift_v);

                        let sec_sum = _mm512_add_epi16(
                            _mm512_add_epi16(ds0, ds1),
                            _mm512_add_epi16(ds2, ds3),
                        );
                        sum = _mm512_add_epi16(sum, _mm512_mullo_epi16(sec_tap_v, sec_sum));

                        if do_clamp {
                            min_v = _mm512_min_epu16(
                                min_v,
                                _mm512_min_epu16(
                                    _mm512_min_epu16(s0, s1),
                                    _mm512_min_epu16(s2, s3),
                                ),
                            );
                            max_v = _mm512_max_epi16(
                                max_v,
                                _mm512_max_epi16(
                                    _mm512_max_epi16(s0, s1),
                                    _mm512_max_epi16(s2, s3),
                                ),
                            );
                        }
                    }
                }

                // Rounding: (sum - (sum < 0) + 8) >> 4
                let neg_mask: __mmask32 = _mm512_cmpgt_epi16_mask(zero, sum);
                // add -1 where sum < 0 (subtract 1)
                let minus1 = _mm512_mask_blend_epi16(neg_mask, zero, _mm512_set1_epi16(-1));
                let adjusted = _mm512_add_epi16(sum, minus1);
                let adjusted = _mm512_add_epi16(adjusted, _mm512_set1_epi16(8));
                let adjusted = _mm512_srai_epi16::<4>(adjusted);
                let mut result = _mm512_add_epi16(px, adjusted);
                if do_clamp {
                    result = _mm512_max_epi16(result, min_v);
                    result = _mm512_min_epi16(result, max_v);
                }

                // Extract each row (128-bit lane), pack i16→u8, store.
                for j in 0..rows {
                    let lane = match j {
                        0 => _mm512_extracti32x4_epi32::<0>(result),
                        1 => _mm512_extracti32x4_epi32::<1>(result),
                        2 => _mm512_extracti32x4_epi32::<2>(result),
                        _ => _mm512_extracti32x4_epi32::<3>(result),
                    };
                    let row_u8 = _mm_packus_epi16(lane, _mm_setzero_si128());
                    let row_off = (offset as isize + (y0 + j) as isize * stride) as usize;
                    if w == 8 {
                        use super::pixel_access::storeu_128;
                        let mut out = [0u8; 16];
                        storeu_128!(&mut out, row_u8);
                        bytes[row_off..row_off + 8].copy_from_slice(&out[0..8]);
                    } else {
                        storei32!(&mut bytes[row_off..row_off + 4], row_u8);
                    }
                }

                y0 += 4;
            }
        },
    ); // with_cdef_guard_mut
}

/// Vectorized CDEF filter for 8bpc — processes 8 pixels per row using SSE.
/// Handles all block sizes (8x8, 4x8, 4x4) via w/h parameters.
/// For w=4, processes 8 lanes but only stores the low 4 bytes.
#[cfg(target_arch = "x86_64")]
#[arcane]
fn cdef_filter_block_simd_8bpc(
    t: Desktop64,
    tmp: &[u16],
    tmp_offset: usize,
    dst: PicOffset,
    _stride: isize,
    w: usize,
    h: usize,
    dir: usize,
    pri_strength: c_int,
    sec_strength: c_int,
    damping: c_int,
) {
    use super::pixel_access::{loadu_128, storei32, storeu_128};
    use crate::include::common::bitdepth::BitDepth8;

    let zero = _mm_setzero_si128();

    crate::include::dav1d::picture::with_cdef_guard_mut::<BitDepth8, _>(
        &dst,
        w,
        h,
        |bytes, offset, stride| {
            if pri_strength != 0 {
                let pri_tap = 4 - (pri_strength & 1);
                let pri_shift = cmp::max(0, damping - pri_strength.ilog2() as c_int);
                let pri_thresh = _mm_set1_epi16(pri_strength as i16);
                let pri_shift_v = _mm_cvtsi32_si128(pri_shift);

                if sec_strength != 0 {
                    // Both primary and secondary — full filter with min/max clamping
                    let sec_shift = damping - sec_strength.ilog2() as c_int;
                    let sec_thresh = _mm_set1_epi16(sec_strength as i16);
                    let sec_shift_v = _mm_cvtsi32_si128(sec_shift);

                    for y in 0..h {
                        let base = tmp_offset + y * TMP_STRIDE;
                        let px = loadu_128!(&tmp[base..base + 8], [u16; 8]);
                        let mut sum = zero;
                        let mut min_v = px;
                        let mut max_v = px;

                        let mut pri_tap_k = pri_tap;
                        for k in 0..2 {
                            let off = dav1d_cdef_directions[dir + 2][k] as isize;
                            let p0_i = (base as isize + off) as usize;
                            let p1_i = (base as isize - off) as usize;
                            let p0 = loadu_128!(&tmp[p0_i..p0_i + 8], [u16; 8]);
                            let p1 = loadu_128!(&tmp[p1_i..p1_i + 8], [u16; 8]);

                            let c0 =
                                constrain_128(t, _mm_sub_epi16(p0, px), pri_thresh, pri_shift_v);
                            let c1 =
                                constrain_128(t, _mm_sub_epi16(p1, px), pri_thresh, pri_shift_v);

                            let tap_v = _mm_set1_epi16(pri_tap_k as i16);
                            sum = _mm_add_epi16(sum, _mm_mullo_epi16(tap_v, _mm_add_epi16(c0, c1)));
                            pri_tap_k = pri_tap_k & 3 | 2;

                            // Use unsigned min to ignore boundary fill (0x8001 = large unsigned)
                            min_v = _mm_min_epu16(min_v, _mm_min_epu16(p0, p1));
                            // Use signed max to ignore boundary fill (0x8001 = -32767 signed)
                            max_v = _mm_max_epi16(max_v, _mm_max_epi16(p0, p1));

                            let off2 = dav1d_cdef_directions[dir + 4][k] as isize;
                            let off3 = dav1d_cdef_directions[dir + 0][k] as isize;
                            let s0_i = (base as isize + off2) as usize;
                            let s1_i = (base as isize - off2) as usize;
                            let s2_i = (base as isize + off3) as usize;
                            let s3_i = (base as isize - off3) as usize;
                            let s0 = loadu_128!(&tmp[s0_i..s0_i + 8], [u16; 8]);
                            let s1 = loadu_128!(&tmp[s1_i..s1_i + 8], [u16; 8]);
                            let s2 = loadu_128!(&tmp[s2_i..s2_i + 8], [u16; 8]);
                            let s3 = loadu_128!(&tmp[s3_i..s3_i + 8], [u16; 8]);

                            let sec_tap_k = (2 - k as i32) as i16;
                            let sec_tap_v = _mm_set1_epi16(sec_tap_k);
                            let ds0 =
                                constrain_128(t, _mm_sub_epi16(s0, px), sec_thresh, sec_shift_v);
                            let ds1 =
                                constrain_128(t, _mm_sub_epi16(s1, px), sec_thresh, sec_shift_v);
                            let ds2 =
                                constrain_128(t, _mm_sub_epi16(s2, px), sec_thresh, sec_shift_v);
                            let ds3 =
                                constrain_128(t, _mm_sub_epi16(s3, px), sec_thresh, sec_shift_v);

                            let sec_sum =
                                _mm_add_epi16(_mm_add_epi16(ds0, ds1), _mm_add_epi16(ds2, ds3));
                            sum = _mm_add_epi16(sum, _mm_mullo_epi16(sec_tap_v, sec_sum));

                            min_v = _mm_min_epu16(
                                min_v,
                                _mm_min_epu16(_mm_min_epu16(s0, s1), _mm_min_epu16(s2, s3)),
                            );
                            max_v = _mm_max_epi16(
                                max_v,
                                _mm_max_epi16(_mm_max_epi16(s0, s1), _mm_max_epi16(s2, s3)),
                            );
                        }

                        // Rounding: (sum - (sum < 0) + 8) >> 4
                        let neg_mask = _mm_cmpgt_epi16(zero, sum);
                        let adjusted = _mm_add_epi16(sum, neg_mask);
                        let adjusted = _mm_add_epi16(adjusted, _mm_set1_epi16(8));
                        let adjusted = _mm_srai_epi16::<4>(adjusted);
                        let result = _mm_add_epi16(px, adjusted);
                        let result = _mm_max_epi16(result, min_v);
                        let result = _mm_min_epi16(result, max_v);
                        let result_u8 = _mm_packus_epi16(result, zero);

                        let row_off = (offset as isize + y as isize * stride) as usize;
                        if w == 8 {
                            let mut out = [0u8; 16];
                            storeu_128!(&mut out, result_u8);
                            bytes[row_off..row_off + 8].copy_from_slice(&out[0..8]);
                        } else {
                            storei32!(&mut bytes[row_off..row_off + 4], result_u8);
                        }
                    }
                } else {
                    // Primary only — no min/max clamping
                    for y in 0..h {
                        let base = tmp_offset + y * TMP_STRIDE;
                        let px = loadu_128!(&tmp[base..base + 8], [u16; 8]);
                        let mut sum = zero;

                        let mut pri_tap_k = pri_tap;
                        for k in 0..2 {
                            let off = dav1d_cdef_directions[dir + 2][k] as isize;
                            let p0_i = (base as isize + off) as usize;
                            let p1_i = (base as isize - off) as usize;
                            let p0 = loadu_128!(&tmp[p0_i..p0_i + 8], [u16; 8]);
                            let p1 = loadu_128!(&tmp[p1_i..p1_i + 8], [u16; 8]);

                            let c0 =
                                constrain_128(t, _mm_sub_epi16(p0, px), pri_thresh, pri_shift_v);
                            let c1 =
                                constrain_128(t, _mm_sub_epi16(p1, px), pri_thresh, pri_shift_v);

                            let tap_v = _mm_set1_epi16(pri_tap_k as i16);
                            sum = _mm_add_epi16(sum, _mm_mullo_epi16(tap_v, _mm_add_epi16(c0, c1)));
                            pri_tap_k = pri_tap_k & 3 | 2;
                        }

                        let neg_mask = _mm_cmpgt_epi16(zero, sum);
                        let adjusted = _mm_add_epi16(sum, neg_mask);
                        let adjusted = _mm_add_epi16(adjusted, _mm_set1_epi16(8));
                        let adjusted = _mm_srai_epi16::<4>(adjusted);
                        let result = _mm_add_epi16(px, adjusted);
                        let result_u8 = _mm_packus_epi16(result, zero);

                        let row_off = (offset as isize + y as isize * stride) as usize;
                        if w == 8 {
                            let mut out = [0u8; 16];
                            storeu_128!(&mut out, result_u8);
                            bytes[row_off..row_off + 8].copy_from_slice(&out[0..8]);
                        } else {
                            storei32!(&mut bytes[row_off..row_off + 4], result_u8);
                        }
                    }
                }
            } else {
                // Secondary only — no min/max clamping
                let sec_shift = damping - sec_strength.ilog2() as c_int;
                let sec_thresh = _mm_set1_epi16(sec_strength as i16);
                let sec_shift_v = _mm_cvtsi32_si128(sec_shift);

                for y in 0..h {
                    let base = tmp_offset + y * TMP_STRIDE;
                    let px = loadu_128!(&tmp[base..base + 8], [u16; 8]);
                    let mut sum = zero;

                    for k in 0..2 {
                        let off2 = dav1d_cdef_directions[dir + 4][k] as isize;
                        let off3 = dav1d_cdef_directions[dir + 0][k] as isize;
                        let s0_i = (base as isize + off2) as usize;
                        let s1_i = (base as isize - off2) as usize;
                        let s2_i = (base as isize + off3) as usize;
                        let s3_i = (base as isize - off3) as usize;
                        let s0 = loadu_128!(&tmp[s0_i..s0_i + 8], [u16; 8]);
                        let s1 = loadu_128!(&tmp[s1_i..s1_i + 8], [u16; 8]);
                        let s2 = loadu_128!(&tmp[s2_i..s2_i + 8], [u16; 8]);
                        let s3 = loadu_128!(&tmp[s3_i..s3_i + 8], [u16; 8]);

                        let sec_tap_k = (2 - k as i32) as i16;
                        let sec_tap_v = _mm_set1_epi16(sec_tap_k);
                        let ds0 = constrain_128(t, _mm_sub_epi16(s0, px), sec_thresh, sec_shift_v);
                        let ds1 = constrain_128(t, _mm_sub_epi16(s1, px), sec_thresh, sec_shift_v);
                        let ds2 = constrain_128(t, _mm_sub_epi16(s2, px), sec_thresh, sec_shift_v);
                        let ds3 = constrain_128(t, _mm_sub_epi16(s3, px), sec_thresh, sec_shift_v);

                        let sec_sum =
                            _mm_add_epi16(_mm_add_epi16(ds0, ds1), _mm_add_epi16(ds2, ds3));
                        sum = _mm_add_epi16(sum, _mm_mullo_epi16(sec_tap_v, sec_sum));
                    }

                    let neg_mask = _mm_cmpgt_epi16(zero, sum);
                    let adjusted = _mm_add_epi16(sum, neg_mask);
                    let adjusted = _mm_add_epi16(adjusted, _mm_set1_epi16(8));
                    let adjusted = _mm_srai_epi16::<4>(adjusted);
                    let result = _mm_add_epi16(px, adjusted);
                    let result_u8 = _mm_packus_epi16(result, zero);

                    let row_off = (offset as isize + y as isize * stride) as usize;
                    if w == 8 {
                        let mut out = [0u8; 16];
                        storeu_128!(&mut out, result_u8);
                        bytes[row_off..row_off + 8].copy_from_slice(&out[0..8]);
                    } else {
                        storei32!(&mut bytes[row_off..row_off + 4], result_u8);
                    }
                }
            }
        },
    ); // with_cdef_guard_mut
}

// ============================================================================
// CDEF DIRECTION FINDING
// ============================================================================

// Diagonal lengths are 1..8..1; alternate directions have lengths
// 2,4,6,8,8,8,8,8,6,4,2. Unused padded lanes have zero weight.
const CDEF_DIAG_WEIGHTS: [i32; 16] = [
    840, 420, 280, 210, 168, 140, 120, 105, 120, 140, 168, 210, 280, 420, 840, 0,
];
const CDEF_ALT_WEIGHTS: [i32; 16] = [
    420, 210, 140, 105, 105, 105, 105, 105, 140, 210, 420, 0, 0, 0, 0, 0,
];

/// Sum squared line sums times 840 / line length. Normalized pixels are
/// -128..127. Cauchy-Schwarz bounds a direction cost by
/// 840 * sum(pixel^2) <= 840 * 64 * 128^2 = 880803840, so every nonnegative
/// partial cost and the full sum fit i32. Preserve first-direction tie order
/// in the caller when comparing the resulting exact integer costs.
#[cfg(target_arch = "x86_64")]
#[rite]
fn cdef_weighted_cost(_token: Desktop64, sums: &[i16; 16], weights: &[i32; 16]) -> u32 {
    sums.iter()
        .zip(weights)
        .map(|(&sum, &weight)| {
            let sum = i32::from(sum);
            (sum * sum * weight) as u32
        })
        .sum()
}

/// SSE SIMD implementation of cdef_find_dir for 8bpc.
/// Vectorizes diagonal/alt partial sum accumulation: SIMD load/add/store of 8 i16
/// values at variable offsets, reducing 8 scalar adds to 1 SIMD add per direction.
#[cfg(target_arch = "x86_64")]
#[rite]
fn hsum_i32_128(_t: Desktop64, v: __m128i) -> u32 {
    let s1 = _mm_add_epi32(v, _mm_shuffle_epi32::<0x4E>(v));
    let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32::<0xB1>(s1));
    _mm_cvtsi128_si32(s2) as u32
}

#[cfg(target_arch = "x86_64")]
#[rite]
fn shift_add_4_i16(
    _t: Desktop64,
    v0: __m128i,
    v1: __m128i,
    v2: __m128i,
    v3: __m128i,
) -> (__m128i, __m128i) {
    let lo = _mm_add_epi16(
        _mm_add_epi16(v0, _mm_slli_si128::<2>(v1)),
        _mm_add_epi16(_mm_slli_si128::<4>(v2), _mm_slli_si128::<6>(v3)),
    );
    let hi = _mm_add_epi16(
        _mm_add_epi16(_mm_srli_si128::<14>(v1), _mm_srli_si128::<12>(v2)),
        _mm_srli_si128::<10>(v3),
    );
    (lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[rite]
#[allow(clippy::too_many_arguments)]
fn diag_sums_i16(
    _t: Desktop64,
    r0: __m128i,
    r1: __m128i,
    r2: __m128i,
    r3: __m128i,
    r4: __m128i,
    r5: __m128i,
    r6: __m128i,
    r7: __m128i,
) -> (__m128i, __m128i) {
    let lo01 = _mm_add_epi16(r0, _mm_slli_si128::<2>(r1));
    let lo23 = _mm_add_epi16(_mm_slli_si128::<4>(r2), _mm_slli_si128::<6>(r3));
    let lo45 = _mm_add_epi16(_mm_slli_si128::<8>(r4), _mm_slli_si128::<10>(r5));
    let lo67 = _mm_add_epi16(_mm_slli_si128::<12>(r6), _mm_slli_si128::<14>(r7));
    let lo = _mm_add_epi16(_mm_add_epi16(lo01, lo23), _mm_add_epi16(lo45, lo67));

    let hi12 = _mm_add_epi16(_mm_srli_si128::<14>(r1), _mm_srli_si128::<12>(r2));
    let hi34 = _mm_add_epi16(_mm_srli_si128::<10>(r3), _mm_srli_si128::<8>(r4));
    let hi56 = _mm_add_epi16(_mm_srli_si128::<6>(r5), _mm_srli_si128::<4>(r6));
    let hi = _mm_add_epi16(
        _mm_add_epi16(hi12, hi34),
        _mm_add_epi16(hi56, _mm_srli_si128::<2>(r7)),
    );
    (lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[rite]
fn diag_cost_avx2(t: Desktop64, lo: __m128i, hi: __m128i, w_lo: __m256i, w_hi: __m256i) -> u32 {
    let v_lo = _mm256_cvtepi16_epi32(lo);
    let v_hi = _mm256_cvtepi16_epi32(hi);
    let p_lo = _mm256_mullo_epi32(_mm256_mullo_epi32(v_lo, v_lo), w_lo);
    let p_hi = _mm256_mullo_epi32(_mm256_mullo_epi32(v_hi, v_hi), w_hi);
    let sum8 = _mm256_add_epi32(p_lo, p_hi);
    let sum4 = _mm_add_epi32(
        _mm256_castsi256_si128(sum8),
        _mm256_extracti128_si256::<1>(sum8),
    );
    hsum_i32_128(t, sum4)
}

#[cfg(target_arch = "x86_64")]
#[rite]
fn alt_cost_avx2(t: Desktop64, lo: __m128i, hi: __m128i, w_lo: __m256i, w_hi: __m128i) -> u32 {
    let v_lo = _mm256_cvtepi16_epi32(lo);
    let v_hi = _mm_cvtepi16_epi32(hi);
    let p_lo = _mm256_mullo_epi32(_mm256_mullo_epi32(v_lo, v_lo), w_lo);
    let p_hi = _mm_mullo_epi32(_mm_mullo_epi32(v_hi, v_hi), w_hi);
    let sum4 = _mm_add_epi32(
        _mm_add_epi32(
            _mm256_castsi256_si128(p_lo),
            _mm256_extracti128_si256::<1>(p_lo),
        ),
        p_hi,
    );
    hsum_i32_128(t, sum4)
}

/// Register-resident 256-bit AVX2 `cdef_find_dir` core on 8 centered `i16` rows
/// packed into 4 `__m256i` registers (`(r0, r1)`, `(r2, r3)`, `(r4, r5)`, `(r6, r7)`).
/// Zero stack arrays or scalar scatters; preserves exact first-direction tie-break.
#[cfg(target_arch = "x86_64")]
#[rite]
fn cdef_find_dir_regs_avx2_8bpc(
    t: Desktop64,
    r01: __m256i,
    r23: __m256i,
    r45: __m256i,
    r67: __m256i,
    variance: &mut c_uint,
) -> c_int {
    let r0 = _mm256_castsi256_si128(r01);
    let r1 = _mm256_extracti128_si256::<1>(r01);
    let r2 = _mm256_castsi256_si128(r23);
    let r3 = _mm256_extracti128_si256::<1>(r23);
    let r4 = _mm256_castsi256_si128(r45);
    let r5 = _mm256_extracti128_si256::<1>(r45);
    let r6 = _mm256_castsi256_si128(r67);
    let r7 = _mm256_extracti128_si256::<1>(r67);

    // Row-pair sums feed hv1, alt2, alt3.
    let s01 = _mm_add_epi16(r0, r1);
    let s23 = _mm_add_epi16(r2, r3);
    let s45 = _mm_add_epi16(r4, r5);
    let s67 = _mm_add_epi16(r6, r7);
    let hv1 = _mm_add_epi16(_mm_add_epi16(s01, s23), _mm_add_epi16(s45, s67));

    // Pairwise horizontal sums feed hv0, alt0, alt1.
    let p0123 = _mm256_hadd_epi16(r01, r23);
    let p4567 = _mm256_hadd_epi16(r45, r67);
    let q = _mm256_hadd_epi16(p0123, p4567);
    let h = _mm256_hadd_epi16(q, q);
    let hv0 = _mm_unpacklo_epi16(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h));

    let mut cost = [0u32; 8];
    cost[2] = hsum_i32_128(t, _mm_madd_epi16(hv0, hv0)) * 105;
    cost[6] = hsum_i32_128(t, _mm_madd_epi16(hv1, hv1)) * 105;

    let alt_w_lo = _mm256_setr_epi32(420, 210, 140, 105, 105, 105, 105, 105);
    let alt_w_hi = _mm_setr_epi32(140, 210, 420, 0);

    // alt[0]: slope +2
    let p02 = _mm256_castsi256_si128(p0123);
    let p13 = _mm256_extracti128_si256::<1>(p0123);
    let p46 = _mm256_castsi256_si128(p4567);
    let p57 = _mm256_extracti128_si256::<1>(p4567);
    let (a0_lo, a0_hi) = shift_add_4_i16(
        t,
        _mm_unpacklo_epi64(p02, p46),
        _mm_unpacklo_epi64(p13, p57),
        _mm_unpackhi_epi64(p02, p46),
        _mm_unpackhi_epi64(p13, p57),
    );
    cost[1] = alt_cost_avx2(t, a0_lo, a0_hi, alt_w_lo, alt_w_hi);

    // alt[1]: slope -2 (reverse each 4-i16 pair group)
    let rp0123 = _mm256_shufflehi_epi16::<0x1B>(_mm256_shufflelo_epi16::<0x1B>(p0123));
    let rp4567 = _mm256_shufflehi_epi16::<0x1B>(_mm256_shufflelo_epi16::<0x1B>(p4567));
    let rp02 = _mm256_castsi256_si128(rp0123);
    let rp13 = _mm256_extracti128_si256::<1>(rp0123);
    let rp46 = _mm256_castsi256_si128(rp4567);
    let rp57 = _mm256_extracti128_si256::<1>(rp4567);
    let (a1_lo, a1_hi) = shift_add_4_i16(
        t,
        _mm_unpacklo_epi64(rp02, rp46),
        _mm_unpacklo_epi64(rp13, rp57),
        _mm_unpackhi_epi64(rp02, rp46),
        _mm_unpackhi_epi64(rp13, rp57),
    );
    cost[3] = alt_cost_avx2(t, a1_lo, a1_hi, alt_w_lo, alt_w_hi);

    // alt[2] & alt[3]: slopes -1/2 and +1/2
    let (a2_lo, a2_hi) = shift_add_4_i16(t, s67, s45, s23, s01);
    cost[5] = alt_cost_avx2(t, a2_lo, a2_hi, alt_w_lo, alt_w_hi);
    let (a3_lo, a3_hi) = shift_add_4_i16(t, s01, s23, s45, s67);
    cost[7] = alt_cost_avx2(t, a3_lo, a3_hi, alt_w_lo, alt_w_hi);

    // diag[0] & diag[1]: slopes +1 and -1
    let diag_w_lo = _mm256_setr_epi32(840, 420, 280, 210, 168, 140, 120, 105);
    let diag_w_hi = _mm256_setr_epi32(120, 140, 168, 210, 280, 420, 840, 0);
    let (d0_lo, d0_hi) = diag_sums_i16(t, r0, r1, r2, r3, r4, r5, r6, r7);
    cost[0] = diag_cost_avx2(t, d0_lo, d0_hi, diag_w_lo, diag_w_hi);

    let rev_shuf = _mm256_setr_epi8(
        14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6, 7,
        4, 5, 2, 3, 0, 1,
    );
    let rr01 = _mm256_shuffle_epi8(r01, rev_shuf);
    let rr23 = _mm256_shuffle_epi8(r23, rev_shuf);
    let rr45 = _mm256_shuffle_epi8(r45, rev_shuf);
    let rr67 = _mm256_shuffle_epi8(r67, rev_shuf);
    let (d1_lo, d1_hi) = diag_sums_i16(
        t,
        _mm256_castsi256_si128(rr01),
        _mm256_extracti128_si256::<1>(rr01),
        _mm256_castsi256_si128(rr23),
        _mm256_extracti128_si256::<1>(rr23),
        _mm256_castsi256_si128(rr45),
        _mm256_extracti128_si256::<1>(rr45),
        _mm256_castsi256_si128(rr67),
        _mm256_extracti128_si256::<1>(rr67),
    );
    cost[4] = diag_cost_avx2(t, d1_lo, d1_hi, diag_w_lo, diag_w_hi);

    let mut best_dir = 0;
    let mut best_cost = cost[0];
    for (n, &c) in cost.iter().enumerate() {
        if c > best_cost {
            best_cost = c;
            best_dir = n;
        }
    }

    *variance = (best_cost - cost[best_dir ^ 4]) >> 10;
    best_dir as c_int
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn cdef_find_dir_simd_8bpc(token: Desktop64, img: PicOffset, variance: &mut c_uint) -> c_int {
    use super::pixel_access::loadu_128;
    use crate::include::common::bitdepth::BitDepth8;

    let mut block = [[0u8; 8]; 8];
    img.for_rows::<BitDepth8, _>(8, 8, |y, row| block[y].copy_from_slice(&row[..8]));

    let flat = block.as_flattened();
    let sub128 = _mm256_set1_epi16(128);
    let r01 = _mm256_sub_epi16(
        _mm256_cvtepu8_epi16(loadu_128!(<&[u8; 16]>::try_from(&flat[0..16]).unwrap())),
        sub128,
    );
    let r23 = _mm256_sub_epi16(
        _mm256_cvtepu8_epi16(loadu_128!(<&[u8; 16]>::try_from(&flat[16..32]).unwrap())),
        sub128,
    );
    let r45 = _mm256_sub_epi16(
        _mm256_cvtepu8_epi16(loadu_128!(<&[u8; 16]>::try_from(&flat[32..48]).unwrap())),
        sub128,
    );
    let r67 = _mm256_sub_epi16(
        _mm256_cvtepu8_epi16(loadu_128!(<&[u8; 16]>::try_from(&flat[48..64]).unwrap())),
        sub128,
    );

    cdef_find_dir_regs_avx2_8bpc(token, r01, r23, r45, r67, variance)
}

/// Scalar implementation of cdef_find_dir (reference for SIMD development)
/// Returns direction (0-7) and sets variance
#[inline(never)]
fn cdef_find_dir_scalar<BD: BitDepth>(img: PicOffset, variance: &mut c_uint, bd: BD) -> c_int {
    let bitdepth_min_8 = bd.bitdepth() - 8;
    let mut partial_sum_hv = [[0i32; 8]; 2];
    let mut partial_sum_diag = [[0i32; 15]; 2];
    let mut partial_sum_alt = [[0i32; 11]; 4];

    const W: usize = 8;
    const H: usize = 8;

    // One borrow for the 8x8 block instead of one per row.
    img.for_rows::<BD, _>(W, H, |y, img| {
        for x in 0..W {
            let px = (img[x].as_::<c_int>() >> bitdepth_min_8) - 128;

            partial_sum_diag[0][y + x] += px;
            partial_sum_alt[0][y + (x >> 1)] += px;
            partial_sum_hv[0][y] += px;
            partial_sum_alt[1][3 + y - (x >> 1)] += px;
            partial_sum_diag[1][7 + y - x] += px;
            partial_sum_alt[2][3 - (y >> 1) + x] += px;
            partial_sum_hv[1][x] += px;
            partial_sum_alt[3][(y >> 1) + x] += px;
        }
    });

    let mut cost = [0u32; 8];
    for n in 0..8 {
        cost[2] += (partial_sum_hv[0][n] * partial_sum_hv[0][n]) as c_uint;
        cost[6] += (partial_sum_hv[1][n] * partial_sum_hv[1][n]) as c_uint;
    }
    cost[2] *= 105;
    cost[6] *= 105;

    static DIV_TABLE: [u16; 7] = [840, 420, 280, 210, 168, 140, 120];
    for n in 0..7 {
        let d = DIV_TABLE[n] as c_int;
        cost[0] += ((partial_sum_diag[0][n] * partial_sum_diag[0][n]
            + partial_sum_diag[0][14 - n] * partial_sum_diag[0][14 - n])
            * d) as c_uint;
        cost[4] += ((partial_sum_diag[1][n] * partial_sum_diag[1][n]
            + partial_sum_diag[1][14 - n] * partial_sum_diag[1][14 - n])
            * d) as c_uint;
    }
    cost[0] += (partial_sum_diag[0][7] * partial_sum_diag[0][7] * 105) as c_uint;
    cost[4] += (partial_sum_diag[1][7] * partial_sum_diag[1][7] * 105) as c_uint;

    for n in 0..4 {
        let cost_ptr = &mut cost[n * 2 + 1];
        for m in 0..5 {
            *cost_ptr += (partial_sum_alt[n][3 + m] * partial_sum_alt[n][3 + m]) as c_uint;
        }
        *cost_ptr *= 105;
        for m in 0..3 {
            let d = DIV_TABLE[2 * m + 1] as c_int;
            *cost_ptr += ((partial_sum_alt[n][m] * partial_sum_alt[n][m]
                + partial_sum_alt[n][10 - m] * partial_sum_alt[n][10 - m])
                * d) as c_uint;
        }
    }

    let mut best_dir = 0;
    let mut best_cost = cost[0];
    for n in 0..8 {
        if cost[n] > best_cost {
            best_cost = cost[n];
            best_dir = n;
        }
    }

    *variance = (best_cost - cost[best_dir ^ 4]) >> 10;
    best_dir as c_int
}

/// SSE SIMD implementation of cdef_find_dir for 16bpc.
/// Same structure as 8bpc: pixels are shifted right by bitdepth_min_8 and
/// centered around 0, giving the same partial sum ranges as 8bpc.
#[cfg(target_arch = "x86_64")]
#[arcane]
fn cdef_find_dir_simd_16bpc(
    token: Desktop64,
    img: PicOffset,
    variance: &mut c_uint,
    bitdepth: u8,
) -> c_int {
    use super::pixel_access::{loadu_128, storeu_128};
    use crate::include::common::bitdepth::BitDepth16;

    let shift = (bitdepth - 8) as i32;
    let shift_v = _mm_cvtsi32_si128(shift);
    let sub128 = _mm_set1_epi16(128);

    // Padded to 16 i16 for unaligned SIMD access at variable offsets.
    let mut partial_sum_diag0 = [0i16; 16]; // indices 0..14
    let mut partial_sum_diag1 = [0i16; 16]; // indices 0..14
    let mut partial_sum_alt0 = [0i16; 16]; // indices 0..10
    let mut partial_sum_alt1 = [0i16; 16]; // indices 0..10
    let mut partial_sum_alt2 = [0i16; 16]; // indices 0..10
    let mut partial_sum_alt3 = [0i16; 16]; // indices 0..10
    let mut hv0 = [0i16; 8];
    let mut hv1_vec = _mm_setzero_si128();

    // One borrow for the 8x8 block; see `cdef_find_dir_simd_8bpc`.
    let mut block = [[0u16; 8]; 8];
    img.for_rows::<BitDepth16, _>(8, 8, |y, row| block[y].copy_from_slice(&row[..8]));

    for y in 0..8usize {
        // Load 8 u16 pixels, shift right by bitdepth_min_8, truncate to i16, subtract 128
        let mut row_u16 = [0u16; 8];
        row_u16.copy_from_slice(&block[y]);
        let raw = loadu_128!(&row_u16);
        let shifted = _mm_srl_epi16(raw, shift_v);
        let row = _mm_sub_epi16(shifted, sub128);

        // Extract to array for scatter operations
        let mut px = [0i16; 8];
        storeu_128!(&mut px, row);

        // hv[0][y] = sum of row
        hv0[y] = px[0] + px[1] + px[2] + px[3] + px[4] + px[5] + px[6] + px[7];

        // hv[1]: vertical accumulation (each lane = one column)
        hv1_vec = _mm_add_epi16(hv1_vec, row);

        // diag[0][y+x]: 8 consecutive values at offset y (SIMD add)
        let d0 = loadu_128!(&partial_sum_diag0[y..y + 8], [i16; 8]);
        storeu_128!(
            <&mut [i16; 8]>::try_from(&mut partial_sum_diag0[y..y + 8]).unwrap(),
            _mm_add_epi16(d0, row)
        );

        // diag[1][7+y-x]: reversed row at offset y (SIMD byte-reverse + add)
        let rev = _mm_shuffle_epi8(
            row,
            _mm_set_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14),
        );
        let d1 = loadu_128!(&partial_sum_diag1[y..y + 8], [i16; 8]);
        storeu_128!(
            <&mut [i16; 8]>::try_from(&mut partial_sum_diag1[y..y + 8]).unwrap(),
            _mm_add_epi16(d1, rev)
        );

        // alt[0][y + (x >> 1)]: pairwise sums → 4 values at offset y
        let pair0 = px[0] + px[1];
        let pair1 = px[2] + px[3];
        let pair2 = px[4] + px[5];
        let pair3 = px[6] + px[7];
        partial_sum_alt0[y] += pair0;
        partial_sum_alt0[y + 1] += pair1;
        partial_sum_alt0[y + 2] += pair2;
        partial_sum_alt0[y + 3] += pair3;

        // alt[1][3 + y - (x >> 1)]: reversed pairwise sums at offset y
        partial_sum_alt1[y] += pair3;
        partial_sum_alt1[y + 1] += pair2;
        partial_sum_alt1[y + 2] += pair1;
        partial_sum_alt1[y + 3] += pair0;

        // alt[2][3 - (y >> 1) + x]: 8 consecutive at offset (3 - y/2) (SIMD add)
        let base2 = 3 - (y >> 1);
        let a2 = loadu_128!(&partial_sum_alt2[base2..base2 + 8], [i16; 8]);
        storeu_128!(
            <&mut [i16; 8]>::try_from(&mut partial_sum_alt2[base2..base2 + 8]).unwrap(),
            _mm_add_epi16(a2, row)
        );

        // alt[3][(y >> 1) + x]: 8 consecutive at offset (y/2) (SIMD add)
        let base3 = y >> 1;
        let a3 = loadu_128!(&partial_sum_alt3[base3..base3 + 8], [i16; 8]);
        storeu_128!(
            <&mut [i16; 8]>::try_from(&mut partial_sum_alt3[base3..base3 + 8]).unwrap(),
            _mm_add_epi16(a3, row)
        );
    }

    let mut hv1 = [0i16; 8];
    storeu_128!(&mut hv1, hv1_vec);

    // === Cost computation (scalar — small fixed-size loops) ===
    let mut cost = [0u32; 8];
    for n in 0..8 {
        cost[2] += (hv0[n] as i32 * hv0[n] as i32) as u32;
        cost[6] += (hv1[n] as i32 * hv1[n] as i32) as u32;
    }
    cost[2] *= 105;
    cost[6] *= 105;

    cost[0] = cdef_weighted_cost(token, &partial_sum_diag0, &CDEF_DIAG_WEIGHTS);
    cost[4] = cdef_weighted_cost(token, &partial_sum_diag1, &CDEF_DIAG_WEIGHTS);
    for (n, sums) in [
        &partial_sum_alt0,
        &partial_sum_alt1,
        &partial_sum_alt2,
        &partial_sum_alt3,
    ]
    .into_iter()
    .enumerate()
    {
        cost[n * 2 + 1] = cdef_weighted_cost(token, sums, &CDEF_ALT_WEIGHTS);
    }

    let mut best_dir = 0;
    let mut best_cost = cost[0];
    for n in 0..8 {
        if cost[n] > best_cost {
            best_cost = cost[n];
            best_dir = n;
        }
    }

    *variance = (best_cost - cost[best_dir ^ 4]) >> 10;
    best_dir as c_int
}

// ============================================================================
// MODULE TESTS
// ============================================================================

// Test module gated behind `asm` because calling #[target_feature] functions
// from a non-target_feature context requires unsafe, which is forbidden in default build.
#[cfg(all(test, use_asm))]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    use crate::src::safe_simd::pixel_access::{loadu_256, storeu_256};

    #[test]
    fn test_constrain_avx2() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }

        // Test constrain with known values
        let diff: [i16; 16] = [
            0, 1, -1, 10, -10, 50, -50, 100, -100, 5, -5, 15, -15, 30, -30, 127,
        ];
        let threshold = 20i16;
        let shift = 2;

        // Scalar reference
        let scalar_results: Vec<i16> = diff
            .iter()
            .map(|&d| {
                let adiff = d.abs() as i32;
                let term = threshold as i32 - (adiff >> shift);
                let max_term = term.max(0);
                let result_abs = (adiff as i32).min(max_term);
                if d >= 0 {
                    result_abs as i16
                } else {
                    -(result_abs as i16)
                }
            })
            .collect();

        // SAFETY: We checked is_x86_feature_detected!("avx2") above.
        unsafe {
            let token = crate::src::cpu::summon_avx2().expect("AVX2 required for test");
            let diff_vec = loadu_256!(&diff);
            let thresh_vec = _mm256_set1_epi16(threshold);
            let shift_vec = _mm_cvtsi32_si128(shift);

            let result = constrain_avx2(token, diff_vec, thresh_vec, shift_vec);

            let mut simd_results = [0i16; 16];
            storeu_256!(&mut simd_results, result);

            assert_eq!(simd_results.as_slice(), scalar_results.as_slice());
        }
    }
}

// Pure-safe test module (no `asm` feature needed): verifies the AVX-512 8bpc
// CDEF constrain is bit-identical to the 128-bit AVX2 path and to scalar.
// `#[arcane]` drivers are safe trampolines callable from plain test context.
#[cfg(all(test, target_arch = "x86_64"))]
mod tests_avx512 {
    use super::*;
    use crate::src::safe_simd::pixel_access::{loadu_128, loadu_512, storeu_128, storeu_512};

    /// Run constrain on 32 i16 via the AVX-512 path, return the 32 results.
    #[arcane]
    fn run_constrain_avx512(
        t: Server64,
        diff: &[i16; 32],
        threshold: i16,
        shift: i32,
    ) -> [i16; 32] {
        let diff_v = loadu_512!(diff, [i16; 32]);
        let thr_v = _mm512_set1_epi16(threshold);
        let shift_v = _mm_cvtsi32_si128(shift);
        let r = constrain_avx512(t, diff_v, thr_v, shift_v);
        let mut out = [0i16; 32];
        storeu_512!(&mut out, [i16; 32], r);
        out
    }

    /// Run constrain on 8 i16 via the 128-bit AVX2 path, return the 8 results.
    #[arcane]
    fn run_constrain_128(t: Desktop64, diff: &[i16; 8], threshold: i16, shift: i32) -> [i16; 8] {
        let diff_v = loadu_128!(diff, [i16; 8]);
        let thr_v = _mm_set1_epi16(threshold);
        let shift_v = _mm_cvtsi32_si128(shift);
        let r = constrain_128(t, diff_v, thr_v, shift_v);
        let mut out = [0i16; 8];
        storeu_128!(&mut out, r);
        out
    }

    /// Scalar reference that mirrors the SIMD i16 semantics exactly:
    /// `_mm*_abs_epi16(i16::MIN)` saturates to `i16::MIN` (not 32768), and all
    /// arithmetic is modular i16 (`wrapping_*`). This is the contract every
    /// CDEF constrain path (scalar decode, AVX2, AVX-512) must honour, because
    /// CDEF clamps the result with min/max afterward.
    fn constrain_ref(d: i16, threshold: i16, shift: i32) -> i16 {
        let adiff = d.wrapping_abs(); // i16::MIN.wrapping_abs() == i16::MIN, matches _mm_abs_epi16
        let shifted = (adiff as i32) >> shift; // arithmetic shift of sign-extended i16
        let term = (threshold as i32).wrapping_sub(shifted) as i16; // _mm_sub_epi16
        let max_term = term.max(0); // _mm_max_epi16(term, 0)
        let result_abs = adiff.min(max_term); // _mm_min_epi16(adiff, max_term)
        if d < 0 {
            (0i16).wrapping_sub(result_abs)
        } else {
            result_abs
        }
    }

    // Tiny deterministic LCG so the test needs no external rand dep.
    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
    }

    #[test]
    fn avx512_constrain_matches_avx2_and_scalar() {
        let (v4, v3) = match (
            crate::src::cpu::summon_avx512(),
            crate::src::cpu::summon_avx2(),
        ) {
            (Some(a), Some(b)) => (a, b),
            _ => return, // AVX-512 not available on this CPU; covered by CI elsewhere.
        };

        let mut rng = Lcg(0x1234_5678_9abc_def0);
        // CDEF diffs come from `p - px` where pixels are 0..255 plus the 0x8001
        // boundary fill; cover a wide signed range including extremes.
        for _ in 0..4096 {
            // threshold = strength (1..=63 typical), shift = damping-derived (0..=7).
            let threshold = (1 + (rng.next_u32() % 63)) as i16;
            let shift = (rng.next_u32() % 8) as i32;

            let mut diff = [0i16; 32];
            for d in diff.iter_mut() {
                // Mix small diffs, large diffs, and the boundary-fill sentinel.
                let r = rng.next_u32();
                *d = match r % 8 {
                    0 => 0x7fff,
                    1 => -0x8000,
                    2 => 0x8001u16 as i16, // boundary fill sentinel as diff
                    _ => ((r % 1023) as i16) - 511,
                };
            }

            let out512 = run_constrain_avx512(v4, &diff, threshold, shift);

            // Compare against scalar reference.
            for (i, &d) in diff.iter().enumerate() {
                assert_eq!(
                    out512[i],
                    constrain_ref(d, threshold, shift),
                    "v4 vs scalar mismatch: diff={d} thr={threshold} shift={shift} lane={i}"
                );
            }

            // Compare against the 128-bit AVX2 path, lane-for-lane, all 4 chunks.
            for chunk in 0..4 {
                let mut d8 = [0i16; 8];
                d8.copy_from_slice(&diff[chunk * 8..chunk * 8 + 8]);
                let out128 = run_constrain_128(v3, &d8, threshold, shift);
                assert_eq!(
                    &out512[chunk * 8..chunk * 8 + 8],
                    &out128[..],
                    "v4 vs avx2 mismatch: thr={threshold} shift={shift} chunk={chunk}"
                );
            }
        }
    }
}

// ============================================================================
// CDEF FILTER FUNCTIONS (SIMD)
// ============================================================================

use crate::include::common::intops::iclip;

// TMP_STRIDE is 12 in the original cdef.rs
pub(super) const TMP_STRIDE: usize = 12;

/// Scalar constrain function
#[inline(always)]
fn constrain_scalar(diff: i32, threshold: c_int, shift: c_int) -> i32 {
    let adiff = diff.abs();
    let term = threshold - (adiff >> shift);
    let max_term = cmp::max(0, term);
    let result = cmp::min(adiff, max_term);
    if diff < 0 { -result } else { result }
}

/// Scalar CDEF filter fallback for 8bpc, used on non-x86_64 or when AVX2 unavailable.
pub(super) fn cdef_filter_block_scalar_8bpc(
    tmp: &[u16],
    tmp_offset: usize,
    dst: PicOffset,
    _stride: isize,
    w: usize,
    h: usize,
    dir: usize,
    pri_strength: c_int,
    sec_strength: c_int,
    damping: c_int,
) {
    use crate::include::common::bitdepth::BitDepth8;

    let tmp = tmp.flex();

    crate::include::dav1d::picture::with_cdef_guard_mut::<BitDepth8, _>(
        &dst,
        w,
        h,
        |bytes, offset, stride| {
            let mut p = bytes.flex_mut();

            if pri_strength != 0 {
                let pri_tap = 4 - (pri_strength & 1);
                let pri_shift = cmp::max(0, damping - pri_strength.ilog2() as c_int);

                if sec_strength != 0 {
                    let sec_shift = damping - sec_strength.ilog2() as c_int;

                    for y in 0..h {
                        let row_base = (tmp_offset + y * TMP_STRIDE) as isize;
                        let row_off = (offset as isize + y as isize * stride) as usize;

                        for x in 0..w {
                            let px = p[row_off + x] as i32;
                            let mut sum = 0i32;
                            let mut max = px;
                            let mut min = px;
                            let base = row_base + x as isize;

                            let mut pri_tap_k = pri_tap;
                            for k in 0..2 {
                                let off1 = dav1d_cdef_directions[dir + 2][k] as isize;
                                // Sign-extend: fill 0xC000u16 → -16384i16 → -16384i32
                                let p0 = tmp[(base + off1) as usize] as i16 as i32;
                                let p1 = tmp[(base - off1) as usize] as i16 as i32;

                                sum +=
                                    pri_tap_k * constrain_scalar(p0 - px, pri_strength, pri_shift);
                                sum +=
                                    pri_tap_k * constrain_scalar(p1 - px, pri_strength, pri_shift);

                                pri_tap_k = pri_tap_k & 3 | 2;

                                // Unsigned min: fill (-16384 as u32 = very large) not selected
                                min = cmp::min(cmp::min(p0 as u32, p1 as u32), min as u32) as i32;
                                // Signed max: fill (-16384) not selected
                                max = cmp::max(cmp::max(p0, p1), max);

                                let off2 = dav1d_cdef_directions[dir + 4][k] as isize;
                                let off3 = dav1d_cdef_directions[dir + 0][k] as isize;
                                let s0 = tmp[(base + off2) as usize] as i16 as i32;
                                let s1 = tmp[(base - off2) as usize] as i16 as i32;
                                let s2 = tmp[(base + off3) as usize] as i16 as i32;
                                let s3 = tmp[(base - off3) as usize] as i16 as i32;

                                let sec_tap = 2 - k as i32;
                                sum += sec_tap * constrain_scalar(s0 - px, sec_strength, sec_shift);
                                sum += sec_tap * constrain_scalar(s1 - px, sec_strength, sec_shift);
                                sum += sec_tap * constrain_scalar(s2 - px, sec_strength, sec_shift);
                                sum += sec_tap * constrain_scalar(s3 - px, sec_strength, sec_shift);

                                min = cmp::min(
                                    cmp::min(
                                        cmp::min(s0 as u32, s1 as u32),
                                        cmp::min(s2 as u32, s3 as u32),
                                    ),
                                    min as u32,
                                ) as i32;
                                max = cmp::max(cmp::max(cmp::max(cmp::max(s0, s1), s2), s3), max);
                            }

                            p[row_off + x] =
                                iclip(px + (sum - (sum < 0) as i32 + 8 >> 4), min, max) as u8;
                        }
                    }
                } else {
                    for y in 0..h {
                        let row_base = (tmp_offset + y * TMP_STRIDE) as isize;
                        let row_off = (offset as isize + y as isize * stride) as usize;

                        for x in 0..w {
                            let px = p[row_off + x] as i32;
                            let mut sum = 0i32;
                            let base = row_base + x as isize;

                            let mut pri_tap_k = pri_tap;
                            for k in 0..2 {
                                let off = dav1d_cdef_directions[dir + 2][k] as isize;
                                let p0 = tmp[(base + off) as usize] as i32;
                                let p1 = tmp[(base - off) as usize] as i32;

                                sum +=
                                    pri_tap_k * constrain_scalar(p0 - px, pri_strength, pri_shift);
                                sum +=
                                    pri_tap_k * constrain_scalar(p1 - px, pri_strength, pri_shift);

                                pri_tap_k = pri_tap_k & 3 | 2;
                            }

                            p[row_off + x] = (px + (sum - (sum < 0) as i32 + 8 >> 4)) as u8;
                        }
                    }
                }
            } else {
                let sec_shift = damping - sec_strength.ilog2() as c_int;

                for y in 0..h {
                    let row_base = (tmp_offset + y * TMP_STRIDE) as isize;
                    let row_off = (offset as isize + y as isize * stride) as usize;

                    for x in 0..w {
                        let px = p[row_off + x] as i32;
                        let mut sum = 0i32;
                        let base = row_base + x as isize;

                        for k in 0..2 {
                            let off1 = dav1d_cdef_directions[dir + 4][k] as isize;
                            let off2 = dav1d_cdef_directions[dir + 0][k] as isize;
                            let s0 = tmp[(base + off1) as usize] as i32;
                            let s1 = tmp[(base - off1) as usize] as i32;
                            let s2 = tmp[(base + off2) as usize] as i32;
                            let s3 = tmp[(base - off2) as usize] as i32;

                            let sec_tap = 2 - k as i32;
                            sum += sec_tap * constrain_scalar(s0 - px, sec_strength, sec_shift);
                            sum += sec_tap * constrain_scalar(s1 - px, sec_strength, sec_shift);
                            sum += sec_tap * constrain_scalar(s2 - px, sec_strength, sec_shift);
                            sum += sec_tap * constrain_scalar(s3 - px, sec_strength, sec_shift);
                        }

                        p[row_off + x] = (px + (sum - (sum < 0) as i32 + 8 >> 4)) as u8;
                    }
                }
            }
        },
    ); // with_cdef_guard_mut
}

/// Padding function for 8bpc - copies edge pixels into temporary buffer.
/// Merged loops: source + left + right in one pass to halve DisjointMut calls.
pub(super) fn padding_8bpc(
    tmp: &mut [u16],
    dst: PicOffset,
    left: &[LeftPixelRow2px<u8>; 8],
    top: &CdefTop,
    bottom: &CdefBottom,
    w: usize,
    h: usize,
    edges: CdefEdgeFlags,
) {
    use crate::include::common::bitdepth::BitDepth8;

    let stride = dst.pixel_stride::<BitDepth8>();

    // Fill with CDEF_VERY_LARGE: 0xC000 (49152 unsigned, -16384 signed).
    // This value is chosen so that:
    //   - _mm_min_epu16 (unsigned) won't select it as min (49152 > any pixel)
    //   - _mm_max_epi16 (signed) won't select it as max (-16384 < any pixel)
    //   - constrain() returns 0 for it (|diff| > threshold for all pixels)
    //   - |fill - pixel| never equals i16::MIN for any valid pixel (avoids abs overflow)
    //     Worst case: |0xC000 - 0| = 16384, which fits in i16.
    let very_large = 0xC000u16;
    tmp.fill(very_large);
    let mut tmp = tmp.flex_mut();

    let tmp_offset = 2 * TMP_STRIDE + 2;
    let need_left = edges.contains(CdefEdgeFlags::HAVE_LEFT);
    let need_right = edges.contains(CdefEdgeFlags::HAVE_RIGHT);

    // Single pass: copy source pixels + left/right edges per row.
    // This uses one DisjointMut slice per row instead of two (source + right).
    let slice_w = w + if need_right { 2 } else { 0 };
    // One borrow for the whole block (a banded rect record, or a single hull when the
    // frame is single-tile / single-threaded) instead of one registration per row:
    // these per-row reads were ~half of all tracker registrations and nearly all the
    // contended lock acquisitions of a tile-threaded 4K inter decode.
    dst.for_rows::<BitDepth8, _>(slice_w, h, |y, src| {
        let row_offset = tmp_offset + y * TMP_STRIDE;

        // Left edge (from separate left[] array, not PicOffset)
        if need_left {
            tmp[row_offset - 2] = left[y][0] as u16;
            tmp[row_offset - 1] = left[y][1] as u16;
        }

        // Source pixels + right edge — exact-length subslices so the
        // widening loop carries no per-element bounds checks. The measured
        // baseline-target release build emits SSE2 unpack widening here.
        tmp[row_offset..row_offset + slice_w]
            .iter_mut()
            .zip(&src[..slice_w])
            .for_each(|(d, &s)| *d = s as u16);
    });

    // Handle top edge (safe slice access via DisjointMut)
    if edges.contains(CdefEdgeFlags::HAVE_TOP) {
        let have_left = edges.contains(CdefEdgeFlags::HAVE_LEFT);
        // Guard offset: only extend left by 2 when HAVE_LEFT is set (need left
        // border pixels). Without HAVE_LEFT, start at offset+0 to keep the guard
        // within this row's bounds — avoids overlapping with backup2lines writing
        // to the adjacent row in cdef_line_buf.
        let left_ext = if have_left { 2usize } else { 0 };
        let x_end = if edges.contains(CdefEdgeFlags::HAVE_RIGHT) {
            w + 4
        } else {
            w + 2
        };
        let guard_len = x_end - 2 + left_ext; // pixels to lock: left_ext + (x_end - 2)
        let guard_start = top.offset.wrapping_sub(left_ext);
        for dy in 0..2usize {
            let row_offset = tmp_offset - (2 - dy) * TMP_STRIDE;
            let guard_start = guard_start.wrapping_add_signed(dy as isize * stride);
            let slice = top.data.slice_as::<_, u8>((guard_start.., ..guard_len));
            // Copy pixels: slice[0..left_ext] are left border (if present),
            // slice[left_ext..] are the block + right border.
            // In tmp, positions 0..left_ext map to left border, left_ext.. to block.
            tmp[row_offset - left_ext..row_offset - left_ext + guard_len]
                .iter_mut()
                .zip(&slice[..guard_len])
                .for_each(|(d, &s)| *d = s as u16);
        }
    }

    // Handle bottom edge (safe slice access via DisjointMut/PicOrBuf)
    if edges.contains(CdefEdgeFlags::HAVE_BOTTOM) {
        let x_start = if edges.contains(CdefEdgeFlags::HAVE_LEFT) {
            0usize
        } else {
            2
        };
        let x_end = if edges.contains(CdefEdgeFlags::HAVE_RIGHT) {
            w + 4
        } else {
            w + 2
        };
        // Picture rows (the sb row below) are one two-row borrow; line-buffer rows
        // (`PicOrBuf::Buf`) stay per-row.
        if let PicOrBuf::Pic(pic) = bottom.data {
            // Same exact-window discipline as the top loop above: never guard the
            // skipped left-padding columns.
            let first = WithOffset {
                data: pic,
                offset: bottom.offset.wrapping_sub(2).wrapping_add(x_start),
            };
            first.for_rows::<BitDepth8, _>(x_end - x_start, 2, |dy, row| {
                let row_offset = tmp_offset + (h + dy) * TMP_STRIDE;
                let n = x_end - x_start;
                tmp[row_offset + x_start - 2..row_offset + x_start - 2 + n]
                    .iter_mut()
                    .zip(&row[..n])
                    .for_each(|(d, &s)| *d = s as u16);
            });
        } else {
            let PicOrBuf::Buf(buf) = bottom.data else {
                unreachable!("picture rows handled above")
            };
            let n = x_end - x_start;
            let row_base = bottom.offset.wrapping_sub(2) + x_start;
            for dy in 0..2usize {
                let row_offset = tmp_offset + (h + dy) * TMP_STRIDE;
                let row_start = row_base.wrapping_add_signed(dy as isize * stride);
                let slice = buf.slice_as::<_, u8>((row_start.., ..n));
                tmp[row_offset + x_start - 2..row_offset + x_start - 2 + n]
                    .iter_mut()
                    .zip(&slice[..n])
                    .for_each(|(d, &s)| *d = s as u16);
            }
        }
    }
}

/// CDEF filter using AVX2 SIMD for 8bpc 8x8 block
#[cfg(target_arch = "x86_64")]
fn cdef_filter_8x8_8bpc_avx2_inner(
    dst: PicOffset,
    left: &[LeftPixelRow2px<u8>; 8],
    top: &CdefTop,
    bottom: &CdefBottom,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
) {
    use crate::include::common::bitdepth::BitDepth8;

    let mut tmp = [0u16; TMP_STRIDE * 12];
    padding_8bpc(&mut tmp, dst, left, top, bottom, 8, 8, edges);

    let tmp_offset = 2 * TMP_STRIDE + 2;
    let stride = dst.pixel_stride::<BitDepth8>();

    #[cfg(target_arch = "x86_64")]
    if let Some(token) = crate::src::cpu::summon_avx512() {
        cdef_filter_block_simd_8bpc_avx512(
            token,
            &tmp,
            tmp_offset,
            dst,
            stride,
            8,
            8,
            dir as usize,
            pri_strength,
            sec_strength,
            damping,
        );
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if let Some(token) = crate::src::cpu::summon_avx2() {
        cdef_filter_block_simd_8bpc(
            token,
            &tmp,
            tmp_offset,
            dst,
            stride,
            8,
            8,
            dir as usize,
            pri_strength,
            sec_strength,
            damping,
        );
        return;
    }

    cdef_filter_block_scalar_8bpc(
        &tmp,
        tmp_offset,
        dst,
        stride,
        8,
        8,
        dir as usize,
        pri_strength,
        sec_strength,
        damping,
    );
}

/// FFI wrapper for CDEF 8x8 8bpc
#[cfg(all(use_asm, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn cdef_filter_8x8_8bpc_avx2(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    left: *const [LeftPixelRow2px<DynPixel>; 8],
    _top_ptr: *const DynPixel,
    _bottom_ptr: *const DynPixel,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    _bitdepth_max: c_int,
    dst: *const FFISafe<PicOffset>,
    top: *const FFISafe<CdefTop>,
    bottom: *const FFISafe<CdefBottom>,
) {
    let dst = unsafe { *FFISafe::get(dst) };
    let left = unsafe { &*(left as *const [LeftPixelRow2px<u8>; 8]) };
    let top = unsafe { FFISafe::get(top) };
    let bottom = unsafe { FFISafe::get(bottom) };

    cdef_filter_8x8_8bpc_avx2_inner(
        dst,
        left,
        top,
        bottom,
        pri_strength,
        sec_strength,
        dir,
        damping,
        edges,
    );
}

/// CDEF filter 4x8 8bpc
#[cfg(target_arch = "x86_64")]
fn cdef_filter_4x8_8bpc_avx2_inner(
    dst: PicOffset,
    left: &[LeftPixelRow2px<u8>; 8],
    top: &CdefTop,
    bottom: &CdefBottom,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
) {
    use crate::include::common::bitdepth::BitDepth8;

    let mut tmp = [0u16; TMP_STRIDE * 12];
    padding_8bpc(&mut tmp, dst, left, top, bottom, 4, 8, edges);

    let tmp_offset = 2 * TMP_STRIDE + 2;
    let stride = dst.pixel_stride::<BitDepth8>();

    #[cfg(target_arch = "x86_64")]
    if let Some(token) = crate::src::cpu::summon_avx512() {
        cdef_filter_block_simd_8bpc_avx512(
            token,
            &tmp,
            tmp_offset,
            dst,
            stride,
            4,
            8,
            dir as usize,
            pri_strength,
            sec_strength,
            damping,
        );
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if let Some(token) = crate::src::cpu::summon_avx2() {
        cdef_filter_block_simd_8bpc(
            token,
            &tmp,
            tmp_offset,
            dst,
            stride,
            4,
            8,
            dir as usize,
            pri_strength,
            sec_strength,
            damping,
        );
        return;
    }

    cdef_filter_block_scalar_8bpc(
        &tmp,
        tmp_offset,
        dst,
        stride,
        4,
        8,
        dir as usize,
        pri_strength,
        sec_strength,
        damping,
    );
}

/// FFI wrapper for CDEF 4x8 8bpc
#[cfg(all(use_asm, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn cdef_filter_4x8_8bpc_avx2(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    left: *const [LeftPixelRow2px<DynPixel>; 8],
    _top_ptr: *const DynPixel,
    _bottom_ptr: *const DynPixel,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    _bitdepth_max: c_int,
    dst: *const FFISafe<PicOffset>,
    top: *const FFISafe<CdefTop>,
    bottom: *const FFISafe<CdefBottom>,
) {
    let dst = unsafe { *FFISafe::get(dst) };
    let left = unsafe { &*(left as *const [LeftPixelRow2px<u8>; 8]) };
    let top = unsafe { FFISafe::get(top) };
    let bottom = unsafe { FFISafe::get(bottom) };

    cdef_filter_4x8_8bpc_avx2_inner(
        dst,
        left,
        top,
        bottom,
        pri_strength,
        sec_strength,
        dir,
        damping,
        edges,
    );
}

/// CDEF filter 4x4 8bpc
#[cfg(target_arch = "x86_64")]
fn cdef_filter_4x4_8bpc_avx2_inner(
    dst: PicOffset,
    left: &[LeftPixelRow2px<u8>; 8],
    top: &CdefTop,
    bottom: &CdefBottom,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
) {
    use crate::include::common::bitdepth::BitDepth8;

    let mut tmp = [0u16; TMP_STRIDE * 8];
    padding_8bpc(&mut tmp, dst, left, top, bottom, 4, 4, edges);

    let tmp_offset = 2 * TMP_STRIDE + 2;
    let stride = dst.pixel_stride::<BitDepth8>();

    #[cfg(target_arch = "x86_64")]
    if let Some(token) = crate::src::cpu::summon_avx512() {
        cdef_filter_block_simd_8bpc_avx512(
            token,
            &tmp,
            tmp_offset,
            dst,
            stride,
            4,
            4,
            dir as usize,
            pri_strength,
            sec_strength,
            damping,
        );
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if let Some(token) = crate::src::cpu::summon_avx2() {
        cdef_filter_block_simd_8bpc(
            token,
            &tmp,
            tmp_offset,
            dst,
            stride,
            4,
            4,
            dir as usize,
            pri_strength,
            sec_strength,
            damping,
        );
        return;
    }

    cdef_filter_block_scalar_8bpc(
        &tmp,
        tmp_offset,
        dst,
        stride,
        4,
        4,
        dir as usize,
        pri_strength,
        sec_strength,
        damping,
    );
}

/// FFI wrapper for CDEF 4x4 8bpc
#[cfg(all(use_asm, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn cdef_filter_4x4_8bpc_avx2(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    left: *const [LeftPixelRow2px<DynPixel>; 8],
    _top_ptr: *const DynPixel,
    _bottom_ptr: *const DynPixel,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    _bitdepth_max: c_int,
    dst: *const FFISafe<PicOffset>,
    top: *const FFISafe<CdefTop>,
    bottom: *const FFISafe<CdefBottom>,
) {
    let dst = unsafe { *FFISafe::get(dst) };
    let left = unsafe { &*(left as *const [LeftPixelRow2px<u8>; 8]) };
    let top = unsafe { FFISafe::get(top) };
    let bottom = unsafe { FFISafe::get(bottom) };

    cdef_filter_4x4_8bpc_avx2_inner(
        dst,
        left,
        top,
        bottom,
        pri_strength,
        sec_strength,
        dir,
        damping,
        edges,
    );
}

/// CDEF direction finding for 8bpc
#[cfg(all(use_asm, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn cdef_find_dir_8bpc_avx2(
    _dst_ptr: *const DynPixel,
    _dst_stride: ptrdiff_t,
    variance: &mut c_uint,
    bitdepth_max: c_int,
    dst: *const FFISafe<PicOffset>,
) -> c_int {
    use crate::include::common::bitdepth::BitDepth8;

    let dst = unsafe { *FFISafe::get(dst) };
    let token = crate::src::cpu::summon_avx2().expect("AVX2 required");

    cdef_find_dir_simd_8bpc(token, dst, variance)
}

// ============================================================================
// 16BPC IMPLEMENTATIONS
// ============================================================================

/// Padding function for 16bpc
pub(super) fn padding_16bpc(
    tmp: &mut [u16],
    dst: PicOffset,
    left: &[LeftPixelRow2px<u16>; 8],
    top: &CdefTop,
    bottom: &CdefBottom,
    w: usize,
    h: usize,
    edges: CdefEdgeFlags,
    bitdepth_max: c_int,
) {
    use crate::include::common::bitdepth::BitDepth16;

    let _bd = BitDepth16::new(bitdepth_max as u16);
    // Fill with CDEF_VERY_LARGE: 0xC000 (49152 unsigned, -16384 signed).
    // Same value as 8bpc — works for all bit depths up to 14-bit.
    let very_large = 0xC000u16;
    tmp.fill(very_large);
    let mut tmp = tmp.flex_mut();

    let tmp_offset = 2 * TMP_STRIDE + 2;
    let need_left = edges.contains(CdefEdgeFlags::HAVE_LEFT);
    let need_right = edges.contains(CdefEdgeFlags::HAVE_RIGHT);

    // Single pass: copy source pixels + left/right edges per row.
    let slice_w = w + if need_right { 2 } else { 0 };
    // One borrow for the whole block; see `padding_8bpc`.
    dst.for_rows::<BitDepth16, _>(slice_w, h, |y, src| {
        let row_offset = tmp_offset + y * TMP_STRIDE;

        // Left edge (from separate left[] array)
        if need_left {
            tmp[row_offset - 2] = left[y][0];
            tmp[row_offset - 1] = left[y][1];
        }

        // Source pixels + right edge — exact-length subslices keep this a
        // straight vectorizable u16 copy.
        tmp[row_offset..row_offset + slice_w].copy_from_slice(&src[..slice_w]);
    });

    // Handle top edge (safe slice access via DisjointMut)
    if edges.contains(CdefEdgeFlags::HAVE_TOP) {
        let pixel_stride = dst.pixel_stride::<BitDepth16>();
        let have_left = edges.contains(CdefEdgeFlags::HAVE_LEFT);
        let left_ext = if have_left { 2usize } else { 0 };
        let x_end = if edges.contains(CdefEdgeFlags::HAVE_RIGHT) {
            w + 4
        } else {
            w + 2
        };
        let guard_len = x_end - 2 + left_ext;
        let guard_start = top.offset.wrapping_sub(left_ext);
        for dy in 0..2usize {
            let row_offset = tmp_offset - (2 - dy) * TMP_STRIDE;
            let guard_start = guard_start.wrapping_add_signed(dy as isize * pixel_stride);
            let slice = top.data.slice_as::<_, u16>((guard_start.., ..guard_len));
            tmp[row_offset - left_ext..row_offset - left_ext + guard_len]
                .copy_from_slice(&slice[..guard_len]);
        }
    }

    // Handle bottom edge (safe slice access via DisjointMut/PicOrBuf)
    if edges.contains(CdefEdgeFlags::HAVE_BOTTOM) {
        let pixel_stride = dst.pixel_stride::<BitDepth16>();
        let x_start = if edges.contains(CdefEdgeFlags::HAVE_LEFT) {
            0usize
        } else {
            2
        };
        let x_end = if edges.contains(CdefEdgeFlags::HAVE_RIGHT) {
            w + 4
        } else {
            w + 2
        };
        // Picture rows are one two-row borrow; line-buffer rows stay per-row.
        if let PicOrBuf::Pic(pic) = bottom.data {
            // Never guard the skipped left-padding columns.
            let first = WithOffset {
                data: pic,
                offset: bottom.offset.wrapping_sub(2).wrapping_add(x_start),
            };
            first.for_rows::<BitDepth16, _>(x_end - x_start, 2, |dy, row| {
                let row_offset = tmp_offset + (h + dy) * TMP_STRIDE;
                let n = x_end - x_start;
                tmp[row_offset + x_start - 2..row_offset + x_start - 2 + n]
                    .copy_from_slice(&row[..n]);
            });
        } else {
            let PicOrBuf::Buf(buf) = bottom.data else {
                unreachable!("picture rows handled above")
            };
            let n = x_end - x_start;
            let row_base = bottom.offset.wrapping_sub(2) + x_start;
            for dy in 0..2usize {
                let row_offset = tmp_offset + (h + dy) * TMP_STRIDE;
                let row_start = row_base.wrapping_add_signed(dy as isize * pixel_stride);
                let slice = buf.slice_as::<_, u16>((row_start.., ..n));
                tmp[row_offset + x_start - 2..row_offset + x_start - 2 + n]
                    .copy_from_slice(&slice[..n]);
            }
        }
    }
}

/// Vectorized CDEF filter for 16bpc — processes 8 pixels per row using SSE.
/// For w=4, processes 8 lanes but only stores the low 4 u16 values.
/// 16bpc pixels (0..4095) fit in i16; constrain results also fit in i16.
#[cfg(target_arch = "x86_64")]
#[arcane]
fn cdef_filter_block_simd_16bpc(
    t: Desktop64,
    tmp: &[u16],
    tmp_offset: usize,
    dst: PicOffset,
    _stride: isize,
    w: usize,
    h: usize,
    dir: usize,
    pri_strength: c_int,
    sec_strength: c_int,
    damping: c_int,
    bitdepth_max: c_int,
) {
    use super::pixel_access::{loadu_128, storeu_128};
    use crate::include::common::bitdepth::BitDepth16;

    let zero = _mm_setzero_si128();
    let bd_max = _mm_set1_epi16(bitdepth_max as i16);
    let bitdepth_min_8 = ((bitdepth_max + 1) as u32).ilog2() as c_int - 8;

    crate::include::dav1d::picture::with_cdef_guard_mut::<BitDepth16, _>(
        &dst,
        w,
        h,
        |bytes, offset, stride| {
            let p_u16: &mut [u16] = bytemuck::cast_slice_mut(&mut bytes[..]);

            if pri_strength != 0 {
                let pri_tap = 4 - (pri_strength >> bitdepth_min_8 & 1);
                let pri_shift = cmp::max(0, damping - pri_strength.ilog2() as c_int);
                let pri_thresh = _mm_set1_epi16(pri_strength as i16);
                let pri_shift_v = _mm_cvtsi32_si128(pri_shift);

                if sec_strength != 0 {
                    let sec_shift = damping - sec_strength.ilog2() as c_int;
                    let sec_thresh = _mm_set1_epi16(sec_strength as i16);
                    let sec_shift_v = _mm_cvtsi32_si128(sec_shift);

                    for y in 0..h {
                        let base = tmp_offset + y * TMP_STRIDE;
                        let px = loadu_128!(&tmp[base..base + 8], [u16; 8]);
                        let mut sum = zero;
                        let mut min_v = px;
                        let mut max_v = px;

                        let mut pri_tap_k = pri_tap;
                        for k in 0..2 {
                            let off = dav1d_cdef_directions[dir + 2][k] as isize;
                            let p0_i = (base as isize + off) as usize;
                            let p1_i = (base as isize - off) as usize;
                            let p0 = loadu_128!(&tmp[p0_i..p0_i + 8], [u16; 8]);
                            let p1 = loadu_128!(&tmp[p1_i..p1_i + 8], [u16; 8]);

                            let c0 =
                                constrain_128(t, _mm_sub_epi16(p0, px), pri_thresh, pri_shift_v);
                            let c1 =
                                constrain_128(t, _mm_sub_epi16(p1, px), pri_thresh, pri_shift_v);

                            let tap_v = _mm_set1_epi16(pri_tap_k as i16);
                            sum = _mm_add_epi16(sum, _mm_mullo_epi16(tap_v, _mm_add_epi16(c0, c1)));
                            pri_tap_k = pri_tap_k & 3 | 2;

                            // Use unsigned min to ignore boundary fill (0x8001 = large unsigned)
                            min_v = _mm_min_epu16(min_v, _mm_min_epu16(p0, p1));
                            // Use signed max to ignore boundary fill (0x8001 = -32767 signed)
                            max_v = _mm_max_epi16(max_v, _mm_max_epi16(p0, p1));

                            let off2 = dav1d_cdef_directions[dir + 4][k] as isize;
                            let off3 = dav1d_cdef_directions[dir + 0][k] as isize;
                            let s0_i = (base as isize + off2) as usize;
                            let s1_i = (base as isize - off2) as usize;
                            let s2_i = (base as isize + off3) as usize;
                            let s3_i = (base as isize - off3) as usize;
                            let s0 = loadu_128!(&tmp[s0_i..s0_i + 8], [u16; 8]);
                            let s1 = loadu_128!(&tmp[s1_i..s1_i + 8], [u16; 8]);
                            let s2 = loadu_128!(&tmp[s2_i..s2_i + 8], [u16; 8]);
                            let s3 = loadu_128!(&tmp[s3_i..s3_i + 8], [u16; 8]);

                            let sec_tap_k = (2 - k as i32) as i16;
                            let sec_tap_v = _mm_set1_epi16(sec_tap_k);
                            let ds0 =
                                constrain_128(t, _mm_sub_epi16(s0, px), sec_thresh, sec_shift_v);
                            let ds1 =
                                constrain_128(t, _mm_sub_epi16(s1, px), sec_thresh, sec_shift_v);
                            let ds2 =
                                constrain_128(t, _mm_sub_epi16(s2, px), sec_thresh, sec_shift_v);
                            let ds3 =
                                constrain_128(t, _mm_sub_epi16(s3, px), sec_thresh, sec_shift_v);

                            let sec_sum =
                                _mm_add_epi16(_mm_add_epi16(ds0, ds1), _mm_add_epi16(ds2, ds3));
                            sum = _mm_add_epi16(sum, _mm_mullo_epi16(sec_tap_v, sec_sum));

                            min_v = _mm_min_epu16(
                                min_v,
                                _mm_min_epu16(_mm_min_epu16(s0, s1), _mm_min_epu16(s2, s3)),
                            );
                            max_v = _mm_max_epi16(
                                max_v,
                                _mm_max_epi16(_mm_max_epi16(s0, s1), _mm_max_epi16(s2, s3)),
                            );
                        }

                        // Rounding: (sum - (sum < 0) + 8) >> 4
                        let neg_mask = _mm_cmpgt_epi16(zero, sum);
                        let adjusted = _mm_add_epi16(sum, neg_mask);
                        let adjusted = _mm_add_epi16(adjusted, _mm_set1_epi16(8));
                        let adjusted = _mm_srai_epi16::<4>(adjusted);
                        let result = _mm_add_epi16(px, adjusted);
                        let result = _mm_max_epi16(result, min_v);
                        let result = _mm_min_epi16(result, max_v);

                        let mut out = [0u16; 8];
                        storeu_128!(&mut out, result);
                        let row_off = (offset as isize + y as isize * stride) as usize / 2;
                        p_u16[row_off..row_off + w].copy_from_slice(&out[..w]);
                    }
                } else {
                    // Primary only
                    for y in 0..h {
                        let base = tmp_offset + y * TMP_STRIDE;
                        let px = loadu_128!(&tmp[base..base + 8], [u16; 8]);
                        let mut sum = zero;

                        let mut pri_tap_k = pri_tap;
                        for k in 0..2 {
                            let off = dav1d_cdef_directions[dir + 2][k] as isize;
                            let p0_i = (base as isize + off) as usize;
                            let p1_i = (base as isize - off) as usize;
                            let p0 = loadu_128!(&tmp[p0_i..p0_i + 8], [u16; 8]);
                            let p1 = loadu_128!(&tmp[p1_i..p1_i + 8], [u16; 8]);

                            let c0 =
                                constrain_128(t, _mm_sub_epi16(p0, px), pri_thresh, pri_shift_v);
                            let c1 =
                                constrain_128(t, _mm_sub_epi16(p1, px), pri_thresh, pri_shift_v);

                            let tap_v = _mm_set1_epi16(pri_tap_k as i16);
                            sum = _mm_add_epi16(sum, _mm_mullo_epi16(tap_v, _mm_add_epi16(c0, c1)));
                            pri_tap_k = pri_tap_k & 3 | 2;
                        }

                        let neg_mask = _mm_cmpgt_epi16(zero, sum);
                        let adjusted = _mm_add_epi16(sum, neg_mask);
                        let adjusted = _mm_add_epi16(adjusted, _mm_set1_epi16(8));
                        let adjusted = _mm_srai_epi16::<4>(adjusted);
                        let result = _mm_add_epi16(px, adjusted);
                        // Clamp to [0, bitdepth_max]
                        let result = _mm_max_epi16(result, zero);
                        let result = _mm_min_epi16(result, bd_max);

                        let mut out = [0u16; 8];
                        storeu_128!(&mut out, result);
                        let row_off = (offset as isize + y as isize * stride) as usize / 2;
                        p_u16[row_off..row_off + w].copy_from_slice(&out[..w]);
                    }
                }
            } else {
                // Secondary only
                let sec_shift = damping - sec_strength.ilog2() as c_int;
                let sec_thresh = _mm_set1_epi16(sec_strength as i16);
                let sec_shift_v = _mm_cvtsi32_si128(sec_shift);

                for y in 0..h {
                    let base = tmp_offset + y * TMP_STRIDE;
                    let px = loadu_128!(&tmp[base..base + 8], [u16; 8]);
                    let mut sum = zero;

                    for k in 0..2 {
                        let off2 = dav1d_cdef_directions[dir + 4][k] as isize;
                        let off3 = dav1d_cdef_directions[dir + 0][k] as isize;
                        let s0_i = (base as isize + off2) as usize;
                        let s1_i = (base as isize - off2) as usize;
                        let s2_i = (base as isize + off3) as usize;
                        let s3_i = (base as isize - off3) as usize;
                        let s0 = loadu_128!(&tmp[s0_i..s0_i + 8], [u16; 8]);
                        let s1 = loadu_128!(&tmp[s1_i..s1_i + 8], [u16; 8]);
                        let s2 = loadu_128!(&tmp[s2_i..s2_i + 8], [u16; 8]);
                        let s3 = loadu_128!(&tmp[s3_i..s3_i + 8], [u16; 8]);

                        let sec_tap_k = (2 - k as i32) as i16;
                        let sec_tap_v = _mm_set1_epi16(sec_tap_k);
                        let ds0 = constrain_128(t, _mm_sub_epi16(s0, px), sec_thresh, sec_shift_v);
                        let ds1 = constrain_128(t, _mm_sub_epi16(s1, px), sec_thresh, sec_shift_v);
                        let ds2 = constrain_128(t, _mm_sub_epi16(s2, px), sec_thresh, sec_shift_v);
                        let ds3 = constrain_128(t, _mm_sub_epi16(s3, px), sec_thresh, sec_shift_v);

                        let sec_sum =
                            _mm_add_epi16(_mm_add_epi16(ds0, ds1), _mm_add_epi16(ds2, ds3));
                        sum = _mm_add_epi16(sum, _mm_mullo_epi16(sec_tap_v, sec_sum));
                    }

                    let neg_mask = _mm_cmpgt_epi16(zero, sum);
                    let adjusted = _mm_add_epi16(sum, neg_mask);
                    let adjusted = _mm_add_epi16(adjusted, _mm_set1_epi16(8));
                    let adjusted = _mm_srai_epi16::<4>(adjusted);
                    let result = _mm_add_epi16(px, adjusted);
                    // Clamp to [0, bitdepth_max]
                    let result = _mm_max_epi16(result, zero);
                    let result = _mm_min_epi16(result, bd_max);

                    let mut out = [0u16; 8];
                    storeu_128!(&mut out, result);
                    let row_off = (offset as isize + y as isize * stride) as usize / 2;
                    p_u16[row_off..row_off + w].copy_from_slice(&out[..w]);
                }
            }
        },
    ); // with_cdef_guard_mut
}

/// Scalar CDEF filter fallback for 16bpc.
pub(super) fn cdef_filter_block_scalar_16bpc(
    tmp: &[u16],
    tmp_offset: usize,
    dst: PicOffset,
    _stride: isize,
    w: usize,
    h: usize,
    dir: usize,
    pri_strength: c_int,
    sec_strength: c_int,
    damping: c_int,
    bitdepth_max: c_int,
) {
    use crate::include::common::bitdepth::BitDepth16;

    let bitdepth_min_8 = ((bitdepth_max + 1) as u32).ilog2() as c_int - 8;

    let tmp = tmp.flex();

    crate::include::dav1d::picture::with_cdef_guard_mut::<BitDepth16, _>(
        &dst,
        w,
        h,
        |bytes, offset, stride| {
            let p_u16: &mut [u16] = bytemuck::cast_slice_mut(&mut bytes[..]);
            let mut p = p_u16.flex_mut();

            if pri_strength != 0 {
                let pri_tap = 4 - (pri_strength >> bitdepth_min_8 & 1);
                let pri_shift = cmp::max(0, damping - pri_strength.ilog2() as c_int);

                if sec_strength != 0 {
                    let sec_shift = damping - sec_strength.ilog2() as c_int;

                    for y in 0..h {
                        let row_base = (tmp_offset + y * TMP_STRIDE) as isize;
                        let row_off = (offset as isize + y as isize * stride) as usize / 2;

                        for x in 0..w {
                            let px = p[row_off + x] as i32;
                            let mut sum = 0i32;
                            let mut max = px;
                            let mut min = px;
                            let base = row_base + x as isize;

                            let mut pri_tap_k = pri_tap;
                            for k in 0..2 {
                                let off1 = dav1d_cdef_directions[dir + 2][k] as isize;
                                // Sign-extend: fill 0xC000u16 → -16384i16 → -16384i32
                                let p0 = tmp[(base + off1) as usize] as i16 as i32;
                                let p1 = tmp[(base - off1) as usize] as i16 as i32;

                                sum +=
                                    pri_tap_k * constrain_scalar(p0 - px, pri_strength, pri_shift);
                                sum +=
                                    pri_tap_k * constrain_scalar(p1 - px, pri_strength, pri_shift);

                                pri_tap_k = pri_tap_k & 3 | 2;

                                // Unsigned min: fill (-16384 as u32 = very large) not selected
                                min = cmp::min(cmp::min(p0 as u32, p1 as u32), min as u32) as i32;
                                // Signed max: fill (-16384) not selected
                                max = cmp::max(cmp::max(p0, p1), max);

                                let off2 = dav1d_cdef_directions[dir + 4][k] as isize;
                                let off3 = dav1d_cdef_directions[dir + 0][k] as isize;
                                let s0 = tmp[(base + off2) as usize] as i16 as i32;
                                let s1 = tmp[(base - off2) as usize] as i16 as i32;
                                let s2 = tmp[(base + off3) as usize] as i16 as i32;
                                let s3 = tmp[(base - off3) as usize] as i16 as i32;

                                let sec_tap = 2 - k as i32;
                                sum += sec_tap * constrain_scalar(s0 - px, sec_strength, sec_shift);
                                sum += sec_tap * constrain_scalar(s1 - px, sec_strength, sec_shift);
                                sum += sec_tap * constrain_scalar(s2 - px, sec_strength, sec_shift);
                                sum += sec_tap * constrain_scalar(s3 - px, sec_strength, sec_shift);

                                min = cmp::min(
                                    cmp::min(
                                        cmp::min(s0 as u32, s1 as u32),
                                        cmp::min(s2 as u32, s3 as u32),
                                    ),
                                    min as u32,
                                ) as i32;
                                max = cmp::max(cmp::max(cmp::max(cmp::max(s0, s1), s2), s3), max);
                            }

                            p[row_off + x] =
                                iclip(px + (sum - (sum < 0) as i32 + 8 >> 4), min, max) as u16;
                        }
                    }
                } else {
                    for y in 0..h {
                        let row_base = (tmp_offset + y * TMP_STRIDE) as isize;
                        let row_off = (offset as isize + y as isize * stride) as usize / 2;

                        for x in 0..w {
                            let px = p[row_off + x] as i32;
                            let mut sum = 0i32;
                            let base = row_base + x as isize;

                            let mut pri_tap_k = pri_tap;
                            for k in 0..2 {
                                let off = dav1d_cdef_directions[dir + 2][k] as isize;
                                let p0 = tmp[(base + off) as usize] as i32;
                                let p1 = tmp[(base - off) as usize] as i32;

                                sum +=
                                    pri_tap_k * constrain_scalar(p0 - px, pri_strength, pri_shift);
                                sum +=
                                    pri_tap_k * constrain_scalar(p1 - px, pri_strength, pri_shift);

                                pri_tap_k = pri_tap_k & 3 | 2;
                            }

                            let result = px + (sum - (sum < 0) as i32 + 8 >> 4);
                            p[row_off + x] = iclip(result, 0, bitdepth_max) as u16;
                        }
                    }
                }
            } else {
                let sec_shift = damping - sec_strength.ilog2() as c_int;

                for y in 0..h {
                    let row_base = (tmp_offset + y * TMP_STRIDE) as isize;
                    let row_off = (offset as isize + y as isize * stride) as usize / 2;

                    for x in 0..w {
                        let px = p[row_off + x] as i32;
                        let mut sum = 0i32;
                        let base = row_base + x as isize;

                        for k in 0..2 {
                            let off1 = dav1d_cdef_directions[dir + 4][k] as isize;
                            let off2 = dav1d_cdef_directions[dir + 0][k] as isize;
                            let s0 = tmp[(base + off1) as usize] as i32;
                            let s1 = tmp[(base - off1) as usize] as i32;
                            let s2 = tmp[(base + off2) as usize] as i32;
                            let s3 = tmp[(base - off2) as usize] as i32;

                            let sec_tap = 2 - k as i32;
                            sum += sec_tap * constrain_scalar(s0 - px, sec_strength, sec_shift);
                            sum += sec_tap * constrain_scalar(s1 - px, sec_strength, sec_shift);
                            sum += sec_tap * constrain_scalar(s2 - px, sec_strength, sec_shift);
                            sum += sec_tap * constrain_scalar(s3 - px, sec_strength, sec_shift);
                        }

                        let result = px + (sum - (sum < 0) as i32 + 8 >> 4);
                        p[row_off + x] = iclip(result, 0, bitdepth_max) as u16;
                    }
                }
            }
        },
    ); // with_cdef_guard_mut
}

/// CDEF filter for 16bpc 8x8 block
#[cfg(target_arch = "x86_64")]
fn cdef_filter_8x8_16bpc_avx2_inner(
    dst: PicOffset,
    left: &[LeftPixelRow2px<u16>; 8],
    top: &CdefTop,
    bottom: &CdefBottom,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    bitdepth_max: c_int,
) {
    use crate::include::common::bitdepth::BitDepth16;

    let mut tmp = [0u16; TMP_STRIDE * 12];
    padding_16bpc(&mut tmp, dst, left, top, bottom, 8, 8, edges, bitdepth_max);

    let tmp_offset = 2 * TMP_STRIDE + 2;
    let stride = dst.pixel_stride::<BitDepth16>();

    #[cfg(target_arch = "x86_64")]
    if let Some(token) = crate::src::cpu::summon_avx2() {
        cdef_filter_block_simd_16bpc(
            token,
            &tmp,
            tmp_offset,
            dst,
            stride,
            8,
            8,
            dir as usize,
            pri_strength,
            sec_strength,
            damping,
            bitdepth_max,
        );
        return;
    }

    cdef_filter_block_scalar_16bpc(
        &tmp,
        tmp_offset,
        dst,
        stride,
        8,
        8,
        dir as usize,
        pri_strength,
        sec_strength,
        damping,
        bitdepth_max,
    );
}

/// CDEF filter for 16bpc 4x8 block
#[cfg(target_arch = "x86_64")]
fn cdef_filter_4x8_16bpc_avx2_inner(
    dst: PicOffset,
    left: &[LeftPixelRow2px<u16>; 8],
    top: &CdefTop,
    bottom: &CdefBottom,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    bitdepth_max: c_int,
) {
    use crate::include::common::bitdepth::BitDepth16;

    let mut tmp = [0u16; TMP_STRIDE * 12];
    padding_16bpc(&mut tmp, dst, left, top, bottom, 4, 8, edges, bitdepth_max);

    let tmp_offset = 2 * TMP_STRIDE + 2;
    let stride = dst.pixel_stride::<BitDepth16>();

    #[cfg(target_arch = "x86_64")]
    if let Some(token) = crate::src::cpu::summon_avx2() {
        cdef_filter_block_simd_16bpc(
            token,
            &tmp,
            tmp_offset,
            dst,
            stride,
            4,
            8,
            dir as usize,
            pri_strength,
            sec_strength,
            damping,
            bitdepth_max,
        );
        return;
    }

    cdef_filter_block_scalar_16bpc(
        &tmp,
        tmp_offset,
        dst,
        stride,
        4,
        8,
        dir as usize,
        pri_strength,
        sec_strength,
        damping,
        bitdepth_max,
    );
}

/// CDEF filter for 16bpc 4x4 block
#[cfg(target_arch = "x86_64")]
fn cdef_filter_4x4_16bpc_avx2_inner(
    dst: PicOffset,
    left: &[LeftPixelRow2px<u16>; 8],
    top: &CdefTop,
    bottom: &CdefBottom,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    bitdepth_max: c_int,
) {
    use crate::include::common::bitdepth::BitDepth16;

    let mut tmp = [0u16; TMP_STRIDE * 8];
    padding_16bpc(&mut tmp, dst, left, top, bottom, 4, 4, edges, bitdepth_max);

    let tmp_offset = 2 * TMP_STRIDE + 2;
    let stride = dst.pixel_stride::<BitDepth16>();

    #[cfg(target_arch = "x86_64")]
    if let Some(token) = crate::src::cpu::summon_avx2() {
        cdef_filter_block_simd_16bpc(
            token,
            &tmp,
            tmp_offset,
            dst,
            stride,
            4,
            4,
            dir as usize,
            pri_strength,
            sec_strength,
            damping,
            bitdepth_max,
        );
        return;
    }

    cdef_filter_block_scalar_16bpc(
        &tmp,
        tmp_offset,
        dst,
        stride,
        4,
        4,
        dir as usize,
        pri_strength,
        sec_strength,
        damping,
        bitdepth_max,
    );
}

/// FFI wrapper for CDEF filter 8x8 16bpc
#[cfg(all(use_asm, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn cdef_filter_8x8_16bpc_avx2(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    left: *const [LeftPixelRow2px<DynPixel>; 8],
    _top_ptr: *const DynPixel,
    _bottom_ptr: *const DynPixel,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    bitdepth_max: c_int,
    dst: *const FFISafe<PicOffset>,
    top: *const FFISafe<CdefTop>,
    bottom: *const FFISafe<CdefBottom>,
) {
    let dst = unsafe { *FFISafe::get(dst) };
    let left = unsafe { &*(left as *const [LeftPixelRow2px<u16>; 8]) };
    let top = unsafe { FFISafe::get(top) };
    let bottom = unsafe { FFISafe::get(bottom) };

    cdef_filter_8x8_16bpc_avx2_inner(
        dst,
        left,
        top,
        bottom,
        pri_strength,
        sec_strength,
        dir,
        damping,
        edges,
        bitdepth_max,
    );
}

/// FFI wrapper for CDEF filter 4x8 16bpc
#[cfg(all(use_asm, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn cdef_filter_4x8_16bpc_avx2(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    left: *const [LeftPixelRow2px<DynPixel>; 8],
    _top_ptr: *const DynPixel,
    _bottom_ptr: *const DynPixel,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    bitdepth_max: c_int,
    dst: *const FFISafe<PicOffset>,
    top: *const FFISafe<CdefTop>,
    bottom: *const FFISafe<CdefBottom>,
) {
    let dst = unsafe { *FFISafe::get(dst) };
    let left = unsafe { &*(left as *const [LeftPixelRow2px<u16>; 8]) };
    let top = unsafe { FFISafe::get(top) };
    let bottom = unsafe { FFISafe::get(bottom) };

    cdef_filter_4x8_16bpc_avx2_inner(
        dst,
        left,
        top,
        bottom,
        pri_strength,
        sec_strength,
        dir,
        damping,
        edges,
        bitdepth_max,
    );
}

/// FFI wrapper for CDEF filter 4x4 16bpc
#[cfg(all(use_asm, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn cdef_filter_4x4_16bpc_avx2(
    _dst_ptr: *mut DynPixel,
    _stride: ptrdiff_t,
    left: *const [LeftPixelRow2px<DynPixel>; 8],
    _top_ptr: *const DynPixel,
    _bottom_ptr: *const DynPixel,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    bitdepth_max: c_int,
    dst: *const FFISafe<PicOffset>,
    top: *const FFISafe<CdefTop>,
    bottom: *const FFISafe<CdefBottom>,
) {
    let dst = unsafe { *FFISafe::get(dst) };
    let left = unsafe { &*(left as *const [LeftPixelRow2px<u16>; 8]) };
    let top = unsafe { FFISafe::get(top) };
    let bottom = unsafe { FFISafe::get(bottom) };

    cdef_filter_4x4_16bpc_avx2_inner(
        dst,
        left,
        top,
        bottom,
        pri_strength,
        sec_strength,
        dir,
        damping,
        edges,
        bitdepth_max,
    );
}

/// FFI wrapper for cdef_find_dir 16bpc
#[cfg(all(use_asm, target_arch = "x86_64"))]
#[archmage::rite(v3)]
pub unsafe extern "C" fn cdef_find_dir_16bpc_v3(
    _dst_ptr: *const DynPixel,
    _dst_stride: ptrdiff_t,
    variance: &mut c_uint,
    bitdepth_max: c_int,
    dst: *const FFISafe<PicOffset>,
) -> c_int {
    #[deny(unsafe_op_in_unsafe_fn)]
    let token = archmage::X64V3Token::from_context();

    use crate::include::common::bitdepth::BitDepth16;

    let dst = unsafe { *FFISafe::get(dst) };
    let bd = BitDepth16::new(bitdepth_max as u16);

    cdef_find_dir_simd_16bpc(token, dst, variance, bd.bitdepth() as u8)
}

// ============================================================================
// SAFE DISPATCH WRAPPERS
// ============================================================================
// These functions wrap the unsafe extern "C" SIMD functions behind a safe API.
// They take safe Rust types, handle pointer conversion internally, and return
// a bool/Option indicating whether SIMD was used.

/// Safe dispatch for cdef_filter. Returns true if SIMD was used.
#[cfg(target_arch = "x86_64")]
pub fn cdef_filter_dispatch<BD: BitDepth>(
    variant: usize,
    dst: PicOffset,
    left: &[LeftPixelRow2px<BD::Pixel>; 8],
    top: CdefTop,
    bottom: CdefBottom,
    pri_strength: c_int,
    sec_strength: c_int,
    dir: c_int,
    damping: c_int,
    edges: CdefEdgeFlags,
    bd: BD,
) -> bool {
    use crate::include::common::bitdepth::BPC;

    let Some(_token) = crate::src::cpu::summon_avx2() else {
        return false;
    };

    // Left pointer cast is safe because LeftPixelRow2px<BD::Pixel> has same layout for u8/u16.
    match (BD::BPC, variant) {
        (BPC::BPC8, 0) => {
            let left: &[LeftPixelRow2px<u8>; 8] =
                crate::src::safe_simd::pixel_access::reinterpret_ref(left)
                    .expect("BD::Pixel layout matches u8");
            cdef_filter_8x8_8bpc_avx2_inner(
                dst,
                left,
                &top,
                &bottom,
                pri_strength,
                sec_strength,
                dir,
                damping,
                edges,
            );
        }
        (BPC::BPC8, 1) => {
            let left: &[LeftPixelRow2px<u8>; 8] =
                crate::src::safe_simd::pixel_access::reinterpret_ref(left)
                    .expect("BD::Pixel layout matches u8");
            cdef_filter_4x8_8bpc_avx2_inner(
                dst,
                left,
                &top,
                &bottom,
                pri_strength,
                sec_strength,
                dir,
                damping,
                edges,
            );
        }
        (BPC::BPC8, _) => {
            let left: &[LeftPixelRow2px<u8>; 8] =
                crate::src::safe_simd::pixel_access::reinterpret_ref(left)
                    .expect("BD::Pixel layout matches u8");
            cdef_filter_4x4_8bpc_avx2_inner(
                dst,
                left,
                &top,
                &bottom,
                pri_strength,
                sec_strength,
                dir,
                damping,
                edges,
            );
        }
        (BPC::BPC16, 0) => {
            let left: &[LeftPixelRow2px<u16>; 8] =
                crate::src::safe_simd::pixel_access::reinterpret_ref(left)
                    .expect("BD::Pixel layout matches u16");
            cdef_filter_8x8_16bpc_avx2_inner(
                dst,
                left,
                &top,
                &bottom,
                pri_strength,
                sec_strength,
                dir,
                damping,
                edges,
                bd.into_c(),
            );
        }
        (BPC::BPC16, 1) => {
            let left: &[LeftPixelRow2px<u16>; 8] =
                crate::src::safe_simd::pixel_access::reinterpret_ref(left)
                    .expect("BD::Pixel layout matches u16");
            cdef_filter_4x8_16bpc_avx2_inner(
                dst,
                left,
                &top,
                &bottom,
                pri_strength,
                sec_strength,
                dir,
                damping,
                edges,
                bd.into_c(),
            );
        }
        (BPC::BPC16, _) => {
            let left: &[LeftPixelRow2px<u16>; 8] =
                crate::src::safe_simd::pixel_access::reinterpret_ref(left)
                    .expect("BD::Pixel layout matches u16");
            cdef_filter_4x4_16bpc_avx2_inner(
                dst,
                left,
                &top,
                &bottom,
                pri_strength,
                sec_strength,
                dir,
                damping,
                edges,
                bd.into_c(),
            );
        }
    }
    true
}

/// Safe dispatch for cdef_find_dir. Returns Some(dir) if SIMD was used.
#[cfg(target_arch = "x86_64")]
pub fn cdef_dir_dispatch<BD: BitDepth>(
    dst: PicOffset,
    variance: &mut c_uint,
    bd: BD,
) -> Option<c_int> {
    use crate::include::common::bitdepth::BPC;

    let token = crate::src::cpu::summon_avx2()?;

    match BD::BPC {
        BPC::BPC8 => Some(cdef_find_dir_simd_8bpc(token, dst, variance)),
        BPC::BPC16 => Some(cdef_find_dir_simd_16bpc(
            token,
            dst,
            variance,
            bd.bitdepth() as u8,
        )),
    }
}

// ============================================================================
// STRIP-STAGED 8BPC AVX2 CDEF KERNELS (Track 1)
// ============================================================================

#[cfg(all(
    target_arch = "x86_64",
    feature = "bitdepth_8",
    not(use_asm),
    not(feature = "__simd_test")
))]
pub(crate) mod strip_avx2 {
    use super::*;

    /// Precompute signed strip-stride directional offsets for `dav1d_cdef_directions`.
    /// Matches `src/tables.rs::dav1d_cdef_directions` (which hardcodes stride 12).
    #[inline]
    pub(crate) fn cdef_strip_directions(strip_stride: usize) -> [[isize; 2]; 12] {
        let s = strip_stride as isize;
        [
            [s, 2 * s],
            [s, 2 * s - 1],
            [-s + 1, -2 * s + 2],
            [1, -s + 2],
            [1, 2],
            [1, s + 2],
            [s + 1, 2 * s + 2],
            [s, 2 * s + 1],
            [s, 2 * s],
            [s, 2 * s - 1],
            [-s + 1, -2 * s + 2],
            [1, -s + 2],
        ]
    }

    #[arcane]
    pub(crate) fn cdef_find_dir_strip_avx2_8bpc(
        token: Desktop64,
        strip: &[u16],
        base: usize,
        strip_stride: usize,
        variance: &mut c_uint,
    ) -> c_int {
        let sub128 = _mm256_set1_epi16(128);
        let r01 = _mm256_sub_epi16(
            load2rows_strip_u16(token, strip, base, strip_stride, 0),
            sub128,
        );
        let r23 = _mm256_sub_epi16(
            load2rows_strip_u16(token, strip, base + 2 * strip_stride, strip_stride, 0),
            sub128,
        );
        let r45 = _mm256_sub_epi16(
            load2rows_strip_u16(token, strip, base + 4 * strip_stride, strip_stride, 0),
            sub128,
        );
        let r67 = _mm256_sub_epi16(
            load2rows_strip_u16(token, strip, base + 6 * strip_stride, strip_stride, 0),
            sub128,
        );
        cdef_find_dir_regs_avx2_8bpc(token, r01, r23, r45, r67, variance)
    }

    /// Load 2 consecutive rows of 8 `u16` values from `strip` into a `__m256i`
    /// (low 128-bit lane = row `y`, high 128-bit lane = row `y+1`).
    #[rite]
    fn load2rows_strip_u16(
        _t: Desktop64,
        strip: &[u16],
        base: usize,
        strip_stride: usize,
        off: isize,
    ) -> __m256i {
        use super::super::pixel_access::loadu_128;
        let i0 = (base as isize + off) as usize;
        let i1 = i0 + strip_stride;
        let lo = loadu_128!(&strip[i0..i0 + 8], [u16; 8]);
        let hi = loadu_128!(&strip[i1..i1 + 8], [u16; 8]);
        _mm256_set_m128i(hi, lo)
    }

    #[rite]
    fn store2rows_strip_u8(
        _t: Desktop64,
        result_i16: __m256i,
        zero: __m256i,
        out: &mut [u8],
        row0: usize,
        out_stride: usize,
        w: usize,
    ) {
        let packed = _mm256_packus_epi16(result_i16, zero);
        let lo = _mm256_castsi256_si128(packed);
        let hi = _mm256_extracti128_si256::<1>(packed);
        let row1 = row0 + out_stride;
        if w == 8 {
            let b0 = (_mm_cvtsi128_si64(lo) as u64).to_le_bytes();
            let b1 = (_mm_cvtsi128_si64(hi) as u64).to_le_bytes();
            out[row0..row0 + 8].copy_from_slice(&b0);
            out[row1..row1 + 8].copy_from_slice(&b1);
        } else {
            let b0 = (_mm_cvtsi128_si32(lo) as u32).to_le_bytes();
            let b1 = (_mm_cvtsi128_si32(hi) as u32).to_le_bytes();
            out[row0..row0 + 4].copy_from_slice(&b0);
            out[row1..row1 + 4].copy_from_slice(&b1);
        }
    }

    /// Monomorphized 256-bit AVX2 CDEF filter body (2 rows/iter) reading from a
    /// staged `u16` strip into a plain `&mut [u8]` output strip.
    #[rite]
    #[allow(clippy::too_many_arguments)]
    fn cdef_filter_strip_avx2_inner<const HAS_PRI: bool, const HAS_SEC: bool>(
        t: Desktop64,
        strip: &[u16],
        base_offset: usize,
        strip_stride: usize,
        dirs: &[[isize; 2]; 12],
        out: &mut [u8],
        out_base: usize,
        out_stride: usize,
        w: usize,
        h: usize,
        dir: usize,
        pri_strength: c_int,
        sec_strength: c_int,
        damping: c_int,
    ) {
        let zero = _mm256_setzero_si256();
        let eight = _mm256_set1_epi16(8);
        let pri_tap = 4 - (pri_strength & 1);
        let pri_thresh = _mm256_set1_epi16(pri_strength as i16);
        let pri_shift_v = if HAS_PRI {
            _mm_cvtsi32_si128(cmp::max(0, damping - pri_strength.ilog2() as c_int))
        } else {
            _mm_setzero_si128()
        };
        let sec_thresh = _mm256_set1_epi16(sec_strength as i16);
        let sec_shift_v = if HAS_SEC {
            _mm_cvtsi32_si128(cmp::max(0, damping - sec_strength.ilog2() as c_int))
        } else {
            _mm_setzero_si128()
        };

        let mut y = 0usize;
        while y < h {
            let base = base_offset + y * strip_stride;
            let px = load2rows_strip_u16(t, strip, base, strip_stride, 0);
            let mut sum = zero;
            let mut min_v = px;
            let mut max_v = px;

            let mut pri_tap_k = pri_tap;
            for k in 0..2 {
                if HAS_PRI {
                    let off = dirs[dir + 2][k];
                    let p0 = load2rows_strip_u16(t, strip, base, strip_stride, off);
                    let p1 = load2rows_strip_u16(t, strip, base, strip_stride, -off);

                    let c0 = constrain_avx2(t, _mm256_sub_epi16(p0, px), pri_thresh, pri_shift_v);
                    let c1 = constrain_avx2(t, _mm256_sub_epi16(p1, px), pri_thresh, pri_shift_v);

                    let tap_v = _mm256_set1_epi16(pri_tap_k as i16);
                    sum =
                        _mm256_add_epi16(sum, _mm256_mullo_epi16(tap_v, _mm256_add_epi16(c0, c1)));
                    pri_tap_k = pri_tap_k & 3 | 2;

                    if HAS_SEC {
                        min_v = _mm256_min_epu16(min_v, _mm256_min_epu16(p0, p1));
                        max_v = _mm256_max_epi16(max_v, _mm256_max_epi16(p0, p1));
                    }
                }
                if HAS_SEC {
                    let off2 = dirs[dir + 4][k];
                    let off3 = dirs[dir + 0][k];
                    let s0 = load2rows_strip_u16(t, strip, base, strip_stride, off2);
                    let s1 = load2rows_strip_u16(t, strip, base, strip_stride, -off2);
                    let s2 = load2rows_strip_u16(t, strip, base, strip_stride, off3);
                    let s3 = load2rows_strip_u16(t, strip, base, strip_stride, -off3);

                    let sec_tap_v = _mm256_set1_epi16((2 - k as i32) as i16);
                    let ds0 = constrain_avx2(t, _mm256_sub_epi16(s0, px), sec_thresh, sec_shift_v);
                    let ds1 = constrain_avx2(t, _mm256_sub_epi16(s1, px), sec_thresh, sec_shift_v);
                    let ds2 = constrain_avx2(t, _mm256_sub_epi16(s2, px), sec_thresh, sec_shift_v);
                    let ds3 = constrain_avx2(t, _mm256_sub_epi16(s3, px), sec_thresh, sec_shift_v);

                    let sec_sum =
                        _mm256_add_epi16(_mm256_add_epi16(ds0, ds1), _mm256_add_epi16(ds2, ds3));
                    sum = _mm256_add_epi16(sum, _mm256_mullo_epi16(sec_tap_v, sec_sum));

                    if HAS_PRI {
                        min_v = _mm256_min_epu16(
                            min_v,
                            _mm256_min_epu16(_mm256_min_epu16(s0, s1), _mm256_min_epu16(s2, s3)),
                        );
                        max_v = _mm256_max_epi16(
                            max_v,
                            _mm256_max_epi16(_mm256_max_epi16(s0, s1), _mm256_max_epi16(s2, s3)),
                        );
                    }
                }
            }

            let neg_mask = _mm256_cmpgt_epi16(zero, sum);
            let adjusted =
                _mm256_srai_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(sum, neg_mask), eight));
            let mut result = _mm256_add_epi16(px, adjusted);
            if HAS_PRI && HAS_SEC {
                result = _mm256_min_epi16(_mm256_max_epi16(result, min_v), max_v);
            }
            store2rows_strip_u8(
                t,
                result,
                zero,
                out,
                out_base + y * out_stride,
                out_stride,
                w,
            );
            y += 2;
        }
    }

    /// 256-bit AVX2 CDEF filter reading from a staged `u16` strip (2 rows/iter)
    /// and writing into a plain `&mut [u8]` output strip.
    #[arcane]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cdef_filter_strip_avx2_8bpc(
        t: Desktop64,
        strip: &[u16],
        base_offset: usize,
        strip_stride: usize,
        dirs: &[[isize; 2]; 12],
        out: &mut [u8],
        out_base: usize,
        out_stride: usize,
        w: usize,
        h: usize,
        dir: usize,
        pri_strength: c_int,
        sec_strength: c_int,
        damping: c_int,
    ) {
        match (pri_strength != 0, sec_strength != 0) {
            (true, true) => cdef_filter_strip_avx2_inner::<true, true>(
                t,
                strip,
                base_offset,
                strip_stride,
                dirs,
                out,
                out_base,
                out_stride,
                w,
                h,
                dir,
                pri_strength,
                sec_strength,
                damping,
            ),
            (true, false) => cdef_filter_strip_avx2_inner::<true, false>(
                t,
                strip,
                base_offset,
                strip_stride,
                dirs,
                out,
                out_base,
                out_stride,
                w,
                h,
                dir,
                pri_strength,
                sec_strength,
                damping,
            ),
            (false, true) => cdef_filter_strip_avx2_inner::<false, true>(
                t,
                strip,
                base_offset,
                strip_stride,
                dirs,
                out,
                out_base,
                out_stride,
                w,
                h,
                dir,
                pri_strength,
                sec_strength,
                damping,
            ),
            (false, false) => {
                debug_assert!(
                    false,
                    "cdef_filter_strip_avx2_8bpc requires pri_strength != 0 || sec_strength != 0"
                );
            }
        }
    }

    #[cfg(test)]
    #[test]
    fn cdef_strip_avx2_matches_scalar_oracle() {
        use crate::include::common::bitdepth::BitDepth8;
        use crate::include::dav1d::picture::Rav1dPictureDataComponent;

        let _tok_lock = archmage::testing::lock_token_testing();
        let Some(token) = crate::src::cpu::summon_avx2() else {
            return;
        };
        const VERY_LARGE: u16 = 0xC000;
        let strip_stride = 24usize;
        let dirs = cdef_strip_directions(strip_stride);

        let mut patch = [0u8; 12 * 16];
        let mut seed = 0x9E37_79B9u32;
        for px in &mut patch {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *px = (seed >> 24) as u8;
        }

        for (w, h) in [(8usize, 8usize), (4, 8), (4, 4)] {
            for edge_bits in 0u8..16 {
                let have_left = edge_bits & 1 != 0;
                let have_right = edge_bits & 2 != 0;
                let have_top = edge_bits & 4 != 0;
                let have_bot = edge_bits & 8 != 0;

                let mut strip = vec![VERY_LARGE; (h + 4) * strip_stride];
                for sy in 0..h + 4 {
                    let in_y = (sy >= 2 && sy < h + 2)
                        || (sy < 2 && have_top)
                        || (sy >= h + 2 && have_bot);
                    if !in_y {
                        continue;
                    }
                    for sx in 0..w + 4 {
                        let in_x = (sx >= 2 && sx < w + 2)
                            || (sx < 2 && have_left)
                            || (sx >= w + 2 && have_right);
                        if in_x {
                            strip[sy * strip_stride + sx] = patch[sy * 16 + sx] as u16;
                        }
                    }
                }

                let base_off = 2 * strip_stride + 2;

                // Check direction search on 8x8 against crate's scalar oracle.
                if w == 8 && h == 8 && edge_bits == 0 {
                    let mut var_avx2 = 0u32;
                    let dir_avx2 = cdef_find_dir_strip_avx2_8bpc(
                        token,
                        &strip,
                        base_off,
                        strip_stride,
                        &mut var_avx2,
                    );
                    let mut blk =
                        crate::src::align::Aligned::<crate::src::align::A64, _>::new([0u8; 64]);
                    for y in 0..8 {
                        for x in 0..8 {
                            blk[y * 8 + x] = strip[base_off + y * strip_stride + x] as u8;
                        }
                    }
                    let comp = Rav1dPictureDataComponent::wrap_buf::<BitDepth8>(&mut *blk, 8);
                    let mut var_ref = 0u32;
                    let dir_ref = cdef_find_dir_scalar::<BitDepth8>(
                        comp.with_offset::<BitDepth8>(),
                        &mut var_ref,
                        BitDepth8::from_c(255),
                    );
                    assert_eq!(dir_avx2, dir_ref);
                    assert_eq!(var_avx2, var_ref);
                }

                for &(pri, sec, damping) in
                    &[(15, 4, 6), (12, 0, 5), (0, 2, 4), (1, 1, 3), (9, 4, 6)]
                {
                    for dir in 0..8usize {
                        let mut out_avx2 = vec![0xAAu8; h * 8];
                        cdef_filter_strip_avx2_8bpc(
                            token,
                            &strip,
                            base_off,
                            strip_stride,
                            &dirs,
                            &mut out_avx2,
                            0,
                            8,
                            w,
                            h,
                            dir,
                            pri,
                            sec,
                            damping,
                        );

                        let pri_tap = 4 - (pri & 1);
                        let pri_shift = if pri != 0 {
                            cmp::max(0, damping - pri.ilog2() as c_int)
                        } else {
                            0
                        };
                        let sec_shift = if sec != 0 {
                            cmp::max(0, damping - sec.ilog2() as c_int)
                        } else {
                            0
                        };
                        for y in 0..h {
                            for x in 0..w {
                                let base = (base_off + y * strip_stride + x) as isize;
                                let px = strip[base as usize] as i32;
                                let mut sum = 0i32;
                                let mut min_v = px;
                                let mut max_v = px;
                                let mut pt = pri_tap;
                                for k in 0..2 {
                                    if pri != 0 {
                                        let off = dirs[dir + 2][k];
                                        let p0 = strip[(base + off) as usize] as i16 as i32;
                                        let p1 = strip[(base - off) as usize] as i16 as i32;
                                        sum += pt * constrain_scalar(p0 - px, pri, pri_shift);
                                        sum += pt * constrain_scalar(p1 - px, pri, pri_shift);
                                        pt = pt & 3 | 2;
                                        if sec != 0 {
                                            min_v = cmp::min(
                                                cmp::min(p0 as u32, p1 as u32),
                                                min_v as u32,
                                            )
                                                as i32;
                                            max_v = cmp::max(cmp::max(p0, p1), max_v);
                                        }
                                    }
                                    if sec != 0 {
                                        let off2 = dirs[dir + 4][k];
                                        let off3 = dirs[dir][k];
                                        let s0 = strip[(base + off2) as usize] as i16 as i32;
                                        let s1 = strip[(base - off2) as usize] as i16 as i32;
                                        let s2 = strip[(base + off3) as usize] as i16 as i32;
                                        let s3 = strip[(base - off3) as usize] as i16 as i32;
                                        let st = 2 - k as i32;
                                        sum += st * constrain_scalar(s0 - px, sec, sec_shift);
                                        sum += st * constrain_scalar(s1 - px, sec, sec_shift);
                                        sum += st * constrain_scalar(s2 - px, sec, sec_shift);
                                        sum += st * constrain_scalar(s3 - px, sec, sec_shift);
                                        if pri != 0 {
                                            min_v = cmp::min(
                                                cmp::min(
                                                    cmp::min(s0 as u32, s1 as u32),
                                                    cmp::min(s2 as u32, s3 as u32),
                                                ),
                                                min_v as u32,
                                            )
                                                as i32;
                                            max_v = cmp::max(
                                                cmp::max(cmp::max(s0, s1), cmp::max(s2, s3)),
                                                max_v,
                                            );
                                        }
                                    }
                                }
                                let val = px + ((sum - (sum < 0) as i32 + 8) >> 4);
                                let expected = if pri != 0 && sec != 0 {
                                    iclip(val, min_v, max_v) as u8
                                } else {
                                    val.clamp(0, 255) as u8
                                };
                                assert_eq!(
                                    out_avx2[y * 8 + x],
                                    expected,
                                    "mismatch at w={w} h={h} edges={edge_bits:#x} pri={pri} sec={sec} dir={dir} ({x},{y})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// PADDING PARITY TESTS
// ============================================================================

/// Byte-exact parity between the current padding implementations and the
/// pre-change versions (kept verbatim below as `padding_8bpc_ref` /
/// `padding_16bpc_ref`), over the whole input domain: every edge-flag
/// combination, both CDEF block shapes, picture- and line-buffer bottom rows,
/// positive and negative picture strides, and — for the line buffers — both
/// a declared row stride (the one-record rectangle path in `index_rect_as`)
/// and none (the per-row fallback).
///
/// `dst`/`bottom`-Pic fixtures are built with `from_parts` so the stride can
/// be negative — `wrap_buf` only produces non-negative strides.
#[cfg(all(test, not(use_c_ffi)))]
mod padding_parity_tests {
    use super::*;
    use crate::include::common::bitdepth::BitDepth8;
    use crate::include::common::bitdepth::BitDepth16;
    use crate::include::dav1d::picture::Rav1dPictureDataComponent;
    use crate::include::dav1d::picture::Rav1dPictureDataComponentInner;
    use crate::src::disjoint_mut::dm_new;
    use crate::src::safe_simd::aligned_plane;
    use crate::src::strided::WithStride;

    const TMP_LEN: usize = TMP_STRIDE * TMP_STRIDE;

    /// Deterministic byte pattern; the seed keeps failures reproducible.
    fn bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u8
            })
            .collect()
    }

    /// A `DisjointMut` line buffer of `rows` rows pitched at `stride_b` bytes,
    /// optionally with the row-stride hint that arms the rectangle records.
    fn line_buf(
        rows: usize,
        stride_b: usize,
        declared: bool,
        seed: u64,
    ) -> DisjointMut<AlignedVec64<u8>> {
        let mut buf = dm_new(aligned_plane(&bytes(rows * stride_b, seed)));
        if declared {
            buf.declare_row_stride(stride_b);
        }
        buf
    }

    /// A picture component over `plane` (u8 bytes; for 16bpc these are the LE
    /// bytes of the u16 pixels) with `stride_bytes` bytes per row — negative
    /// strides lay rows out bottom-up in memory.
    fn pic_component(plane: &[u8], stride_bytes: isize) -> Rav1dPictureDataComponent {
        Rav1dPictureDataComponent::from_parts(
            Rav1dPictureDataComponentInner::from_slice_copy(plane),
            stride_bytes,
        )
    }

    // ---------------------------------------------------------------------
    // Reference implementations: the pre-change code, verbatim.
    // ---------------------------------------------------------------------

    fn padding_8bpc_ref(
        tmp: &mut [u16],
        dst: PicOffset,
        left: &[LeftPixelRow2px<u8>; 8],
        top: &CdefTop,
        bottom: &CdefBottom,
        w: usize,
        h: usize,
        edges: CdefEdgeFlags,
    ) {
        use crate::include::common::bitdepth::BitDepth8;

        let stride = dst.pixel_stride::<BitDepth8>();

        let very_large = 0xC000u16;
        tmp.fill(very_large);
        let mut tmp = tmp.flex_mut();

        let tmp_offset = 2 * TMP_STRIDE + 2;
        let need_left = edges.contains(CdefEdgeFlags::HAVE_LEFT);
        let need_right = edges.contains(CdefEdgeFlags::HAVE_RIGHT);

        let slice_w = w + if need_right { 2 } else { 0 };
        dst.for_rows::<BitDepth8, _>(slice_w, h, |y, src| {
            let row_offset = tmp_offset + y * TMP_STRIDE;

            if need_left {
                tmp[row_offset - 2] = left[y][0] as u16;
                tmp[row_offset - 1] = left[y][1] as u16;
            }

            for x in 0..slice_w {
                tmp[row_offset + x] = src[x] as u16;
            }
        });

        if edges.contains(CdefEdgeFlags::HAVE_TOP) {
            let have_left = edges.contains(CdefEdgeFlags::HAVE_LEFT);
            let left_ext = if have_left { 2usize } else { 0 };
            let x_end = if edges.contains(CdefEdgeFlags::HAVE_RIGHT) {
                w + 4
            } else {
                w + 2
            };
            let guard_len = x_end - 2 + left_ext;
            for dy in 0..2usize {
                let row_offset = tmp_offset - (2 - dy) * TMP_STRIDE;
                let guard_start = top
                    .offset
                    .wrapping_sub(left_ext)
                    .wrapping_add_signed(dy as isize * stride);
                let slice = top.data.slice_as::<_, u8>((guard_start.., ..guard_len));
                for i in 0..guard_len {
                    tmp[row_offset + i - left_ext] = slice[i] as u16;
                }
            }
        }

        if edges.contains(CdefEdgeFlags::HAVE_BOTTOM) {
            let x_start = if edges.contains(CdefEdgeFlags::HAVE_LEFT) {
                0usize
            } else {
                2
            };
            let x_end = if edges.contains(CdefEdgeFlags::HAVE_RIGHT) {
                w + 4
            } else {
                w + 2
            };
            if let PicOrBuf::Pic(pic) = bottom.data {
                let first = WithOffset {
                    data: pic,
                    offset: bottom.offset.wrapping_sub(2).wrapping_add(x_start),
                };
                first.for_rows::<BitDepth8, _>(x_end - x_start, 2, |dy, row| {
                    let row_offset = tmp_offset + (h + dy) * TMP_STRIDE;
                    for x in x_start..x_end {
                        tmp[row_offset + x - 2] = row[x - x_start] as u16;
                    }
                });
            } else {
                for dy in 0..2usize {
                    let row_offset = tmp_offset + (h + dy) * TMP_STRIDE;
                    let bottom_row = WithOffset {
                        data: bottom.data,
                        offset: bottom
                            .offset
                            .wrapping_sub(2)
                            .wrapping_add_signed(dy as isize * stride),
                    };
                    let PicOrBuf::Buf(buf) = bottom_row.data else {
                        unreachable!("picture rows handled above")
                    };
                    let slice =
                        buf.slice_as::<_, u8>((bottom_row.offset + x_start.., ..x_end - x_start));
                    for x in x_start..x_end {
                        tmp[row_offset + x - 2] = slice[x - x_start] as u16;
                    }
                }
            }
        }
    }

    fn padding_16bpc_ref(
        tmp: &mut [u16],
        dst: PicOffset,
        left: &[LeftPixelRow2px<u16>; 8],
        top: &CdefTop,
        bottom: &CdefBottom,
        w: usize,
        h: usize,
        edges: CdefEdgeFlags,
        bitdepth_max: c_int,
    ) {
        use crate::include::common::bitdepth::BitDepth16;

        let _bd = BitDepth16::new(bitdepth_max as u16);
        let very_large = 0xC000u16;
        tmp.fill(very_large);
        let mut tmp = tmp.flex_mut();

        let tmp_offset = 2 * TMP_STRIDE + 2;
        let need_left = edges.contains(CdefEdgeFlags::HAVE_LEFT);
        let need_right = edges.contains(CdefEdgeFlags::HAVE_RIGHT);

        let slice_w = w + if need_right { 2 } else { 0 };
        dst.for_rows::<BitDepth16, _>(slice_w, h, |y, src| {
            let row_offset = tmp_offset + y * TMP_STRIDE;

            if need_left {
                tmp[row_offset - 2] = left[y][0];
                tmp[row_offset - 1] = left[y][1];
            }

            for x in 0..slice_w {
                tmp[row_offset + x] = src[x];
            }
        });

        if edges.contains(CdefEdgeFlags::HAVE_TOP) {
            let pixel_stride = dst.pixel_stride::<BitDepth16>();
            let have_left = edges.contains(CdefEdgeFlags::HAVE_LEFT);
            let left_ext = if have_left { 2usize } else { 0 };
            let x_end = if edges.contains(CdefEdgeFlags::HAVE_RIGHT) {
                w + 4
            } else {
                w + 2
            };
            let guard_len = x_end - 2 + left_ext;
            for dy in 0..2usize {
                let row_offset = tmp_offset - (2 - dy) * TMP_STRIDE;
                let guard_start = top
                    .offset
                    .wrapping_sub(left_ext)
                    .wrapping_add_signed(dy as isize * pixel_stride);
                let slice = top.data.slice_as::<_, u16>((guard_start.., ..guard_len));
                for i in 0..guard_len {
                    tmp[row_offset + i - left_ext] = slice[i];
                }
            }
        }

        if edges.contains(CdefEdgeFlags::HAVE_BOTTOM) {
            let pixel_stride = dst.pixel_stride::<BitDepth16>();
            let x_start = if edges.contains(CdefEdgeFlags::HAVE_LEFT) {
                0usize
            } else {
                2
            };
            let x_end = if edges.contains(CdefEdgeFlags::HAVE_RIGHT) {
                w + 4
            } else {
                w + 2
            };
            if let PicOrBuf::Pic(pic) = bottom.data {
                let first = WithOffset {
                    data: pic,
                    offset: bottom.offset.wrapping_sub(2).wrapping_add(x_start),
                };
                first.for_rows::<BitDepth16, _>(x_end - x_start, 2, |dy, row| {
                    let row_offset = tmp_offset + (h + dy) * TMP_STRIDE;
                    for x in x_start..x_end {
                        tmp[row_offset + x - 2] = row[x - x_start];
                    }
                });
            } else {
                for dy in 0..2usize {
                    let row_offset = tmp_offset + (h + dy) * TMP_STRIDE;
                    let bottom_row = WithOffset {
                        data: bottom.data,
                        offset: bottom
                            .offset
                            .wrapping_sub(2)
                            .wrapping_add_signed(dy as isize * pixel_stride),
                    };
                    let PicOrBuf::Buf(buf) = bottom_row.data else {
                        unreachable!("picture rows handled above")
                    };
                    let slice =
                        buf.slice_as::<_, u16>((bottom_row.offset + x_start.., ..x_end - x_start));
                    for x in x_start..x_end {
                        tmp[row_offset + x - 2] = slice[x - x_start];
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------------
    // Domain sweep
    // ---------------------------------------------------------------------

    /// Picture rows the fixtures reserve for `dst` + `bottom`-Pic reads.
    const PIC_ROWS: usize = 16;
    /// Line-buffer rows.
    const LINE_ROWS: usize = 8;

    /// Element offset of the block's first row in the destination plane.
    fn dst_offset(pxstride: usize, stride: isize) -> usize {
        if stride >= 0 {
            // Reads run down-address: block rows 4..4+h.
            4 * pxstride + 8
        } else {
            // Bottom-up: pixel_offset is the last memory row; the block's
            // rows step to lower addresses, so start high.
            (PIC_ROWS - 2) * pxstride + 8
        }
    }

    /// Element offset such that `offset + dy*stride` for `dy` in {0,1} stays
    /// inside a `rows`-deep buffer pitched at `stride` elements — picks row
    /// `anchor` for positive strides and `anchor` for negative strides (row
    /// `anchor - 1` is then the second row read).
    fn row_pair_offset(anchor_row: usize, pxstride: usize, stride: isize, col: usize) -> usize {
        let _ = stride; // anchor choice already encodes the sign
        anchor_row * pxstride + col
    }

    /// `index_rect_as` must actually take the rectangle path on a declared
    /// buffer and decline on an undeclared one — otherwise the parity sweep
    /// would only ever exercise the per-row fallback.
    #[test]
    fn rect_guard_arms_with_declared_stride() {
        let mut declared = line_buf(LINE_ROWS, 32, true, 7);
        let mut undeclared = line_buf(LINE_ROWS, 32, false, 7);
        #[cfg(not(use_untracked))]
        {
            assert!(declared.index_rect_as::<u8>(8, 12, 2, 32).is_some());
            assert!(undeclared.index_rect_as::<u8>(8, 12, 2, 32).is_none());
        }
        #[cfg(use_untracked)]
        {
            // No tracker exists to require a declared stride; valid rectangle
            // geometry and element bounds are still checked.
            assert!(declared.index_rect_as::<u8>(8, 12, 2, 32).is_some());
            assert!(undeclared.index_rect_as::<u8>(8, 12, 2, 32).is_some());
        }
        let _ = (&mut declared, &mut undeclared);
    }

    #[test]
    fn padding_8bpc_full_domain_parity() {
        const SB: usize = 32; // stride bytes == u8 elements
        let mut case = 0usize;
        for bits in 0..16u32 {
            let edges = CdefEdgeFlags::from_bits_retain(bits);
            for (w, h) in [(4usize, 4usize), (8, 8), (4, 8), (8, 4)] {
                for neg in [false, true] {
                    for bot_buf in [false, true] {
                        for declared in [false, true] {
                            case += 1;
                            let stride: isize = if neg { -(SB as isize) } else { SB as isize };
                            // dst + Pic-bottom component.
                            let plane = bytes(PIC_ROWS * SB, 0x8b5a_0001 ^ case as u64);
                            let comp = pic_component(&plane, stride);
                            let dst = WithOffset {
                                data: &comp,
                                offset: dst_offset(SB, stride),
                            };
                            // Line buffer: top rows and, optionally, the
                            // bottom two rows.
                            let lb = line_buf(LINE_ROWS, SB, declared, 0x1a2b_0002 ^ case as u64);
                            // Neighbouring tile bytes in the inter-row gap
                            // must remain writable during both edge copies.
                            let _top_gap = lb.index_mut(2 * SB + 24);
                            let _bottom_gap = lb.index_mut(4 * SB + 24);
                            let top = CdefTop {
                                data: &lb,
                                offset: row_pair_offset(if neg { 5 } else { 2 }, SB, stride, 8),
                            };
                            let bottom = CdefBottom {
                                data: if bot_buf {
                                    PicOrBuf::Buf(WithStride { buf: &lb, stride })
                                } else {
                                    PicOrBuf::Pic(&comp)
                                },
                                offset: if bot_buf {
                                    row_pair_offset(if neg { 5 } else { 4 }, SB, stride, 8)
                                } else {
                                    // One element past two pixels before the
                                    // row below the block.
                                    let base = dst.offset as isize + h as isize * stride;
                                    (base + 2) as usize
                                },
                            };
                            let left: &[[u8; 2]; 8] = &[[case as u8, !case as u8]; 8];
                            let (mut tmp_new, mut tmp_ref) = ([0u16; TMP_LEN], [0u16; TMP_LEN]);
                            padding_8bpc(&mut tmp_new, dst, left, &top, &bottom, w, h, edges);
                            padding_8bpc_ref(&mut tmp_ref, dst, left, &top, &bottom, w, h, edges);
                            assert_eq!(
                                tmp_new,
                                tmp_ref,
                                "padding_8bpc diverged: edges={bits:#05b} w={w} h={h} \
                                 neg={neg} bottom={} declared={declared}",
                                if bot_buf { "buf" } else { "pic" },
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn padding_16bpc_full_domain_parity() {
        const SB: usize = 64; // stride bytes == 32 u16 elements
        const PXSTRIDE: usize = SB / 2;
        let mut case = 0usize;
        for bits in 0..16u32 {
            let edges = CdefEdgeFlags::from_bits_retain(bits);
            for (w, h) in [(4usize, 4usize), (8, 8), (4, 8), (8, 4)] {
                for neg in [false, true] {
                    for bot_buf in [false, true] {
                        for declared in [false, true] {
                            case += 1;
                            let stride: isize = if neg { -(SB as isize) } else { SB as isize };
                            // u16 pixels stored as their byte patterns.
                            let plane = bytes(PIC_ROWS * SB, 0x16b0_0003 ^ case as u64);
                            let comp = pic_component(&plane, stride);
                            let dst = WithOffset {
                                data: &comp,
                                offset: dst_offset(PXSTRIDE, stride / 2),
                            };
                            let lb = line_buf(LINE_ROWS, SB, declared, 0x3c4d_0004 ^ case as u64);
                            let _top_gap = lb.index_mut(2 * SB + 24 * 2);
                            let _bottom_gap = lb.index_mut(4 * SB + 24 * 2);
                            let top = CdefTop {
                                data: &lb,
                                offset: row_pair_offset(
                                    if neg { 5 } else { 2 },
                                    PXSTRIDE,
                                    stride / 2,
                                    8,
                                ),
                            };
                            let bottom = CdefBottom {
                                data: if bot_buf {
                                    PicOrBuf::Buf(WithStride {
                                        buf: &lb,
                                        stride: stride / 2,
                                    })
                                } else {
                                    PicOrBuf::Pic(&comp)
                                },
                                offset: if bot_buf {
                                    row_pair_offset(
                                        if neg { 5 } else { 4 },
                                        PXSTRIDE,
                                        stride / 2,
                                        8,
                                    )
                                } else {
                                    let base = dst.offset as isize + h as isize * (stride / 2);
                                    (base + 2) as usize
                                },
                            };
                            let left: &[[u16; 2]; 8] =
                                &[[case as u16 & 0x3ff, (case as u16) << 2 & 0x3ff]; 8];
                            let (mut tmp_new, mut tmp_ref) = ([0u16; TMP_LEN], [0u16; TMP_LEN]);
                            padding_16bpc(
                                &mut tmp_new,
                                dst,
                                left,
                                &top,
                                &bottom,
                                w,
                                h,
                                edges,
                                1023,
                            );
                            padding_16bpc_ref(
                                &mut tmp_ref,
                                dst,
                                left,
                                &top,
                                &bottom,
                                w,
                                h,
                                edges,
                                1023,
                            );
                            assert_eq!(
                                tmp_new,
                                tmp_ref,
                                "padding_16bpc diverged: edges={bits:#05b} w={w} h={h} \
                                 neg={neg} bottom={} declared={declared}",
                                if bot_buf { "buf" } else { "pic" },
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64", not(use_c_ffi)))]
#[path = "cdef_direction_cost_tests.rs"]
mod direction_cost_tests;
