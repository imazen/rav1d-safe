//! Allocation-free geometry normalization and exact 2-D rectangle footprint math.
//!
//! Shared by both `DisjointMut` pointer projection (`lib.rs`) and the sharded
//! borrow tracker (`tracker_shard.rs`) so registration coordinates and derived
//! slice bounds are computed by one single audited implementation.
//!
//! Pure safe `no_std` code with zero allocations. Directly verified by Kani
//! (`#[cfg(kani)]`) and mirrored in `proofs/verus/` for unbounded SMT proofs.

/// Normalized ascending rectangle geometry in `V` element units.
///
/// Invariants guaranteed by [`normalize_rect`]:
/// - `seg >= 1`, `rows >= 1`, `astride >= seg`
/// - `end_asc == lo_asc + (rows - 1) * astride + seg` (no overflow)
/// - `end_asc <= buf_len_v`
/// - Every logical row `r in 0..rows` at signed offset `lo + r * stride`
///   lies strictly inside `[lo_asc, end_asc)` and rows are pairwise disjoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RectFootprint {
    pub lo_asc: usize,
    pub end_asc: usize,
    pub astride: usize,
    pub seg: usize,
    pub rows: usize,
}

/// Exact element-size ratio `size_of::<V>() / size_of::<T::Target>()`.
///
/// Returns `None` if `target_size == 0` or `elem_size` is not an exact whole
/// multiple of `target_size`.
#[inline(always)]
pub(crate) const fn rect_unit_checked(elem_size: usize, target_size: usize) -> Option<usize> {
    if target_size == 0 || elem_size % target_size != 0 {
        return None;
    }
    Some(elem_size / target_size)
}

/// Normalize a signed-stride 2-D rectangle into an ascending [`RectFootprint`]
/// in `V` element units.
///
/// Returns `None` (refusal) on ZST, empty rectangle, overlapping rows
/// (`|stride| < seg`, including `stride == 0`), arithmetic overflow, or any
/// row running past `buf_len_target` buffer elements.
#[inline]
pub(crate) fn normalize_rect<V, B>(
    lo: usize,
    seg: usize,
    rows: usize,
    stride: isize,
    buf_len_target: usize,
) -> Option<RectFootprint> {
    let elem_size = core::mem::size_of::<V>();
    let target_size = core::mem::size_of::<B>();
    if elem_size == 0 || seg == 0 || rows == 0 {
        return None;
    }
    let astride = stride.unsigned_abs();
    if astride < seg {
        return None;
    }
    let lo_asc = if stride >= 0 {
        lo
    } else {
        lo.checked_sub((rows - 1).checked_mul(astride)?)?
    };
    let span = (rows - 1).checked_mul(astride)?.checked_add(seg)?;
    let end_asc = lo_asc.checked_add(span)?;
    let len_v = buf_len_target.checked_mul(target_size)? / elem_size;
    if end_asc > len_v {
        return None;
    }
    Some(RectFootprint {
        lo_asc,
        end_asc,
        astride,
        seg,
        rows,
    })
}

/// Scale a validated `V`-unit [`RectFootprint`] into the tracker's `T::Target`
/// element coordinate system: `(lo_t, seg_t, rows, astride_t)`.
#[inline]
pub(crate) fn rect_to_tracker_coords(
    fp: RectFootprint,
    unit: usize,
) -> Option<(usize, usize, usize, usize)> {
    Some((
        fp.lo_asc.checked_mul(unit)?,
        fp.seg.checked_mul(unit)?,
        fp.rows,
        fp.astride.checked_mul(unit)?,
    ))
}

/// Compute the ascending hull `[h0, h1)` of a rectangle with `1 <= seg <= s`
/// and `rows >= 1`.
#[inline]
pub(crate) fn rect_hull(
    lo_asc: usize,
    seg: usize,
    rows: usize,
    s: usize,
) -> Option<(usize, usize)> {
    if seg == 0 || rows == 0 || s < seg {
        return None;
    }
    let span = (rows - 1).checked_mul(s)?.checked_add(seg)?;
    let h1 = lo_asc.checked_add(span)?;
    Some((lo_asc, h1))
}

/// `(rows, seg)` of the rectangle whose hull is `[h0, h1)` on stride `s`.
///
/// **Exact, and the inverse of the encoding.** A rectangle stores
/// `h1 - h0 = (rows - 1) * s + seg` with `1 <= seg <= s`, so
/// `h1 - h0 - 1 = (rows - 1) * s + (seg - 1)` with `0 <= seg - 1 < s`: the
/// division recovers `rows - 1` uniquely, and `seg` follows.
///
/// When `s == 0` (a stale leaked record after resize dropped the stride hint),
/// the record degrades conservatively to its full hull `(1, h1 - h0)`.
#[inline(always)]
pub(crate) fn rect_decode(h0: usize, h1: usize, s: usize) -> (usize, usize) {
    debug_assert!(h1 > h0);
    let span = h1 - h0;
    if s == 0 {
        return (1, span);
    }
    let rows = (span - 1) / s + 1;
    (rows, span - (rows - 1) * s)
}

/// The first row segment of the rectangle hulled by `[h0, h1)` on stride `s`
/// that intersects `[a, b)`, or `None` when the rectangle and the interval are
/// genuinely disjoint.
///
/// Inter-row gaps are excluded when `s > 0`, so a probe touching only gaps
/// returns `None`. When `s == 0`, the stale hull `[h0, h1)` is used directly.
#[cold]
#[inline(never)]
pub(crate) fn rect_hit_range(
    h0: usize,
    h1: usize,
    s: usize,
    a: usize,
    b: usize,
) -> Option<(usize, usize)> {
    if a >= b {
        return None;
    }
    if s == 0 {
        return if a < h1 && h0 < b {
            Some((h0, h1))
        } else {
            None
        };
    }
    let (rows, seg) = rect_decode(h0, h1, s);
    let lo = if a > h0 { a } else { h0 };
    let hi = if b < h1 { b } else { h1 };
    if lo >= hi {
        return None;
    }
    let mut r = (lo - h0) / s;
    while r < rows {
        let rs = h0 + r * s;
        if rs >= hi {
            break;
        }
        if lo < rs + seg {
            return Some((rs, rs + seg));
        }
        r += 1;
    }
    None
}

/// Exact point-membership specification for a rectangle `[lo_asc, seg, rows, s)`.
#[cfg(kani)]
#[inline]
pub(crate) fn rect_contains_point(
    lo_asc: usize,
    seg: usize,
    rows: usize,
    s: usize,
    x: usize,
) -> bool {
    if x < lo_asc || s == 0 || seg == 0 || rows == 0 {
        return false;
    }
    let rel = x - lo_asc;
    let r = rel / s;
    let col = rel % s;
    r < rows && col < seg
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// `rect_decode` is the exact inverse of `rect_hull` for valid
    /// `(lo_asc, seg, rows, s)` without overflow.
    ///
    /// Bounded stride for fast CBMC SAT solving; unbounded 64-bit `usize`
    /// proof lives in `proofs/verus/footprint_proof.rs`.
    #[kani::proof]
    fn kani_rect_decode_is_exact_inverse() {
        let lo_asc: usize = kani::any();
        let seg: usize = kani::any();
        let rows: usize = kani::any();
        let s: usize = kani::any();
        kani::assume(seg >= 1 && rows >= 1 && rows <= 16);
        kani::assume(s >= seg && s <= 512);
        kani::assume(lo_asc <= 65536);
        // All inputs in this domain fit in `usize` without overflow, so `rect_hull` must succeed.
        let (h0, h1) = rect_hull(lo_asc, seg, rows, s).unwrap();
        assert_eq!(h0, lo_asc);
        assert_eq!(h1, lo_asc + (rows - 1) * s + seg);
        let (d_rows, d_seg) = rect_decode(h0, h1, s);
        assert_eq!(d_rows, rows);
        assert_eq!(d_seg, seg);
    }

    /// Stale zero-stride records degrade cleanly to their full hull without
    /// panicking or dividing by zero, and empty/inverted queries return `None`.
    #[kani::proof]
    fn kani_rect_decode_zero_stride_is_hull() {
        let h0: usize = kani::any();
        let h1: usize = kani::any();
        let a: usize = kani::any();
        let b: usize = kani::any();
        kani::assume(h1 > h0);
        assert_eq!(rect_decode(h0, h1, 0), (1, h1 - h0));
        let hit = rect_hit_range(h0, h1, 0, a, b);
        let expected = if a < b && a < h1 && h0 < b {
            Some((h0, h1))
        } else {
            None
        };
        assert_eq!(hit, expected);
    }

    fn check_normalize_for<V, B>(expected_unit: usize) {
        let elem_size = core::mem::size_of::<V>();
        let target_size = core::mem::size_of::<B>();
        let lo: usize = kani::any();
        let seg: usize = kani::any();
        let rows: usize = kani::any();
        let stride: isize = kani::any();
        let buf_len_target: usize = kani::any();
        // Bounded for fast CBMC SAT solving (still covers 0/1/multi-row, 0/exact/over
        // seg, negative/zero/positive stride, underflow, exact-end, and overflow-by-1);
        // the unbounded full-64-bit proof lives in `proofs/verus/footprint_proof.rs`.
        kani::assume(rows <= 16 && seg <= 64);
        kani::assume(lo <= 1024 && buf_len_target <= 2048);
        kani::assume((-256..=256).contains(&stride));

        // Independent widened specification over exact inputs (all intermediates
        // are bounded well below 2^20, so `u64` cannot overflow here).
        let astride_spec: u64 = stride.unsigned_abs() as u64;
        let len_v_spec: u64 = ((buf_len_target as u64) * (target_size as u64)) / (elem_size as u64);
        let span_rows_spec: u64 = if rows >= 1 {
            ((rows - 1) as u64) * astride_spec
        } else {
            0
        };
        let lo_asc_spec: Option<u64> = if stride >= 0 {
            Some(lo as u64)
        } else {
            (lo as u64).checked_sub(span_rows_spec)
        };
        let expected_valid = seg >= 1
            && rows >= 1
            && astride_spec >= seg as u64
            && match lo_asc_spec {
                Some(la) => la + span_rows_spec + (seg as u64) <= len_v_spec,
                None => false,
            };

        let res = normalize_rect::<V, B>(lo, seg, rows, stride, buf_len_target);
        assert_eq!(res.is_some(), expected_valid);

        if let Some(fp) = res {
            let la = lo_asc_spec.unwrap() as usize;
            let ea = (lo_asc_spec.unwrap() + span_rows_spec + (seg as u64)) as usize;
            assert_eq!(fp.lo_asc, la);
            assert_eq!(fp.end_asc, ea);
            assert_eq!(fp.seg, seg);
            assert_eq!(fp.rows, rows);
            assert_eq!(fp.astride, astride_spec as usize);

            // Check exact row mapping for arbitrary logical row `r` (including negative stride reversal).
            let r: usize = kani::any();
            kani::assume(r < rows);
            let logical_row_start = if stride >= 0 {
                lo + r * fp.astride
            } else {
                lo - r * fp.astride
            };
            let asc_idx = if stride >= 0 { r } else { rows - 1 - r };
            let asc_row_start = fp.lo_asc + asc_idx * fp.astride;
            assert_eq!(logical_row_start, asc_row_start);
            assert!(logical_row_start >= fp.lo_asc);
            assert!(logical_row_start + fp.seg <= fp.end_asc);

            // Exact tracker coordinate scaling: must succeed in this domain and scale EVERY field by `expected_unit`.
            let unit = rect_unit_checked(elem_size, target_size).unwrap();
            assert_eq!(unit, expected_unit);
            let (lo_t, seg_t, r_t, s_t) = rect_to_tracker_coords(fp, unit).unwrap();
            assert_eq!(lo_t, fp.lo_asc * expected_unit);
            assert_eq!(seg_t, fp.seg * expected_unit);
            assert_eq!(r_t, fp.rows);
            assert_eq!(s_t, fp.astride * expected_unit);
            let (h0_t, end_t) = rect_hull(lo_t, seg_t, r_t, s_t).unwrap();
            assert_eq!(h0_t, lo_t);
            assert_eq!(end_t, fp.end_asc * expected_unit);
            assert!(end_t <= buf_len_target);
        }
    }

    /// Signed-stride normalization (`normalize_rect`) for native `u8` elements (`unit == 1`).
    #[kani::proof]
    fn kani_normalize_rect_u8() {
        check_normalize_for::<u8, u8>(1);
    }

    /// Signed-stride normalization (`normalize_rect`) for native `u16` elements (`unit == 1`).
    #[kani::proof]
    fn kani_normalize_rect_u16_over_u16() {
        check_normalize_for::<u16, u16>(1);
    }

    /// Signed-stride normalization (`normalize_rect`) for cast `u16` over `u8` storage
    /// (verifies exact `rect_unit_checked == 2` scaling on every tuple field).
    #[kani::proof]
    fn kani_normalize_rect_u16_over_u8() {
        check_normalize_for::<u16, u8>(2);
    }

    /// Signed-stride normalization (`normalize_rect`) directly refuses ZST view/storage
    /// types and handles `isize::MIN` cleanly for both 1-row (valid) and multi-row inputs.
    #[kani::proof]
    fn kani_normalize_rect_zst_and_isize_min() {
        let lo: usize = kani::any();
        let seg: usize = kani::any();
        let rows: usize = kani::any();
        let stride: isize = kani::any();
        let buf_len: usize = kani::any();
        assert!(normalize_rect::<(), u8>(lo, seg, rows, stride, buf_len).is_none());
        assert!(normalize_rect::<u8, ()>(lo, seg, rows, stride, buf_len).is_none());

        // 1-row `isize::MIN` succeeds iff `seg >= 1`, `lo + seg <= buf_len`, and `|isize::MIN| >= seg`.
        kani::assume(seg >= 1 && seg <= 64 && lo <= 65536 && buf_len <= 65536);
        let one_row = normalize_rect::<u8, u8>(lo, seg, 1, isize::MIN, buf_len);
        assert_eq!(one_row.is_some(), lo + seg <= buf_len);
        if let Some(fp) = one_row {
            assert_eq!(fp.lo_asc, lo);
            assert_eq!(fp.end_asc, lo + seg);
            assert_eq!(fp.astride, isize::MIN.unsigned_abs());
            // Pitch overflow when scaling unused `isize::MIN` pitch by 2 returns `None` cleanly.
            assert!(rect_to_tracker_coords(fp, 2).is_none());
        }

        // 2-row `isize::MIN` on any Rust slice (`buf_len <= isize::MAX`) must return `None` cleanly.
        let lo2: usize = kani::any();
        let buf2: usize = kani::any();
        kani::assume(buf2 <= isize::MAX as usize);
        assert!(normalize_rect::<u8, u8>(lo2, seg, 2, isize::MIN, buf2).is_none());
    }

    /// `rect_hit_range` is BOTH sound (never misses a point in `rect ∩ [a, b)`)
    /// and exact (when it returns `Some((rs, re))`, `[rs, re)` is a genuine row
    /// segment intersecting `[a, b)`, so gap-only probes return `None`).
    ///
    /// Bounded for fast CBMC bit-blasting; unbounded 64-bit `usize` proof lives
    /// in `proofs/verus/footprint_proof.rs`.
    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_rect_hit_range_sound_and_exact() {
        let lo_asc: usize = kani::any();
        let seg: usize = kani::any();
        let rows: usize = kani::any();
        let s: usize = kani::any();
        let a: usize = kani::any();
        let b: usize = kani::any();
        kani::assume(rows >= 1 && rows <= 4);
        kani::assume(seg >= 1 && seg <= 64);
        kani::assume(s >= seg && s <= 256);
        kani::assume(lo_asc <= 1024 && a <= 2048 && b <= 2048);
        let (h0, h1) = rect_hull(lo_asc, seg, rows, s).unwrap();

        let hit = rect_hit_range(h0, h1, s, a, b);
        match hit {
            Some((rs, re)) => {
                // Returned segment must be an exact row of the rectangle and intersect [a, b).
                assert!(a < b);
                assert!(rs >= h0 && re == rs + seg && re <= h1);
                assert!((rs - h0) % s == 0);
                let r = (rs - h0) / s;
                assert!(r < rows);
                assert!(rs < b && a < re);
            }
            None => {
                // For ANY point `x` in `[a, b)`, `x` must NOT belong to the rectangle.
                let x: usize = kani::any();
                kani::assume(a <= x && x < b);
                assert!(!rect_contains_point(h0, seg, rows, s, x));
            }
        }
    }

    /// Non-vacuity witness: prove a gap-only probe succeeds (`None`) while a
    /// probe crossing into the next row after a gap still hits (`Some`).
    #[kani::proof]
    #[kani::unwind(6)]
    fn kani_rect_gap_only_vs_post_gap_hit() {
        let h0 = 100usize;
        let seg = 16usize;
        let s = 64usize;
        let rows = 4usize;
        let (h0, h1) = rect_hull(h0, seg, rows, s).unwrap();
        // Pure inter-row gap between row 0 [100..116) and row 1 [164..180):
        assert!(rect_hit_range(h0, h1, s, 116, 164).is_none());
        // Starts in gap after row 0, reaches 1 element into row 1:
        assert_eq!(rect_hit_range(h0, h1, s, 120, 165), Some((164, 180)));
    }
}
