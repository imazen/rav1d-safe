//! Unbounded Verus SMT proofs for `rav1d-disjoint-mut`'s 2-D rectangle footprint
//! normalization, hull bijection (`rect_decode`), and exact gap-excluding
//! overlap predicate (`rect_hit_range`).
//!
//! Run with:
//!   `verus crates/rav1d-disjoint-mut/proofs/verus/footprint_proof.rs`

use vstd::prelude::*;

verus! {

/// Mathematical point-membership specification: `x` lies in row `r` of the
/// ascending rectangle starting at `h0` with `rows` rows of width `seg` spaced
/// by stride `s`.
pub open spec fn in_row(h0: int, seg: int, s: int, r: int, x: int) -> bool {
    h0 + r * s <= x && x < h0 + r * s + seg
}

pub open spec fn in_rect(h0: int, rows: int, seg: int, s: int, x: int) -> bool {
    exists|r: int| 0 <= r < rows && in_row(h0, seg, s, r, x)
}

pub open spec fn row_start_signed(lo: int, stride: int, r: int) -> int {
    lo + r * stride
}

/// Spec mirror of `footprint::rect_decode`.
pub fn rect_decode(h0: usize, h1: usize, s: usize) -> (res: (usize, usize))
    requires
        h1 > h0,
    ensures
        s == 0 ==> res == (1usize, (h1 - h0) as usize),
        s > 0 ==> ({
            let (rows, seg) = res;
            rows >= 1
            && 1 <= seg && seg <= s
            && rows as int == ((h1 - h0) as int - 1) / (s as int) + 1
            && (rows - 1) * (s as int) + (seg as int) == (h1 - h0) as int
        }),
{
    let span: usize = h1 - h0;
    if s == 0 {
        return (1, span);
    }
    let q: usize = (span - 1) / s;
    let rows: usize = q + 1;
    proof {
        let sm1 = (span - 1) as int;
        let si = s as int;
        let qi = q as int;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(sm1, si);
        vstd::arithmetic::div_mod::lemma_mod_bound(sm1, si);
        assert(qi * si <= sm1 && sm1 - qi * si < si) by (nonlinear_arith)
            requires sm1 == si * qi + sm1 % si, 0 <= sm1 % si < si;
    }
    let seg: usize = span - q * s;
    (rows, seg)
}

/// Unbounded bijection theorem: for ANY `rows >= 1`, `1 <= seg <= s`, and
/// non-overflowing hull `h1 = h0 + (rows - 1) * s + seg`, `rect_decode` recovers
/// `(rows, seg)` uniquely.
pub proof fn lemma_rect_decode_bijection(h0: int, rows: int, seg: int, s: int)
    requires
        rows >= 1,
        1 <= seg <= s,
    ensures
        ({
            let span = (rows - 1) * s + seg;
            let q = (span - 1) / s;
            q + 1 == rows && span - q * s == seg
        }),
{
    let span = (rows - 1) * s + seg;
    let rem = seg - 1;
    assert(0 <= rem < s);
    assert(span - 1 == s * (rows - 1) + rem) by (nonlinear_arith)
        requires span == (rows - 1) * s + seg, rem == seg - 1;
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish_fancy(rows - 1, rem, s);
    assert((span - 1) / s == rows - 1);
    assert(span - (rows - 1) * s == seg) by (nonlinear_arith)
        requires span == (rows - 1) * s + seg;
}

/// Exact gap-excluding overlap predicate (`footprint::rect_hit_range`), proved
/// BOTH sound (never misses any point in `rect ∩ [a, b)`) AND exact (only
/// returns `Some((rs, re))` for a real row segment intersecting `[a, b)`).
pub fn rect_hit_range(h0: usize, h1: usize, s: usize, a: usize, b: usize) -> (res: Option<(usize, usize)>)
    requires
        h1 > h0,
    ensures
        s == 0 ==> match res {
            Some((rs, re)) => rs == h0 && re == h1 && a < b && a < h1 && h0 < b,
            None => !(a < b && a < h1 && h0 < b),
        },
        s > 0 ==> ({
            let span = (h1 - h0) as int;
            let rows = (span - 1) / (s as int) + 1;
            let seg = span - (rows - 1) * (s as int);
            match res {
                Some((rs, re)) => {
                    let r = ((rs - h0) as int) / (s as int);
                    a < b
                    && 0 <= r < rows
                    && rs as int == h0 as int + r * (s as int)
                    && re as int == rs as int + seg
                    && exists|x: int| #[trigger] in_row(h0 as int, seg, s as int, r, x) && a as int <= x < b as int
                }
                None => {
                    forall|x: int| (a as int <= x < b as int) ==> !in_rect(h0 as int, rows, seg, s as int, x)
                }
            }
        }),
{
    if a >= b {
        return None;
    }
    if s == 0 {
        if a < h1 && h0 < b {
            return Some((h0, h1));
        } else {
            return None;
        }
    }
    let (rows, seg) = rect_decode(h0, h1, s);
    let lo: usize = if a > h0 { a } else { h0 };
    let hi: usize = if b < h1 { b } else { h1 };
    if lo >= hi {
        proof {
            assert forall|x: int| (a as int <= x < b as int) implies !in_rect(h0 as int, rows as int, seg as int, s as int, x) by {
                if in_rect(h0 as int, rows as int, seg as int, s as int, x) {
                    let r = choose|r: int| 0 <= r < rows as int && in_row(h0 as int, seg as int, s as int, r, x);
                    assert(h0 as int <= x) by (nonlinear_arith)
                        requires 0 <= r, 0 < s as int, h0 as int + r * (s as int) <= x;
                    assert(x < h1 as int) by (nonlinear_arith)
                        requires r <= rows as int - 1, 0 < s as int,
                            x < h0 as int + r * (s as int) + seg as int,
                            (rows as int - 1) * (s as int) + seg as int == h1 as int - h0 as int;
                    assert(lo as int <= x && x < hi as int);
                }
            }
        }
        return None;
    }

    let r0: usize = (lo - h0) / s;
    proof {
        let r0_i: int = r0 as int;
        let s_i: int = s as int;
        let d_i: int = (lo - h0) as int;
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(d_i, s_i);
        vstd::arithmetic::div_mod::lemma_mod_bound(d_i, s_i);
        assert(r0_i * s_i <= d_i && d_i < (r0_i + 1) * s_i) by (nonlinear_arith)
            requires d_i == s_i * r0_i + d_i % s_i,
                     0 <= d_i % s_i < s_i;
        vstd::arithmetic::div_mod::lemma_div_is_ordered(d_i, (h1 - h0 - 1) as int, s_i);
        assert(r0 <= rows - 1);
        // Every row r < r0 ends at <= h0 + r0*s <= lo, so cannot contain any x >= lo.
        assert forall|r: int, x: int| 0 <= r < r0 as int && in_row(h0 as int, seg as int, s as int, r, x)
            implies x < lo as int by {
            assert(r + 1 <= r0 as int);
            assert((r + 1) * (s as int) <= (r0 as int) * (s as int)) by (nonlinear_arith)
                requires r + 1 <= r0 as int, 0 < s as int;
            assert(r * (s as int) + seg as int <= (r + 1) * (s as int)) by (nonlinear_arith)
                requires seg as int <= s as int;
        }
    }

    let mut r: usize = r0;
    while r < rows
        invariant
            s > 0,
            h1 > h0,
            rows >= 1,
            rows as int == ((h1 - h0) as int - 1) / (s as int) + 1,
            1 <= seg <= s,
            (rows - 1) * (s as int) + (seg as int) == (h1 - h0) as int,
            lo == if a > h0 { a } else { h0 },
            hi == if b < h1 { b } else { h1 },
            lo < hi,
            r0 <= r <= rows,
            forall|k: int, x: int| 0 <= k < r as int && in_row(h0 as int, seg as int, s as int, k, x)
                ==> !(a as int <= x < b as int),
        decreases rows - r,
    {
        proof {
            assert((r as int) * (s as int) <= (rows as int - 1) * (s as int)) by (nonlinear_arith)
                requires r <= rows - 1, s > 0;
            assert(h0 as int + (r as int) * (s as int) + (seg as int) <= h1 as int);
        }
        let rs: usize = h0 + r * s;
        if rs >= hi {
            proof {
                assert forall|x: int| (a as int <= x < b as int)
                    implies !in_rect(h0 as int, rows as int, seg as int, s as int, x) by {
                    if in_rect(h0 as int, rows as int, seg as int, s as int, x) {
                        let k = choose|k: int| 0 <= k < rows as int && in_row(h0 as int, seg as int, s as int, k, x);
                        if k >= r as int {
                            assert(k * (s as int) >= (r as int) * (s as int)) by (nonlinear_arith)
                                requires k >= r as int, s > 0;
                            assert(x >= hi as int);
                            assert(x < h1 as int) by (nonlinear_arith)
                                requires k <= rows as int - 1, s > 0,
                                    x < h0 as int + k * (s as int) + seg as int,
                                    (rows as int - 1) * (s as int) + seg as int == h1 as int - h0 as int;
                            assert(false);
                        }
                    }
                }
            }
            return None;
        }
        if lo < rs + seg {
            proof {
                let x: int = if lo as int >= rs as int { lo as int } else { rs as int };
                assert(in_row(h0 as int, seg as int, s as int, r as int, x));
                assert(a as int <= x && x < b as int);
                let ri = r as int;
                let si = s as int;
                vstd::arithmetic::div_mod::lemma_div_multiples_vanish_fancy(ri, 0, si);
                assert(((rs - h0) as int) / si == ri) by (nonlinear_arith)
                    requires (rs - h0) as int == ri * si, (si * ri + 0) / si == ri;
            }
            return Some((rs, rs + seg));
        }
        r = r + 1;
    }

    proof {
        assert forall|x: int| (a as int <= x < b as int)
            implies !in_rect(h0 as int, rows as int, seg as int, s as int, x) by {}
    }
    None
}

/// Independent mathematical validity predicate for `normalize_rect_exec`,
/// including `usize` representability of intermediate values.
pub open spec fn valid_rect_inputs(
    lo: usize,
    seg: usize,
    rows: usize,
    stride: isize,
    elem_size: usize,
    buf_len_target: usize,
    target_size: usize,
) -> bool {
    let astride: int = if stride >= 0 { stride as int } else { -(stride as int) };
    let span_rows: int = (rows as int - 1) * astride;
    let lo_asc: int = if stride >= 0 { lo as int } else { lo as int - span_rows };
    let span: int = span_rows + seg as int;
    let end_asc: int = lo_asc + span;
    let total_bytes: int = (buf_len_target as int) * (target_size as int);
    elem_size >= 1
        && seg >= 1
        && rows >= 1
        && astride >= seg as int
        && 0 <= span_rows <= usize::MAX as int
        && 0 <= lo_asc <= usize::MAX as int
        && 0 <= span <= usize::MAX as int
        && 0 <= end_asc <= usize::MAX as int
        && 0 <= total_bytes <= usize::MAX as int
        && end_asc <= total_bytes / (elem_size as int)
}

/// Signed-stride normalization (`footprint::normalize_rect`): proves BOTH
/// exact iff validity (`res.is_some() <==> valid_rect_inputs(...)`) AND that
/// for ALL `stride: isize` (including `isize::MIN` and negative strides):
/// 1. Every logical row `r in 0..rows` lies inside `[lo_asc, end_asc)` and `<= len_v`.
/// 2. Any two distinct rows `r1 != r2` are pairwise disjoint.
pub fn normalize_rect_exec(
    lo: usize,
    seg: usize,
    rows: usize,
    stride: isize,
    elem_size: usize,
    buf_len_target: usize,
    target_size: usize,
) -> (res: Option<(usize, usize, usize)>)
    ensures
        res.is_some() <==> valid_rect_inputs(lo, seg, rows, stride, elem_size, buf_len_target, target_size),
        match res {
            None => true,
            Some((lo_asc, end_asc, astride)) => {
                seg >= 1
                && rows >= 1
                && elem_size >= 1
                && astride >= seg
                && astride as int == if stride >= 0 { stride as int } else { -(stride as int) }
                && (end_asc as int) == (lo_asc as int) + (rows as int - 1) * (astride as int) + (seg as int)
                && (end_asc as int) <= ((buf_len_target as int) * (target_size as int)) / (elem_size as int)
                && (forall|r: int| 0 <= r < rows as int ==> ({
                    let row_start = #[trigger] row_start_signed(lo as int, stride as int, r);
                    (lo_asc as int) <= row_start && row_start + (seg as int) <= (end_asc as int)
                }))
                && (forall|r1: int, r2: int| 0 <= r1 < r2 < rows as int ==> ({
                    let s1 = #[trigger] row_start_signed(lo as int, stride as int, r1);
                    let s2 = #[trigger] row_start_signed(lo as int, stride as int, r2);
                    s1 + (seg as int) <= s2 || s2 + (seg as int) <= s1
                }))
            }
        },
{
    if elem_size == 0 || seg == 0 || rows == 0 {
        return None;
    }
    let astride: usize = if stride >= 0 {
        stride as usize
    } else if stride == isize::MIN {
        (isize::MAX as usize) + 1
    } else {
        (-stride) as usize
    };
    if astride < seg {
        return None;
    }
    let rows_m1: usize = rows - 1;
    let span_rows: usize = match rows_m1.checked_mul(astride) {
        Some(v) => v,
        None => return None,
    };
    let lo_asc: usize = if stride >= 0 {
        lo
    } else {
        match lo.checked_sub(span_rows) {
            Some(v) => v,
            None => return None,
        }
    };
    let span: usize = match span_rows.checked_add(seg) {
        Some(v) => v,
        None => return None,
    };
    let end_asc: usize = match lo_asc.checked_add(span) {
        Some(v) => v,
        None => return None,
    };
    let total_bytes: usize = match buf_len_target.checked_mul(target_size) {
        Some(v) => v,
        None => return None,
    };
    let len_v: usize = total_bytes / elem_size;
    if end_asc > len_v {
        return None;
    }
    proof {
        assert forall|r: int| 0 <= r < rows as int implies ({
            let row_start = #[trigger] row_start_signed(lo as int, stride as int, r);
            (lo_asc as int) <= row_start && row_start + (seg as int) <= (end_asc as int)
        }) by {
            if stride >= 0 {
                assert(0 <= r * (astride as int) && r * (astride as int) <= (rows as int - 1) * (astride as int))
                    by (nonlinear_arith)
                    requires 0 <= r <= rows as int - 1, astride as int >= 1;
            } else {
                assert(r * (stride as int) == -(r * (astride as int))) by (nonlinear_arith)
                    requires stride as int == -(astride as int);
                assert(0 <= r * (astride as int) && r * (astride as int) <= (rows as int - 1) * (astride as int))
                    by (nonlinear_arith)
                    requires 0 <= r <= rows as int - 1, astride as int >= 1;
            }
        }
        assert forall|r1: int, r2: int| 0 <= r1 < r2 < rows as int implies ({
            let s1 = #[trigger] row_start_signed(lo as int, stride as int, r1);
            let s2 = #[trigger] row_start_signed(lo as int, stride as int, r2);
            s1 + (seg as int) <= s2 || s2 + (seg as int) <= s1
        }) by {
            if stride >= 0 {
                assert((r2 - r1) * (astride as int) >= astride as int) by (nonlinear_arith)
                    requires r2 - r1 >= 1, astride as int >= seg as int;
                assert((lo as int) + r2 * (stride as int) - ((lo as int) + r1 * (stride as int)) == (r2 - r1) * (astride as int))
                    by (nonlinear_arith)
                    requires stride as int == astride as int;
            } else {
                assert((r2 - r1) * (astride as int) >= astride as int) by (nonlinear_arith)
                    requires r2 - r1 >= 1, astride as int >= seg as int;
                assert((lo as int) + r1 * (stride as int) - ((lo as int) + r2 * (stride as int)) == (r2 - r1) * (astride as int))
                    by (nonlinear_arith)
                    requires stride as int == -(astride as int);
            }
        }
    }
    Some((lo_asc, end_asc, astride))
}

/// Exact tracker-coordinate scaling (`footprint::rect_to_tracker_coords`):
/// proves scaling preserves `lo`, `seg`, `rows`, `astride`, and hull end
/// identically multiplied by `unit` without silent truncation or overflow.
pub fn rect_to_tracker_coords_exec(
    lo_asc: usize,
    seg: usize,
    rows: usize,
    astride: usize,
    unit: usize,
) -> (res: Option<(usize, usize, usize, usize)>)
    requires
        seg >= 1,
        rows >= 1,
        astride >= seg,
        unit >= 1,
    ensures
        match res {
            None => (lo_asc as int) * (unit as int) > usize::MAX as int
                || (seg as int) * (unit as int) > usize::MAX as int
                || (astride as int) * (unit as int) > usize::MAX as int,
            Some((lo_t, seg_t, r_t, s_t)) =>
                lo_t as int == (lo_asc as int) * (unit as int)
                && seg_t as int == (seg as int) * (unit as int)
                && r_t == rows
                && s_t as int == (astride as int) * (unit as int)
                && s_t >= seg_t
                && (lo_t as int) + (r_t as int - 1) * (s_t as int) + (seg_t as int)
                    == ((lo_asc as int) + (rows as int - 1) * (astride as int) + (seg as int)) * (unit as int),
        },
{
    let lo_t = match lo_asc.checked_mul(unit) {
        Some(v) => v,
        None => return None,
    };
    let seg_t = match seg.checked_mul(unit) {
        Some(v) => v,
        None => return None,
    };
    let s_t = match astride.checked_mul(unit) {
        Some(v) => v,
        None => return None,
    };
    proof {
        assert((lo_t as int) + (rows as int - 1) * (s_t as int) + (seg_t as int)
            == ((lo_asc as int) + (rows as int - 1) * (astride as int) + (seg as int)) * (unit as int))
            by (nonlinear_arith)
            requires
                lo_t as int == (lo_asc as int) * (unit as int),
                seg_t as int == (seg as int) * (unit as int),
                s_t as int == (astride as int) * (unit as int);
        assert(s_t >= seg_t) by (nonlinear_arith)
            requires astride >= seg, unit >= 1,
                seg_t as int == (seg as int) * (unit as int),
                s_t as int == (astride as int) * (unit as int);
    }
    Some((lo_t, seg_t, rows, s_t))
}

fn main() {}

} // verus!
