//! Verus inductive `tokenized_state_machine!` proof of `DisjointMut`'s
//! runtime borrow exclusion and `freeze` / `unfreeze` / `poison` protocol.
//!
//! Models BOTH the lock-protected tracker tables (`#[sharding(variable)]`)
//! AND the linear per-guard ghost tokens (`#[sharding(multiset)]`) held by
//! live `DisjointImmutGuard` / `DisjointMutGuard` handles, linked by the
//! accounting invariants `readers_table =~= reader_tokens` and
//! `writers_table =~= writer_tokens`.
//!
//! Run with:
//!   `verus crates/rav1d-disjoint-mut/proofs/verus/freeze_protocol_proof.rs`

use verus_state_machines_macros::tokenized_state_machine;
use vstd::multiset::Multiset;
use vstd::prelude::*;

verus! {

#[derive(Copy, Clone, PartialEq, Eq)]
pub struct Span {
    pub lo: int,
    pub hi: int,
}

pub open spec fn non_empty(r: Span) -> bool {
    r.lo < r.hi
}

pub open spec fn overlaps(a: Span, b: Span) -> bool {
    a.lo < b.hi && b.lo < a.hi
}

tokenized_state_machine! {
    disjoint_mut_protocol {
        fields {
            /// Lock-protected tracker table of active immutable borrows.
            #[sharding(variable)]
            pub readers_table: Multiset<Span>,

            /// Lock-protected tracker table of active mutable borrows.
            #[sharding(variable)]
            pub writers_table: Multiset<Span>,

            /// Linear ghost tokens owned by live `DisjointImmutGuard`s.
            #[sharding(multiset)]
            pub reader_tokens: Multiset<Span>,

            /// Linear ghost tokens owned by live `DisjointMutGuard`s.
            #[sharding(multiset)]
            pub writer_tokens: Multiset<Span>,

            /// Published `FROZEN_BIT` state.
            #[sharding(variable)]
            pub frozen: bool,

            /// Published `POISON_BIT` state.
            #[sharding(variable)]
            pub poisoned: bool,
        }

        /// Tracker tables stay in exact 1-to-1 correspondence with live guard tokens.
        #[invariant]
        pub fn tokens_match_tables(&self) -> bool {
            self.readers_table =~= self.reader_tokens
            && self.writers_table =~= self.writer_tokens
        }

        /// Every tracked range is non-empty.
        #[invariant]
        pub fn ranges_non_empty(&self) -> bool {
            (forall|r: Span| #[trigger] self.readers_table.count(r) > 0 ==> non_empty(r))
            && (forall|w: Span| #[trigger] self.writers_table.count(w) > 0 ==> non_empty(w))
        }

        /// No two live mutable borrows ever overlap (including duplicate identical ranges).
        #[invariant]
        pub fn writers_pairwise_disjoint(&self) -> bool {
            (forall|w: Span| #[trigger] self.writers_table.count(w) <= 1)
            && (forall|w1: Span, w2: Span|
                #[trigger] self.writers_table.count(w1) > 0
                && #[trigger] self.writers_table.count(w2) > 0
                && w1 != w2
                ==> !overlaps(w1, w2))
        }

        /// No live mutable borrow ever overlaps any live immutable borrow.
        #[invariant]
        pub fn writers_disjoint_from_readers(&self) -> bool {
            forall|w: Span, r: Span|
                #[trigger] self.writers_table.count(w) > 0
                && #[trigger] self.readers_table.count(r) > 0
                ==> !overlaps(w, r)
        }

        /// Core freeze soundness invariant: whenever `frozen == true`, ZERO
        /// live mutable guard tokens exist anywhere.
        #[invariant]
        pub fn frozen_excludes_all_writers(&self) -> bool {
            self.frozen ==> self.writers_table =~= Multiset::empty()
        }

        init! {
            initialize() {
                init readers_table = Multiset::empty();
                init writers_table = Multiset::empty();
                init reader_tokens = Multiset::empty();
                init writer_tokens = Multiset::empty();
                init frozen = false;
                init poisoned = false;
            }
        }

        /// Acquire an immutable borrow (non-frozen tracked path), minting a linear reader token.
        transition! {
            acquire_immut(r: Span) {
                require(!pre.poisoned);
                require(!pre.frozen);
                require(non_empty(r));
                require(forall|w: Span| #[trigger] pre.writers_table.count(w) > 0 ==> !overlaps(w, r));
                update readers_table = pre.readers_table.insert(r);
                add reader_tokens += { r };
            }
        }

        /// Acquire a mutable borrow, minting a linear writer token.
        transition! {
            acquire_mut(w: Span) {
                require(!pre.poisoned);
                require(!pre.frozen);
                require(non_empty(w));
                require(forall|w0: Span| #[trigger] pre.writers_table.count(w0) > 0 ==> !overlaps(w0, w));
                require(forall|r: Span| #[trigger] pre.readers_table.count(r) > 0 ==> !overlaps(w, r));
                update writers_table = pre.writers_table.insert(w);
                add writer_tokens += { w };
            }
        }

        /// Retire an immutable borrow (allowed both before AND after `freeze()`).
        transition! {
            retire_immut(r: Span) {
                remove reader_tokens -= { r };
                update readers_table = pre.readers_table.remove(r);
            }
        }

        /// Retire a mutable borrow, consuming its linear writer token.
        transition! {
            retire_mut(w: Span) {
                remove writer_tokens -= { w };
                update writers_table = pre.writers_table.remove(w);
            }
        }

        /// `freeze(&self)`: locks all shards, verifies zero active mutable borrows,
        /// and publishes `frozen = true` (existing immutable borrows remain valid).
        transition! {
            freeze() {
                require(!pre.poisoned);
                require(pre.writers_table =~= Multiset::empty());
                update frozen = true;
            }
        }

        /// `unfreeze(&mut self)`: exclusive `&mut self` statically guarantees
        /// zero outstanding guards or frozen slices.
        transition! {
            unfreeze() {
                require(!pre.poisoned);
                require(pre.readers_table =~= Multiset::empty());
                require(pre.writers_table =~= Multiset::empty());
                update frozen = false;
            }
        }

        /// Unwind poison: may occur at any time without breaking exclusion of
        /// already-issued guards or the frozen-means-no-writers invariant.
        transition! {
            poison() {
                update poisoned = true;
            }
        }

        /// Lock-free frozen read (`frozen_slice()` / frozen `index()`):
        /// proves no live writer token can coexist with `frozen == true`.
        property! {
            frozen_read_excludes_writer_token(w: Span) {
                require(!pre.poisoned);
                require(pre.frozen);
                have writer_tokens >= { w };
                assert(false);
            }
        }

        /// Mutual exclusion between any two distinct live writer tokens.
        property! {
            distinct_writer_tokens_are_disjoint(w1: Span, w2: Span) {
                require(w1 != w2);
                have writer_tokens >= { w1 };
                have writer_tokens >= { w2 };
                assert(!overlaps(w1, w2));
            }
        }

        /// No two live writer tokens can hold the same span (count <= 1).
        property! {
            writer_token_is_unique(w: Span) {
                have writer_tokens >= { w };
                assert(pre.writers_table.count(w) == 1);
            }
        }

        /// Mutual exclusion between any live writer token and any live reader token.
        property! {
            writer_and_reader_tokens_are_disjoint(w: Span, r: Span) {
                have writer_tokens >= { w };
                have reader_tokens >= { r };
                assert(!overlaps(w, r));
            }
        }

        #[inductive(initialize)]
        fn initialize_inductive(post: Self) {}

        #[inductive(acquire_immut)]
        fn acquire_immut_inductive(pre: Self, post: Self, r: Span) {
            assert(post.readers_table =~= post.reader_tokens);
            assert forall|w: Span, r0: Span|
                post.writers_table.count(w) > 0 && post.readers_table.count(r0) > 0
                implies !overlaps(w, r0) by {
                if r0 == r {
                    assert(!overlaps(w, r));
                } else {
                    assert(pre.readers_table.count(r0) > 0);
                }
            }
        }

        #[inductive(acquire_mut)]
        fn acquire_mut_inductive(pre: Self, post: Self, w: Span) {
            assert(post.writers_table =~= post.writer_tokens);
            assert(pre.writers_table.count(w) == 0) by {
                if pre.writers_table.count(w) > 0 {
                    assert(overlaps(w, w));
                }
            }
            assert forall|w0: Span| post.writers_table.count(w0) <= 1 by {
                if w0 == w {
                    assert(post.writers_table.count(w) == 1);
                }
            }
            assert forall|w1: Span, w2: Span|
                post.writers_table.count(w1) > 0 && post.writers_table.count(w2) > 0 && w1 != w2
                implies !overlaps(w1, w2) by {
                if w1 == w {
                    assert(pre.writers_table.count(w2) > 0);
                    assert(!overlaps(w2, w));
                } else if w2 == w {
                    assert(pre.writers_table.count(w1) > 0);
                    assert(!overlaps(w1, w));
                }
            }
            assert forall|w0: Span, r: Span|
                post.writers_table.count(w0) > 0 && post.readers_table.count(r) > 0
                implies !overlaps(w0, r) by {
                if w0 == w {
                    assert(!overlaps(w, r));
                }
            }
        }

        #[inductive(retire_immut)]
        fn retire_immut_inductive(pre: Self, post: Self, r: Span) {
            assert(post.readers_table =~= post.reader_tokens);
        }

        #[inductive(retire_mut)]
        fn retire_mut_inductive(pre: Self, post: Self, w: Span) {
            assert(post.writers_table =~= post.writer_tokens);
        }

        #[inductive(freeze)]
        fn freeze_inductive(pre: Self, post: Self) {}

        #[inductive(unfreeze)]
        fn unfreeze_inductive(pre: Self, post: Self) {}

        #[inductive(poison)]
        fn poison_inductive(pre: Self, post: Self) {}
    }
}

fn main() {}

} // verus!
