//! Creusot weak-memory (`Release` / `Acquire`) proof of `DisjointMut`'s
//! two-hop completion-gated freeze publication chain:
//!
//!   Writer:  *data = 42  ->  slot_live.store(false, Ordering::Release)
//!   Freezer: slot_live.load(Ordering::Acquire) == false
//!              ->  frozen_flag.store(true, Ordering::Release)
//!   Reader:  frozen_flag.load(Ordering::Acquire) == true
//!              ->  reads *data == 42 (data-race free under C11/Rust weak memory!)
//!
//! Negative control: weakening either `Ordering::Release` store to
//! `Ordering::Relaxed` (or either `Ordering::Acquire` load to `Ordering::Relaxed`)
//! is statically rejected by Creusot's `Committer` ordering types because a
//! `Relaxed` store cannot release `AtView<Perm<PCell<i32>>>`'s `SyncView`.

use core::{mem::replace, sync::atomic::Ordering};

use creusot_std::{
    cell::PCell,
    ghost::{
        invariant::{AtomicInvariant, Protocol, Tokens, declare_namespace},
        perm::Perm,
        resource::Resource,
    },
    logic::{Id, ra::excl::Excl},
    prelude::*,
    std::{
        sync::{
            atomic::{
                AtomicBool,
                ordering::{Acquire, Release},
            },
            committer::Committer,
            view::{AtView, SyncView},
        },
        thread,
    },
};

declare_namespace! { DISJOINT_RETIRE }
declare_namespace! { DISJOINT_FREEZE }

type LoadCommitter = Committer<AtomicBool, bool, Acquire, ()>;
type StoreCommitter = Committer<AtomicBool, bool, (), Release>;

/// Hop 1 invariant: lock-free slot retirement (`slot_live: true -> false` with Release)
/// transfers payload permission from Writer to Freezer (`slot_live.load(Acquire) == false`).
struct RetireInv {
    slot_perm: Perm<AtomicBool>,
    state: RetireState,
    public_data: Snapshot<(PCell<i32>, Id, Id)>,
}

enum RetireState {
    WriterActive,
    Retired(AtView<Perm<PCell<i32>>>, Resource<Excl<()>>),
    ObservedByFreezer(Resource<Excl<()>>, Resource<Excl<()>>),
    Invalid,
}

impl Protocol for RetireInv {
    type Public = (AtomicBool, PCell<i32>, Id, Id);

    #[logic(inline)]
    fn public(self) -> Self::Public {
        let (data, write_id, freeze_id) = *self.public_data;
        (*self.slot_perm.ward(), data, write_id, freeze_id)
    }

    #[logic(inline)]
    fn protocol(self) -> bool {
        pearlite! {
            let (data, write_id, freeze_id) = *self.public_data;
            match self.state {
                RetireState::WriterActive => forall<t> match self.slot_perm.val().lookup(t) {
                    Some((live, _)) => live,
                    _ => true
                },
                RetireState::Retired(data_perm, write_tok) => {
                    write_id == write_tok.id() &&
                    forall<t> match self.slot_perm.val().lookup(t) {
                        Some((false, view)) => {
                            data == *data_perm.val().ward() &&
                            data_perm.val().val() == 42_i32 &&
                            data_perm.view() <= view
                        },
                        _ => true
                    }
                },
                RetireState::ObservedByFreezer(write_tok, freeze_tok) => {
                    write_id == write_tok.id() &&
                    freeze_id == freeze_tok.id()
                },
                RetireState::Invalid => false
            }
        }
    }
}

/// Hop 2 invariant: `freeze()` publishes `frozen_flag: false -> true` with Release
/// after observing retirement, transferring payload permission to any frozen reader
/// observing `frozen_flag.load(Acquire) == true`.
struct FreezeInv {
    frozen_perm: Perm<AtomicBool>,
    state: FreezeState,
    public_data: Snapshot<(PCell<i32>, Id, Id)>,
}

enum FreezeState {
    Unfrozen,
    Frozen(AtView<Perm<PCell<i32>>>, Resource<Excl<()>>),
    ReadByConsumer(Resource<Excl<()>>, Resource<Excl<()>>),
    Invalid,
}

impl Protocol for FreezeInv {
    type Public = (AtomicBool, PCell<i32>, Id, Id);

    #[logic(inline)]
    fn public(self) -> Self::Public {
        let (data, pub_id, read_id) = *self.public_data;
        (*self.frozen_perm.ward(), data, pub_id, read_id)
    }

    #[logic(inline)]
    fn protocol(self) -> bool {
        pearlite! {
            let (data, pub_id, read_id) = *self.public_data;
            match self.state {
                FreezeState::Unfrozen => forall<t> match self.frozen_perm.val().lookup(t) {
                    Some((f, _)) => !f,
                    _ => true
                },
                FreezeState::Frozen(data_perm, pub_tok) => {
                    pub_id == pub_tok.id() &&
                    forall<t> match self.frozen_perm.val().lookup(t) {
                        Some((true, view)) => {
                            data == *data_perm.val().ward() &&
                            data_perm.val().val() == 42_i32 &&
                            data_perm.view() <= view
                        },
                        _ => true
                    }
                },
                FreezeState::ReadByConsumer(pub_tok, read_tok) => {
                    pub_id == pub_tok.id() &&
                    read_id == read_tok.id()
                },
                FreezeState::Invalid => false
            }
        }
    }
}

/// Machine-checked weak-memory proof of the 3-thread
/// `Writer (Release retire) -> Freezer (Acquire scan + Release freeze) -> Reader (Acquire frozen)`
/// publication chain without any thread-join barrier between the threads.
pub fn retire_scan_freeze_read_handoff() {
    let mut view = ghost!(SyncView::new().into_inner());
    let (slot_live, slot_perm) = AtomicBool::new(true, view.borrow_mut());
    let (frozen_flag, frozen_perm) = AtomicBool::new(false, view.borrow_mut());
    let (data, mut data_perm) = PCell::new(0i32);

    let mut write_excl = ghost!(Resource::alloc(snapshot!(Excl(()))).into_inner());
    let mut scan_excl = ghost!(Some(Resource::alloc(snapshot!(Excl(()))).into_inner()));
    let mut pub_excl = ghost!(Resource::alloc(snapshot!(Excl(()))).into_inner());
    let mut read_excl = ghost!(Some(Resource::alloc(snapshot!(Excl(()))).into_inner()));

    let retire_inv = ghost!(AtomicInvariant::new(
        ghost!(RetireInv {
            slot_perm: slot_perm.into_inner(),
            state: RetireState::WriterActive,
            public_data: snapshot!((data, write_excl.id(), scan_excl.unwrap_logic().id())),
        }),
        snapshot!(DISJOINT_RETIRE()),
    ));

    let freeze_inv = ghost!(AtomicInvariant::new(
        ghost!(FreezeInv {
            frozen_perm: frozen_perm.into_inner(),
            state: FreezeState::Unfrozen,
            public_data: snapshot!((data, pub_excl.id(), read_excl.unwrap_logic().id())),
        }),
        snapshot!(DISJOINT_FREEZE()),
    ));

    thread::scope(|s| {
        // Thread 1 (Writer): writes payload and retires slot lock-free with Release.
        s.spawn(|tokens: Ghost<Tokens>| {
            unsafe { *data.borrow_mut(ghost!(&mut *data_perm)) = 42 };

            slot_live.store(
                false,
                Ordering::Release,
                ghost! { |c: &mut StoreCommitter| {
                    retire_inv.open(tokens.into_inner(), |inv: &mut RetireInv| {
                        let (mut sync_view, data_perm) =
                            AtView::new(ghost!(data_perm.into_inner())).into_inner();
                        if let RetireState::Retired(_, tok)
                        | RetireState::ObservedByFreezer(tok, _) = &inv.state
                        {
                            write_excl.valid_op_lemma(tok);
                        }
                        inv.state = RetireState::Retired(data_perm, write_excl.into_inner());
                        c.shoot_store(&mut inv.slot_perm, &mut sync_view);
                    })
                }},
            );
        });

        // Thread 2 (Freezer): scans `slot_live` with Acquire, then publishes `frozen_flag` with Release.
        s.spawn(|mut tokens: Ghost<Tokens>| {
            let old_scan_excl = snapshot!(scan_excl);
            let mut handed_perm = ghost!(None);

            #[invariant(scan_excl == *old_scan_excl)]
            #[invariant(tokens.contains(DISJOINT_RETIRE()))]
            #[invariant(tokens.contains(DISJOINT_FREEZE()))]
            while slot_live.load(
                Ordering::Acquire,
                ghost! { |c: &LoadCommitter| {
                    retire_inv.open(tokens.reborrow(), |inv: &mut RetireInv| {
                        if c.val_load() {
                            return;
                        }
                        let mut sync_view = *SyncView::new();
                        c.shoot_load(&inv.slot_perm, &mut sync_view);

                        if let RetireState::ObservedByFreezer(_, tok) = &inv.state {
                            scan_excl.as_mut().unwrap().valid_op_lemma(tok);
                        }
                        let RetireState::Retired(d_perm, write_tok) =
                            replace(&mut inv.state, RetireState::Invalid)
                        else {
                            unreachable!();
                        };
                        inv.state =
                            RetireState::ObservedByFreezer(write_tok, scan_excl.take().unwrap());
                        *handed_perm = Some(d_perm.sync(sync_view));
                    })
                }},
            ) {}

            let handed_perm = ghost!(handed_perm.take().unwrap());
            frozen_flag.store(
                true,
                Ordering::Release,
                ghost! { |c: &mut StoreCommitter| {
                    freeze_inv.open(tokens.into_inner(), |inv: &mut FreezeInv| {
                        let (mut sync_view, d_perm) =
                            AtView::new(ghost!(handed_perm.into_inner())).into_inner();
                        if let FreezeState::Frozen(_, tok)
                        | FreezeState::ReadByConsumer(tok, _) = &inv.state
                        {
                            pub_excl.valid_op_lemma(tok);
                        }
                        inv.state = FreezeState::Frozen(d_perm, pub_excl.into_inner());
                        c.shoot_store(&mut inv.frozen_perm, &mut sync_view);
                    })
                }},
            );
        });

        // Thread 3 (Frozen Reader): spawned concurrently before publication;
        // observes `frozen_flag` with Acquire and reads payload without any join barrier.
        s.spawn(|mut tokens: Ghost<Tokens>| {
            let old_read_excl = snapshot!(read_excl);
            let mut reader_perm = ghost!(None);

            #[invariant(read_excl == *old_read_excl)]
            #[invariant(tokens.contains(DISJOINT_FREEZE()))]
            while !frozen_flag.load(
                Ordering::Acquire,
                ghost! { |c: &LoadCommitter| {
                    freeze_inv.open(tokens.reborrow(), |inv: &mut FreezeInv| {
                        if !c.val_load() {
                            return;
                        }
                        let mut sync_view = *SyncView::new();
                        c.shoot_load(&inv.frozen_perm, &mut sync_view);

                        if let FreezeState::ReadByConsumer(_, tok) = &inv.state {
                            read_excl.as_mut().unwrap().valid_op_lemma(tok);
                        }
                        let FreezeState::Frozen(d_perm, pub_tok) =
                            replace(&mut inv.state, FreezeState::Invalid)
                        else {
                            unreachable!();
                        };
                        inv.state =
                            FreezeState::ReadByConsumer(pub_tok, read_excl.take().unwrap());
                        *reader_perm = Some(d_perm.sync(sync_view));
                    })
                }},
            ) {}

            let reader_perm = ghost!(reader_perm.as_ref().unwrap());
            let res = unsafe { *data.borrow(reader_perm) };
            assert!(res == 42);
        });
    });
}
