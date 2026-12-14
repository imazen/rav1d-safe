//! Progress and cancellation through `how_far::Pulse`.
//!
//! These tests decode a real frame and use wall-clock cancellation latency, so
//! they follow `tests/cancellation.rs` in requiring release codegen.
//!
//! Run: cargo test --release --test pulse

#[cfg(debug_assertions)]
compile_error!("pulse tests require release mode: cargo test --release");

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use enough::{AsStopReason as _, Stop, StopReason};
use how_far_along::{Outcome, Phase, PulseTree, Total, Unstoppable};
use rav1d_safe::{Decoder, Error, Frame, Packet, Planes, ReceiveStatus, Settings, Strictness};

const KODIM03: &[u8] = include_bytes!("crash_vectors/kodim03_yuv420_8bpc.obu");

const GEN_VIDEO_TILES: &[u8] = include_bytes!("gen_vectors/v8_420_shift8_tiles2x2_128x128.obu");

fn decode_frames(d: &mut Decoder, data: &[u8]) -> Result<Vec<Frame>, Error> {
    let mut frames = Vec::new();
    match d.decode(data) {
        Ok(Some(frame)) => frames.push(frame),
        Ok(None) => {}
        Err(e) => return Err(e.error().clone()),
    }
    match d.flush() {
        Ok(mut drained) => frames.append(&mut drained),
        Err(e) => return Err(e.error().clone()),
    }
    Ok(frames)
}

fn plane_bytes8(plane: rav1d_safe::PlaneView8<'_>) -> Vec<u8> {
    plane.rows().flatten().copied().collect()
}

fn frame_bytes8(frame: &Frame) -> Vec<u8> {
    match frame.planes() {
        Planes::Depth8(planes) => {
            let mut out = plane_bytes8(planes.y());
            if let Some(u) = planes.u() {
                out.extend(plane_bytes8(u));
            }
            if let Some(v) = planes.v() {
                out.extend(plane_bytes8(v));
            }
            out
        }
        Planes::Depth16(_) => panic!("kodim03 is an 8-bit stream"),
    }
}

fn assert_leaf_complete(observer: how_far_along::Observer) {
    let snapshot = observer.snapshot();
    let total = match snapshot.total {
        Total::Exact(total) => total,
        other => panic!("decoder must revise the leaf to an exact total, got {other:?}"),
    };
    assert!(total > 0, "a real frame must declare nonzero work");
    assert_eq!(
        snapshot.completed, total,
        "every declared tile-sbrow and row-completion unit must be reported"
    );
    assert_eq!(snapshot.fraction(), Some(1.0));
}

fn exact_total(observer: &how_far_along::Observer) -> u64 {
    match observer.snapshot().total {
        Total::Exact(total) => total,
        other => panic!("decoder must revise the leaf to an exact total, got {other:?}"),
    }
}

fn read_obu_leb128(data: &[u8], pos: &mut usize) -> usize {
    let mut value = 0usize;
    let mut shift = 0usize;
    loop {
        let byte = data[*pos];
        *pos += 1;
        value |= usize::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return value;
        }
        shift += 7;
        assert!(shift < usize::BITS as usize, "OBU length LEB128 overflow");
    }
}

/// Starting offset of the final temporal unit in the generated low-overhead
/// OBU stream. Splitting there lets a test put multiple frames in flight,
/// change the installed pulse, and then discover one more frame.
fn final_temporal_unit_start(data: &[u8]) -> usize {
    let mut starts = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let start = pos;
        let header = data[pos];
        pos += 1;
        let obu_type = (header >> 3) & 0x0f;
        if header & 0x04 != 0 {
            pos += 1; // extension byte
        }
        let payload_len = if header & 0x02 != 0 {
            read_obu_leb128(data, &mut pos)
        } else {
            data.len() - pos
        };
        if obu_type == 2 {
            starts.push(start);
        }
        pos = pos.checked_add(payload_len).expect("OBU length overflow");
        assert!(pos <= data.len(), "generated vector has a truncated OBU");
    }
    assert_eq!(pos, data.len());
    assert!(
        starts.len() >= 4,
        "generated vector must contain at least four temporal units"
    );
    starts[starts.len() - 1]
}

fn frame_threaded_decoder() -> Decoder {
    let mut settings = Settings::default();
    settings.threads = 4;
    settings.max_frame_delay = 4;
    Decoder::with_settings(settings).unwrap()
}

fn begin_frame_threaded_pulse_decode() -> (
    PulseTree,
    how_far_along::Observer,
    how_far::SharedPulse,
    Decoder,
    Vec<Frame>,
    u64,
    usize,
) {
    let tree = PulseTree::new(Phase::new("decode_reinstall", Total::Unknown), Unstoppable);
    let observer = tree.observer();
    let shared = how_far_along::Pulse::share(&tree).unwrap();
    let mut decoder = frame_threaded_decoder();
    decoder.set_pulse(Some(shared.clone()));

    let final_unit = final_temporal_unit_start(GEN_VIDEO_TILES);
    let mut frames = Vec::new();
    if let Some(frame) = decoder
        .decode(&GEN_VIDEO_TILES[..final_unit])
        .expect("frame-threaded decode before pulse control change")
    {
        frames.push(frame);
    }
    let planned_before = exact_total(&observer);
    let completed_before = observer.snapshot().completed;
    assert!(
        planned_before > 0,
        "the initial temporal units must leave discovered frame work on the leaf"
    );
    assert!(
        completed_before < planned_before,
        "initial decode must leave frame-threaded work incomplete across the control change: completed={completed_before}, planned={planned_before}"
    );
    (
        tree,
        observer,
        shared,
        decoder,
        frames,
        planned_before,
        final_unit,
    )
}

fn finish_frame_threaded_control_decode(
    decoder: &mut Decoder,
    frames: &mut Vec<Frame>,
    planned_before: u64,
    final_unit: usize,
    observer: &how_far_along::Observer,
) -> u64 {
    if let Some(frame) = decoder
        .decode(&GEN_VIDEO_TILES[final_unit..])
        .expect("final temporal unit after pulse control change")
    {
        frames.push(frame);
    }
    frames.extend(
        decoder
            .flush()
            .expect("frame-threaded flush after pulse control change"),
    );
    let planned_after = exact_total(observer);
    assert!(
        planned_after > planned_before,
        "test input must discover additional frames after the control change: before={planned_before}, after={planned_after}"
    );
    assert!(frames.len() > 1);
    planned_after
}

#[test]
fn pulse_reports_every_leaf_unit_single_threaded() {
    let tree = PulseTree::new(Phase::new("decode", Total::Unknown), Unstoppable);
    let observer = tree.observer();
    let shared = how_far_along::Pulse::share(&tree).unwrap();
    let mut decoder = Decoder::new().unwrap().with_pulse(shared);

    let frames = decode_frames(&mut decoder, KODIM03).expect("pulse decode");
    assert!(!frames.is_empty());
    tree.finish(Outcome::Succeeded).unwrap();
    assert_leaf_complete(observer);
}

#[test]
fn pulse_reports_every_leaf_unit_tile_threaded() {
    let tree = PulseTree::new(Phase::new("decode_threaded", Total::Unknown), Unstoppable);
    let observer = tree.observer();
    let mut settings = Settings::default();
    settings.threads = 4;
    settings.max_frame_delay = 1;
    let mut decoder = Decoder::with_settings(settings).unwrap();
    decoder.share_pulse(&tree).unwrap();

    let frames = decode_frames(&mut decoder, KODIM03).expect("threaded pulse decode");
    assert!(!frames.is_empty());
    tree.finish(Outcome::Succeeded).unwrap();
    assert_leaf_complete(observer);
}

#[test]
fn pulse_reports_every_leaf_unit_frame_threaded() {
    let tree = PulseTree::new(
        Phase::new("decode_frame_threaded", Total::Unknown),
        Unstoppable,
    );
    let observer = tree.observer();
    let mut settings = Settings::default();
    settings.threads = 4;
    settings.max_frame_delay = 2;
    let mut decoder = Decoder::with_settings(settings).unwrap();
    decoder.share_pulse(&tree).unwrap();

    let frames = decode_frames(&mut decoder, KODIM03).expect("frame-threaded pulse decode");
    assert!(!frames.is_empty());
    tree.finish(Outcome::Succeeded).unwrap();
    assert_leaf_complete(observer);
}

#[test]
fn pulse_reports_cumulative_units_across_frame_threaded_frames() {
    let tree = PulseTree::new(
        Phase::new("decode_frame_sequence", Total::Unknown),
        Unstoppable,
    );
    let observer = tree.observer();
    let mut settings = Settings::default();
    settings.threads = 4;
    settings.max_frame_delay = 4;
    let mut decoder = Decoder::with_settings(settings).unwrap();
    decoder.share_pulse(&tree).unwrap();

    let frames = decode_frames(&mut decoder, GEN_VIDEO_TILES).expect("frame-sequence pulse decode");
    assert!(
        frames.len() > 1,
        "the generated video vector must exercise multiple frames"
    );
    tree.finish(Outcome::Succeeded).unwrap();
    assert_leaf_complete(observer);
}

#[test]
fn reinstalling_same_shared_pulse_preserves_cumulative_frame_threaded_total() {
    let (tree, observer, shared, mut decoder, mut frames, planned_before, final_unit) =
        begin_frame_threaded_pulse_decode();

    // Exact clones of one SharedPulse denote the same owned view. Reinstalling
    // one must not reset the denominator while delayed frame-threaded workers
    // are still reporting into that same leaf.
    decoder.set_pulse(Some(shared));
    finish_frame_threaded_control_decode(
        &mut decoder,
        &mut frames,
        planned_before,
        final_unit,
        &observer,
    );
    tree.finish(Outcome::Succeeded).unwrap();
    assert_leaf_complete(observer);
}

#[test]
fn replacing_pulse_with_queued_frame_threaded_work_uses_a_fresh_denominator() {
    let (old_tree, old_observer, _, mut decoder, mut frames, old_planned_before, final_unit) =
        begin_frame_threaded_pulse_decode();
    let replacement_tree = PulseTree::new(
        Phase::new("decode_replacement", Total::Unknown),
        Unstoppable,
    );
    let replacement_observer = replacement_tree.observer();
    let replacement = how_far_along::Pulse::share(&replacement_tree).unwrap();

    decoder.set_pulse(Some(replacement));
    if let Some(frame) = decoder
        .decode(&GEN_VIDEO_TILES[final_unit..])
        .expect("final temporal unit after pulse replacement")
    {
        frames.push(frame);
    }
    frames.extend(
        decoder
            .flush()
            .expect("frame-threaded flush after pulse replacement"),
    );
    assert!(frames.len() > 1);
    assert_eq!(
        exact_total(&old_observer),
        old_planned_before,
        "the replaced leaf must keep the denominator belonging to work already planned on it"
    );
    assert!(
        exact_total(&replacement_observer) > 0,
        "frames discovered after replacement must be counted on the fresh leaf"
    );

    old_tree.finish(Outcome::Succeeded).unwrap();
    assert_leaf_complete(old_observer);
    replacement_tree.finish(Outcome::Succeeded).unwrap();
    assert_leaf_complete(replacement_observer);
}

#[test]
fn reporting_pulse_preserves_exact_pixels() {
    let mut plain = Decoder::new().unwrap();
    let plain_frames = decode_frames(&mut plain, KODIM03).expect("plain decode");

    let tree = PulseTree::new(Phase::new("decode_compare", Total::Unknown), Unstoppable);
    let shared = how_far_along::Pulse::share(&tree).unwrap();
    let mut pulsed = Decoder::new().unwrap().with_pulse(shared);
    let pulsed_frames = decode_frames(&mut pulsed, KODIM03).expect("pulse decode");
    tree.finish(Outcome::Succeeded).unwrap();

    assert_eq!(plain_frames.len(), pulsed_frames.len());
    for (plain, pulsed) in plain_frames.iter().zip(&pulsed_frames) {
        assert_eq!(frame_bytes8(plain), frame_bytes8(pulsed));
    }
}

struct FireAtPoll(Arc<FireAtPollState>);

struct FireAtPollState {
    started: Instant,
    creator: thread::ThreadId,
    fire_at: u64,
    worker_only: bool,
    polls: AtomicU64,
    fired: AtomicBool,
    fired_nanos: AtomicU64,
}

impl FireAtPoll {
    fn new(fire_at: u64) -> (Self, Arc<FireAtPollState>) {
        Self::with_worker_only(fire_at, false)
    }

    fn new_worker(fire_at: u64) -> (Self, Arc<FireAtPollState>) {
        Self::with_worker_only(fire_at, true)
    }

    fn with_worker_only(fire_at: u64, worker_only: bool) -> (Self, Arc<FireAtPollState>) {
        let state = Arc::new(FireAtPollState {
            started: Instant::now(),
            creator: thread::current().id(),
            fire_at,
            worker_only,
            polls: AtomicU64::new(0),
            fired: AtomicBool::new(false),
            fired_nanos: AtomicU64::new(0),
        });
        (Self(state.clone()), state)
    }
}

impl Stop for FireAtPoll {
    fn check(&self) -> Result<(), StopReason> {
        if self.0.fired.load(Ordering::Acquire) {
            return Err(StopReason::Cancelled);
        }
        if self.0.worker_only && thread::current().id() == self.0.creator {
            return Ok(());
        }
        let poll = self.0.polls.fetch_add(1, Ordering::AcqRel) + 1;
        if poll < self.0.fire_at {
            return Ok(());
        }
        self.0.fired.store(true, Ordering::Release);
        let elapsed = self.0.started.elapsed();
        let nanos = elapsed.as_nanos().min(u128::from(u64::MAX - 1)) as u64 + 1;
        let _ = self
            .0
            .fired_nanos
            .compare_exchange(0, nanos, Ordering::AcqRel, Ordering::Acquire);
        Err(StopReason::Cancelled)
    }
}

#[test]
fn pulse_cancellation_latency_is_bounded() {
    let (stop, state) = FireAtPoll::new(1);
    let tree = PulseTree::new(Phase::new("cancelled_decode", Total::Unknown), stop);
    let shared = how_far_along::Pulse::share(&tree).unwrap();
    let mut decoder = Decoder::new().unwrap().with_pulse(shared);

    match decoder.decode(KODIM03) {
        Err(error) => assert_eq!(error.error(), &Error::Cancelled(StopReason::Cancelled)),
        Ok(_) => panic!("decode must be cancelled"),
    }

    let fired = state.fired_nanos.load(Ordering::Acquire);
    assert!(fired != 0, "pulse cancellation must fire during decode");
    let latency = state.started.elapsed() - Duration::from_nanos(fired - 1);
    assert!(
        latency <= Duration::from_millis(20),
        "cancellation latency {latency:?} exceeded 20 ms"
    );
    tree.finish(Outcome::Cancelled).unwrap();
}

#[test]
fn pulse_cancellation_on_late_worker_poll_is_bounded() {
    // Unlike the first-poll smoke test above, allow several task-boundary
    // checks so tile/frame workers are already active when cancellation fires.
    let (stop, state) = FireAtPoll::new_worker(4);
    let tree = PulseTree::new(Phase::new("cancelled_worker_decode", Total::Unknown), stop);
    let shared = how_far_along::Pulse::share(&tree).unwrap();
    let mut decoder = frame_threaded_decoder();
    decoder.set_pulse(Some(shared));

    let error = match decoder.decode(GEN_VIDEO_TILES) {
        Err(error) => error.error().clone(),
        Ok(_) => match decoder.flush() {
            Err(error) => error.error().clone(),
            Ok(_) => panic!("late worker-poll cancellation must stop the decode"),
        },
    };
    assert_eq!(error, Error::Cancelled(StopReason::Cancelled));
    assert!(
        state.polls.load(Ordering::Acquire) >= 4,
        "the cancellation test must reach the later worker-thread poll"
    );

    let fired = state.fired_nanos.load(Ordering::Acquire);
    assert!(fired != 0, "pulse cancellation must fire during decode");
    let latency = state.started.elapsed() - Duration::from_nanos(fired - 1);
    assert!(
        latency <= Duration::from_millis(20),
        "late worker cancellation latency {latency:?} exceeded 20 ms"
    );
    tree.finish(Outcome::Cancelled).unwrap();
}

#[test]
fn share_pulse_not_shareable_preserves_existing_control() {
    let (stop, state) = FireAtPoll::new(1);
    let tree = PulseTree::new(Phase::new("preserved_pulse", Total::Unknown), stop);
    let shared = how_far_along::Pulse::share(&tree).unwrap();
    let mut decoder = Decoder::new().unwrap().with_pulse(shared);

    let borrowed = how_far::StopOnly::borrowed(&Unstoppable);
    assert_eq!(
        decoder.share_pulse(&borrowed),
        Err(how_far::PlanError::NotShareable)
    );

    assert_eq!(
        decode_frames(&mut decoder, KODIM03).err(),
        Some(Error::Cancelled(StopReason::Cancelled)),
        "existing stop/pulse must remain active after NotShareable"
    );
    assert!(state.polls.load(Ordering::Acquire) >= 1);
    tree.finish(Outcome::Cancelled).unwrap();
}

#[test]
fn set_stop_after_set_pulse_replaces_pulse() {
    let prior_tree = PulseTree::new(Phase::new("prior_pulse", Total::Unknown), Unstoppable);
    let prior_observer = prior_tree.observer();
    let prior_shared = how_far_along::Pulse::share(&prior_tree).unwrap();

    let (stop, stop_state) = FireAtPoll::new(1);
    let mut decoder = Decoder::new().unwrap().with_pulse(prior_shared);
    decoder.set_stop(Some(Arc::new(stop)));

    assert_eq!(
        decode_frames(&mut decoder, KODIM03).err(),
        Some(Error::Cancelled(StopReason::Cancelled)),
        "stop installed via set_stop must replace pulse"
    );
    assert!(stop_state.polls.load(Ordering::Acquire) >= 1);
    let prior_snapshot = prior_observer.snapshot();
    assert_eq!(prior_snapshot.total, Total::Unknown);
    assert_eq!(prior_snapshot.completed, 0);
    prior_tree.finish(Outcome::Succeeded).unwrap();
}

#[test]
fn set_pulse_none_clears_pulse() {
    let (stop, state) = FireAtPoll::new(1);
    let tree = PulseTree::new(Phase::new("cleared_pulse", Total::Unknown), stop);
    let observer = tree.observer();
    let shared = how_far_along::Pulse::share(&tree).unwrap();

    let mut decoder = Decoder::new().unwrap().with_pulse(shared);
    decoder.set_pulse(None);

    let frames = decode_frames(&mut decoder, KODIM03).expect("cleared pulse must not cancel");
    assert!(!frames.is_empty());
    assert_eq!(state.polls.load(Ordering::Acquire), 0);
    let snapshot = observer.snapshot();
    assert_eq!(snapshot.total, Total::Unknown);
    assert_eq!(snapshot.completed, 0);
    tree.finish(Outcome::Succeeded).unwrap();
}

#[derive(Clone)]
struct IssueRecordingPulse {
    inner: how_far::SharedPulse,
    issues: Arc<Mutex<Vec<how_far::PlanError>>>,
}

impl Stop for IssueRecordingPulse {
    fn check(&self) -> Result<(), StopReason> {
        self.inner.check()
    }
    fn may_stop(&self) -> bool {
        self.inner.may_stop()
    }
}

impl how_far::Report for IssueRecordingPulse {
    fn advance(&self, completed: u64) {
        self.inner.advance(completed);
    }
    fn may_report(&self) -> bool {
        true
    }
}

impl how_far::Pulse for IssueRecordingPulse {
    fn record_issue(&self, error: how_far::PlanError) {
        self.issues
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(error);
    }
    fn split(
        &self,
        execution: how_far::Execution,
        parts: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        self.inner.as_pulse().split(execution, parts)
    }
    fn start(&self) -> Result<(), how_far::PlanError> {
        self.inner.as_pulse().start()
    }
    fn set_total(&self, total: Total) -> Result<(), how_far::PlanError> {
        self.inner.as_pulse().set_total(total)
    }
    fn share(&self) -> Result<how_far::SharedPulse, how_far::PlanError> {
        Ok(how_far::SharedPulse::new(self.clone()))
    }
}

#[test]
fn non_leaf_pulse_records_not_a_leaf_and_still_decodes() {
    let tree = PulseTree::new(Phase::new("parent_branch", Total::Unknown), Unstoppable);
    let child = {
        let mut children = how_far::Pulse::split(
            &tree,
            how_far::Execution::Sequence,
            &[how_far::PhaseSpec::new("other_work", 1, Total::Exact(1))],
        )
        .unwrap();
        children.pop().unwrap()
    };

    let issues = Arc::new(Mutex::new(Vec::new()));
    let recorder = IssueRecordingPulse {
        inner: how_far_along::Pulse::share(&tree).unwrap(),
        issues: issues.clone(),
    };

    let mut decoder = Decoder::new().unwrap();
    decoder.share_pulse(&recorder).unwrap();
    let frames = decode_frames(&mut decoder, KODIM03).expect("non-leaf pulse must not fail decode");
    assert!(!frames.is_empty());

    let recorded = issues
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    assert!(
        recorded.contains(&how_far::PlanError::NotALeaf),
        "expected PlanError::NotALeaf to be recorded, got {recorded:?}"
    );

    child.finish(Outcome::Succeeded).unwrap();
    tree.finish(Outcome::Succeeded).unwrap();
}

#[derive(Clone)]
struct PanicOnAdvancePulse {
    inner: how_far::SharedPulse,
    panic_on_call: u64,
    advances: Arc<AtomicU64>,
}

impl Stop for PanicOnAdvancePulse {
    fn check(&self) -> Result<(), StopReason> {
        self.inner.check()
    }
    fn may_stop(&self) -> bool {
        self.inner.may_stop()
    }
}

impl how_far::Report for PanicOnAdvancePulse {
    fn advance(&self, completed: u64) {
        let call = self.advances.fetch_add(1, Ordering::AcqRel) + 1;
        if call == self.panic_on_call {
            panic!("simulated panic in Pulse::advance");
        }
        self.inner.advance(completed);
    }
    fn may_report(&self) -> bool {
        true
    }
}

impl how_far::Pulse for PanicOnAdvancePulse {
    fn record_issue(&self, error: how_far::PlanError) {
        self.inner.as_pulse().record_issue(error);
    }
    fn split(
        &self,
        execution: how_far::Execution,
        parts: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        self.inner.as_pulse().split(execution, parts)
    }
    fn start(&self) -> Result<(), how_far::PlanError> {
        self.inner.as_pulse().start()
    }
    fn set_total(&self, total: Total) -> Result<(), how_far::PlanError> {
        self.inner.as_pulse().set_total(total)
    }
    fn share(&self) -> Result<how_far::SharedPulse, how_far::PlanError> {
        Ok(how_far::SharedPulse::new(self.clone()))
    }
}

#[test]
fn pulse_advance_panic_clears_unfinished_output() {
    let tree = PulseTree::new(Phase::new("advance_panic", Total::Unknown), Unstoppable);
    let advances = Arc::new(AtomicU64::new(0));
    let panicking = PanicOnAdvancePulse {
        inner: how_far_along::Pulse::share(&tree).unwrap(),
        panic_on_call: 1,
        advances: advances.clone(),
    };

    let mut decoder = Decoder::new().unwrap();
    decoder.share_pulse(&panicking).unwrap();
    let mut pkt = Packet::new(KODIM03.to_vec()).unwrap();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decoder.send_packet(&mut pkt)
    }));
    assert!(res.is_err(), "Pulse::advance must panic during decode");
    assert_eq!(advances.load(Ordering::Acquire), 1);

    decoder.end_input();
    match decoder.receive() {
        Ok(ReceiveStatus::Frame(_)) => {
            panic!("unfinished partial frame leaked to receive() after Pulse::advance panic");
        }
        Ok(ReceiveStatus::EndOfStream | ReceiveStatus::NeedInput) => {}
        Ok(_) => panic!("unexpected receive status after unwind cleanup"),
        Err(e) => panic!("unexpected error after unwind cleanup: {e:?}"),
    }
    tree.finish(Outcome::Cancelled).unwrap();
}

struct OneShotWorkerStop {
    creator: thread::ThreadId,
    fire_at: u64,
    polls: AtomicU64,
    fired: AtomicBool,
}

impl OneShotWorkerStop {
    fn new(fire_at: u64) -> Self {
        Self {
            creator: thread::current().id(),
            fire_at,
            polls: AtomicU64::new(0),
            fired: AtomicBool::new(false),
        }
    }
}

impl Stop for OneShotWorkerStop {
    fn check(&self) -> Result<(), StopReason> {
        if thread::current().id() == self.creator {
            return Ok(());
        }
        let poll = self.polls.fetch_add(1, Ordering::AcqRel) + 1;
        if poll >= self.fire_at && !self.fired.swap(true, Ordering::AcqRel) {
            return Err(StopReason::Cancelled);
        }
        // One-shot: every subsequent check (including re-polling at the
        // managed error boundary) reports Ok(()).
        Ok(())
    }
}

#[test]
fn one_shot_worker_pulse_cancellation_maps_to_cancelled() {
    for max_frame_delay in [1, 4] {
        let stop = Arc::new(OneShotWorkerStop::new(3));
        let mut settings = Settings::default();
        settings.threads = 4;
        settings.max_frame_delay = max_frame_delay;
        let mut decoder = Decoder::with_settings(settings).unwrap();
        decoder.set_stop(Some(stop.clone()));

        let err = decode_frames(&mut decoder, GEN_VIDEO_TILES)
            .err()
            .expect("one-shot worker stop must abort threaded decode");
        assert_eq!(
            err,
            Error::Cancelled(StopReason::Cancelled),
            "one-shot worker stop (max_frame_delay={max_frame_delay}) must map to Cancelled, not {err:?}"
        );
        assert!(stop.fired.load(Ordering::Acquire));
    }
}

#[test]
fn reset_clears_latched_stop_after_workers_park() {
    let stop = Arc::new(OneShotWorkerStop::new(2));
    let mut settings = Settings::default();
    settings.threads = 4;
    settings.max_frame_delay = 4;
    let mut decoder = Decoder::with_settings(settings).unwrap();
    decoder.set_stop(Some(stop.clone()));

    let err = decode_frames(&mut decoder, GEN_VIDEO_TILES)
        .err()
        .expect("one-shot worker stop must cancel initial stream");
    assert_eq!(err, Error::Cancelled(StopReason::Cancelled));
    assert!(stop.fired.load(Ordering::Acquire));

    decoder.reset();
    // Corrupt stream after reset must report InvalidData, never stale Cancelled
    // from an in-flight worker re-latching during reset.
    let err = decode_frames(&mut decoder, &[0xff; 64])
        .err()
        .expect("corrupt input after reset must fail");
    assert_eq!(err, Error::InvalidData);
}

#[test]
fn frame_threaded_show_existing_frame_worker_panic_does_not_hang() {
    const REORDERED: &[u8] = include_bytes!("media_vectors/native-reordered-17x17-444.obu");
    // TD + FrameHeader(show_existing_frame=1, existing_frame_idx=0).
    const SHOW_KEY: [u8; 5] = [0x12, 0, 0x1a, 1, 0x88];

    // Extract the first temporal unit (TD + SeqHdr + Frame 0 keyframe) so
    // the second and third submits are `show_existing_frame(0)` directly,
    // forcing the third submit to wait on fc[0] in `obu.rs`'s
    // `show_existing_frame` loop rather than `rav1d_submit_frame`.
    let first_tu_len = {
        let mut pos = 0usize;
        let mut seen_frame = false;
        while pos < REORDERED.len() {
            let start = pos;
            let header = REORDERED[pos];
            pos += 1;
            let obu_type = (header >> 3) & 0x0f;
            if obu_type == 2 && seen_frame {
                pos = start;
                break;
            }
            if obu_type == 6 {
                seen_frame = true;
            }
            let len = read_obu_leb128(REORDERED, &mut pos);
            pos += len;
        }
        pos
    };
    let first_tu = &REORDERED[..first_tu_len];

    let done = thread::spawn(move || {
        let tree = PulseTree::new(
            Phase::new("show_existing_worker_panic", Total::Unknown),
            Unstoppable,
        );
        let advances = Arc::new(AtomicU64::new(0));
        let panicking = PanicOnAdvancePulse {
            inner: how_far_along::Pulse::share(&tree).unwrap(),
            panic_on_call: 1,
            advances: advances.clone(),
        };

        let mut settings = Settings::default();
        settings.threads = 4;
        // Two frame slots wrap back to fc[0] on the third submit.
        settings.max_frame_delay = 2;
        settings.strictness = Strictness::Lenient;
        let mut decoder = Decoder::with_settings(settings).unwrap();
        decoder.share_pulse(&panicking).unwrap();

        // Submit Frame 0 to fc[0] (whose worker panics on Pulse::advance).
        assert!(decoder.decode(first_tu).unwrap().is_none());
        // Submit show_existing_frame(0) to fc[1], advancing next back to 0.
        assert!(decoder.decode(&SHOW_KEY).unwrap().is_none());
        // Third submit is also show_existing_frame(0), so it enters `obu.rs`'s
        // `while !fc.task_thread.finished` loop waiting on panicked fc[0].
        let res = decoder.decode(&SHOW_KEY);
        assert!(
            res.is_err(),
            "show_existing_frame after worker panic must fail instead of hanging"
        );
        assert!(advances.load(Ordering::Acquire) >= 1);

        // Calling `receive()` in a loop after the panic must never surface any
        // partial/unfinished frame (including the queued `show_existing_frame` clone).
        decoder.end_input();
        for _ in 0..8 {
            match decoder.receive() {
                Ok(ReceiveStatus::Frame(_)) => {
                    panic!("unfinished show_existing_frame leaked to receive() after worker panic");
                }
                Ok(ReceiveStatus::EndOfStream) => break,
                Ok(ReceiveStatus::NeedInput) => unreachable!("input has ended"),
                Ok(_) => panic!("unexpected receive status after worker panic"),
                Err(_) => {}
            }
        }
        drop(decoder);
        tree.finish(Outcome::Cancelled).unwrap();
    });

    let start = Instant::now();
    let timeout = Duration::from_secs(10);
    while !done.is_finished() {
        assert!(
            start.elapsed() < timeout,
            "frame-threaded show_existing_frame hung after worker Pulse::advance panic"
        );
        thread::sleep(Duration::from_millis(20));
    }
    done.join().expect("test thread panicked");
}

#[test]
fn stale_in_flight_stop_check_does_not_abort_frame_after_clear() {
    struct BarrierStop {
        state: Mutex<(bool, bool)>, // (worker_entered, released)
        cv: Condvar,
    }

    impl BarrierStop {
        fn new() -> Self {
            Self {
                state: Mutex::new((false, false)),
                cv: Condvar::new(),
            }
        }

        fn wait_until_entered(&self) {
            let mut g = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            while !g.0 {
                g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
            }
        }

        fn release(&self) {
            let mut g = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            g.1 = true;
            self.cv.notify_all();
        }
    }

    impl Stop for BarrierStop {
        fn check(&self) -> Result<(), StopReason> {
            let mut g = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            g.0 = true;
            self.cv.notify_all();
            while !g.1 {
                g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
            }
            // Return Cancelled after `set_stop(None)` already rotated `pulse_gen`.
            Err(StopReason::Cancelled)
        }
    }

    let barrier = Arc::new(BarrierStop::new());
    let mut settings = Settings::default();
    settings.threads = 4;
    settings.max_frame_delay = 2;
    let mut decoder = Decoder::with_settings(settings).unwrap();
    decoder.set_stop(Some(Arc::clone(&barrier) as Arc<dyn Stop>));

    let mut pkt = Packet::new(KODIM03.to_vec()).unwrap();
    let _ = decoder.send_packet(&mut pkt).unwrap();

    // Wait until a worker has captured the active generation and entered `check()`.
    barrier.wait_until_entered();
    // Clear the stop token before releasing the worker check, invalidating its generation.
    decoder.set_stop(None);
    barrier.release();

    // The frame must complete cleanly rather than failing with Error::Cancelled.
    let frames = decoder
        .flush()
        .expect("stale in-flight Stop::check must not abort frame after set_stop(None)");
    assert_eq!(frames.len(), 1);
}

struct HandshakeState {
    frame0_total: u64,
    frame1_in_set_total: bool,
    completed_units: u64,
}

#[derive(Clone)]
struct SetTotalWaitsOnPriorAdvancePulse {
    inner: how_far::SharedPulse,
    set_total_calls: Arc<AtomicU64>,
    handshake: Arc<(Mutex<HandshakeState>, Condvar)>,
}

impl Stop for SetTotalWaitsOnPriorAdvancePulse {
    fn check(&self) -> Result<(), StopReason> {
        self.inner.check()
    }

    fn may_stop(&self) -> bool {
        self.inner.may_stop()
    }
}

impl how_far::Report for SetTotalWaitsOnPriorAdvancePulse {
    fn may_report(&self) -> bool {
        self.inner.may_report()
    }

    fn advance(&self, units: u64) {
        self.inner.advance(units);
        let (lock, cv) = &*self.handshake;
        let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
        // Gate Frame 0's progress until Frame 1 is inside `Pulse::set_total`, so
        // Frame 0 cannot finish before Frame 1 starts waiting on it. Once
        // Frame 1 signals `frame1_in_set_total`, Frame 0 must still acquire
        // `c.task_thread.lock` to schedule/finish its remaining tasks.
        while !state.frame1_in_set_total {
            state = cv.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        state.completed_units = state.completed_units.saturating_add(units);
        cv.notify_all();
    }
}

impl how_far::Pulse for SetTotalWaitsOnPriorAdvancePulse {
    fn record_issue(&self, error: how_far::PlanError) {
        self.inner.as_pulse().record_issue(error);
    }

    fn split(
        &self,
        execution: how_far::Execution,
        parts: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        self.inner.as_pulse().split(execution, parts)
    }

    fn start(&self) -> Result<(), how_far::PlanError> {
        self.inner.as_pulse().start()
    }

    fn set_total(&self, total: Total) -> Result<(), how_far::PlanError> {
        let call = self.set_total_calls.fetch_add(1, Ordering::AcqRel) + 1;
        let (lock, cv) = &*self.handshake;
        if call == 1 {
            let Total::Exact(frame0_total) = total else {
                panic!("expected exact total for Frame 0, got {total:?}");
            };
            assert!(frame0_total > 1);
            let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
            state.frame0_total = frame0_total;
            cv.notify_all();
        } else if call == 2 {
            // Announce Frame 1 has entered `set_total`, then wait for ALL of
            // Frame 0's units to complete (requiring `c.task_thread.lock`).
            let mut state = lock.lock().unwrap_or_else(PoisonError::into_inner);
            state.frame1_in_set_total = true;
            cv.notify_all();
            while state.completed_units < state.frame0_total {
                state = cv.wait(state).unwrap_or_else(PoisonError::into_inner);
            }
        }
        self.inner.as_pulse().set_total(total)
    }

    fn share(&self) -> Result<how_far::SharedPulse, how_far::PlanError> {
        Ok(how_far::SharedPulse::new(self.clone()))
    }
}

#[test]
fn frame_threaded_set_total_waits_on_prior_frame_without_scheduler_deadlock() {
    let done = thread::spawn(|| {
        let tree = PulseTree::new(Phase::new("no_deadlock", Total::Unknown), Unstoppable);
        let observer = tree.observer();
        let pulse = SetTotalWaitsOnPriorAdvancePulse {
            inner: how_far_along::Pulse::share(&tree).unwrap(),
            set_total_calls: Arc::new(AtomicU64::new(0)),
            handshake: Arc::new((
                Mutex::new(HandshakeState {
                    frame0_total: u64::MAX,
                    frame1_in_set_total: false,
                    completed_units: 0,
                }),
                Condvar::new(),
            )),
        };

        let mut settings = Settings::default();
        settings.threads = 2;
        settings.max_frame_delay = 2;
        let mut decoder = Decoder::with_settings(settings).unwrap();
        decoder.share_pulse(&pulse).unwrap();

        let mut pkt0 = Packet::new(KODIM03.to_vec()).unwrap();
        let _ = decoder.send_packet(&mut pkt0).unwrap();
        let mut pkt1 = Packet::new(KODIM03.to_vec()).unwrap();
        let _ = decoder.send_packet(&mut pkt1).unwrap();

        let frames = decoder.flush().unwrap();
        assert_eq!(frames.len(), 2);
        assert!(pulse.set_total_calls.load(Ordering::Acquire) >= 2);
        assert_leaf_complete(observer);
        tree.finish(Outcome::Succeeded).unwrap();
    });

    let start = Instant::now();
    let timeout = Duration::from_secs(10);
    while !done.is_finished() {
        assert!(
            start.elapsed() < timeout,
            "Pulse::set_total waiting on earlier frame progress deadlocked against scheduler lock"
        );
        thread::sleep(Duration::from_millis(20));
    }
    done.join().expect("test thread panicked");
}

#[derive(Clone)]
struct PanicOnceOnSetTotalPulse {
    inner: how_far::SharedPulse,
    panic_armed: Arc<AtomicBool>,
}

impl Stop for PanicOnceOnSetTotalPulse {
    fn check(&self) -> Result<(), StopReason> {
        self.inner.check()
    }

    fn may_stop(&self) -> bool {
        self.inner.may_stop()
    }
}

impl how_far::Report for PanicOnceOnSetTotalPulse {
    fn may_report(&self) -> bool {
        self.inner.may_report()
    }

    fn advance(&self, units: u64) {
        self.inner.advance(units);
    }
}

impl how_far::Pulse for PanicOnceOnSetTotalPulse {
    fn record_issue(&self, error: how_far::PlanError) {
        self.inner.as_pulse().record_issue(error);
    }

    fn split(
        &self,
        execution: how_far::Execution,
        parts: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        self.inner.as_pulse().split(execution, parts)
    }

    fn start(&self) -> Result<(), how_far::PlanError> {
        self.inner.as_pulse().start()
    }

    fn set_total(&self, total: Total) -> Result<(), how_far::PlanError> {
        if self.panic_armed.swap(false, Ordering::AcqRel) {
            panic!("injected set_total panic");
        }
        self.inner.as_pulse().set_total(total)
    }

    fn share(&self) -> Result<how_far::SharedPulse, how_far::PlanError> {
        Ok(how_far::SharedPulse::new(self.clone()))
    }
}

#[test]
fn set_total_panic_does_not_inflate_planned_units_on_retry() {
    for max_frame_delay in [1, 2] {
        // Measure expected total for a single KODIM03 frame under this configuration.
        let baseline_tree = PulseTree::new(Phase::new("baseline", Total::Unknown), Unstoppable);
        let baseline_obs = baseline_tree.observer();
        let baseline_shared = how_far_along::Pulse::share(&baseline_tree).unwrap();
        let mut base_settings = Settings::default();
        base_settings.threads = 2;
        base_settings.max_frame_delay = max_frame_delay;
        let mut base_dec = Decoder::with_settings(base_settings).unwrap();
        base_dec.share_pulse(&baseline_shared).unwrap();
        assert_eq!(decode_frames(&mut base_dec, KODIM03).unwrap().len(), 1);
        let expected_total = exact_total(&baseline_obs);
        baseline_tree.finish(Outcome::Succeeded).unwrap();

        let tree = PulseTree::new(Phase::new("retry_after_panic", Total::Unknown), Unstoppable);
        let observer = tree.observer();
        let panicking = PanicOnceOnSetTotalPulse {
            inner: how_far_along::Pulse::share(&tree).unwrap(),
            panic_armed: Arc::new(AtomicBool::new(true)),
        };
        // Share once into a `SharedPulse` and reinstall that same `SharedPulse`
        // after `reset()` so `same_pulse` is true and `planned_units` would stay
        // inflated if it had been incremented before `set_total` panicked.
        let shared = how_far::Pulse::share(&panicking).unwrap();

        let mut settings = Settings::default();
        settings.threads = 2;
        settings.max_frame_delay = max_frame_delay;
        let mut decoder = Decoder::with_settings(settings).unwrap();
        decoder.share_pulse(&shared).unwrap();

        let mut pkt = Packet::new(KODIM03.to_vec()).unwrap();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            decoder.send_packet(&mut pkt)
        }));
        assert!(panicked.is_err(), "first set_total must panic");

        // Reset and reinstall the exact same SharedPulse (`same_pulse == true`):
        // retry must not include phantom units from the aborted frame.
        decoder.reset();
        decoder.share_pulse(&shared).unwrap();
        let frames = decode_frames(&mut decoder, KODIM03).unwrap();
        assert_eq!(frames.len(), 1);
        assert_eq!(exact_total(&observer), expected_total);
        assert_leaf_complete(observer);
        tree.finish(Outcome::Succeeded).unwrap();
    }
}

struct ReasonAtPoll {
    fire_at: u64,
    reason: StopReason,
    polls: AtomicU64,
    fired: AtomicBool,
}

impl ReasonAtPoll {
    fn new(fire_at: u64, reason: StopReason) -> Self {
        Self {
            fire_at,
            reason,
            polls: AtomicU64::new(0),
            fired: AtomicBool::new(false),
        }
    }
}

impl Stop for ReasonAtPoll {
    fn check(&self) -> Result<(), StopReason> {
        if self.fired.load(Ordering::Acquire) {
            return Err(self.reason);
        }
        let poll = self.polls.fetch_add(1, Ordering::AcqRel) + 1;
        if poll >= self.fire_at {
            self.fired.store(true, Ordering::Release);
            return Err(self.reason);
        }
        Ok(())
    }
}

struct OneShotReasonWorkerStop {
    creator: thread::ThreadId,
    fire_at: u64,
    reason: StopReason,
    polls: AtomicU64,
    fired: AtomicBool,
}

impl OneShotReasonWorkerStop {
    fn new(fire_at: u64, reason: StopReason) -> Self {
        Self {
            creator: thread::current().id(),
            fire_at,
            reason,
            polls: AtomicU64::new(0),
            fired: AtomicBool::new(false),
        }
    }
}

impl Stop for OneShotReasonWorkerStop {
    fn check(&self) -> Result<(), StopReason> {
        if thread::current().id() == self.creator {
            return Ok(());
        }
        let poll = self.polls.fetch_add(1, Ordering::AcqRel) + 1;
        if poll >= self.fire_at && !self.fired.swap(true, Ordering::AcqRel) {
            return Err(self.reason);
        }
        Ok(())
    }
}

#[test]
fn error_cancelled_carries_timed_out_vs_cancelled_single_threaded() {
    let timed_out = Error::from(StopReason::TimedOut);
    assert_eq!(timed_out, Error::Cancelled(StopReason::TimedOut));
    assert_eq!(timed_out.as_stop_reason(), Some(StopReason::TimedOut));
    assert_eq!(Error::InvalidData.as_stop_reason(), None);

    let mut decoder = Decoder::new().unwrap();

    decoder.set_stop(Some(Arc::new(ReasonAtPoll::new(1, StopReason::TimedOut))));
    match decoder.decode(KODIM03) {
        Err(e) => {
            assert_eq!(*e.error(), Error::Cancelled(StopReason::TimedOut));
            assert_eq!(e.error().as_stop_reason(), Some(StopReason::TimedOut));
        }
        Ok(_) => panic!("TimedOut stop must cancel single-threaded decode"),
    }

    decoder.reset();

    decoder.set_stop(Some(Arc::new(ReasonAtPoll::new(1, StopReason::Cancelled))));
    match decoder.decode(KODIM03) {
        Err(e) => {
            assert_eq!(*e.error(), Error::Cancelled(StopReason::Cancelled));
            assert_eq!(e.error().as_stop_reason(), Some(StopReason::Cancelled));
        }
        Ok(_) => panic!("Cancelled stop must cancel single-threaded decode"),
    }
}

#[test]
fn frame_threaded_stale_timed_out_rejected_then_accepted_cancelled_preserved_across_clear() {
    struct BarrierReasonStop {
        state: Mutex<(bool, bool)>,
        cv: Condvar,
        reason: StopReason,
    }

    impl BarrierReasonStop {
        fn new(reason: StopReason) -> Self {
            Self {
                state: Mutex::new((false, false)),
                cv: Condvar::new(),
                reason,
            }
        }

        fn wait_until_entered(&self) {
            let mut g = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            while !g.0 {
                g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
            }
        }

        fn release(&self) {
            let mut g = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            g.1 = true;
            self.cv.notify_all();
        }
    }

    impl Stop for BarrierReasonStop {
        fn check(&self) -> Result<(), StopReason> {
            let mut g = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            g.0 = true;
            self.cv.notify_all();
            while !g.1 {
                g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
            }
            Err(self.reason)
        }
    }

    let stale_stop = Arc::new(BarrierReasonStop::new(StopReason::TimedOut));
    let mut settings = Settings::default();
    settings.threads = 2;
    settings.max_frame_delay = 2;
    let mut decoder = Decoder::with_settings(settings).unwrap();
    decoder.set_stop(Some(Arc::clone(&stale_stop) as Arc<dyn Stop>));

    let mut pkt0 = Packet::new(KODIM03.to_vec()).unwrap();
    assert_eq!(
        decoder.send_packet(&mut pkt0).unwrap(),
        rav1d_safe::SendStatus::Accepted
    );

    // Wait until a worker has captured gen0 and entered `check()`.
    stale_stop.wait_until_entered();

    // Rotate to gen1 with a Cancelled stop before releasing stale gen0.
    let cancel_stop = Arc::new(ReasonAtPoll::new(1, StopReason::Cancelled));
    decoder.set_stop(Some(cancel_stop.clone()));
    stale_stop.release();

    // Submit two more frames so `send_packet(&mut pkt2)` waits on `fc[0]` to finish
    // and retire its accepted gen1 cancellation before we clear the pulse.
    let mut pkt1 = Packet::new(KODIM03.to_vec()).unwrap();
    assert_eq!(
        decoder.send_packet(&mut pkt1).unwrap(),
        rav1d_safe::SendStatus::Accepted
    );
    let mut pkt2 = Packet::new(KODIM03.to_vec()).unwrap();
    assert_eq!(
        decoder.send_packet(&mut pkt2).unwrap(),
        rav1d_safe::SendStatus::Accepted
    );
    assert!(cancel_stop.fired.load(Ordering::Acquire));

    decoder.set_pulse(None);
    decoder.end_input();
    match decoder.receive() {
        Err(e) => assert_eq!(*e.error(), Error::Cancelled(StopReason::Cancelled)),
        Ok(_) => panic!("accepted gen1 cancellation must surface on receive()"),
    }
}

#[derive(Default)]
struct PinnedState {
    fc0_worker_tid: Option<thread::ThreadId>,
    fc0_parked: bool,
    fc1_parked: bool,
    armed: bool,
    fired: bool,
}

#[derive(Clone)]
struct PinnedFc0OneShotTimeoutPulse {
    inner: how_far::SharedPulse,
    shared: Arc<(Mutex<PinnedState>, Condvar)>,
}

impl Stop for PinnedFc0OneShotTimeoutPulse {
    fn check(&self) -> Result<(), StopReason> {
        let tid = thread::current().id();
        let (lock, cv) = &*self.shared;
        let mut s = lock.lock().unwrap_or_else(PoisonError::into_inner);
        if s.armed && !s.fired {
            if s.fc0_worker_tid == Some(tid) {
                s.fired = true;
                cv.notify_all();
                return Err(StopReason::TimedOut);
            }
            while s.armed && !s.fired {
                s = cv.wait(s).unwrap_or_else(PoisonError::into_inner);
            }
        }
        Ok(())
    }

    fn may_stop(&self) -> bool {
        true
    }
}

impl how_far::Report for PinnedFc0OneShotTimeoutPulse {
    fn advance(&self, units: u64) {
        self.inner.advance(units);
        let tid = thread::current().id();
        let (lock, cv) = &*self.shared;
        let mut s = lock.lock().unwrap_or_else(PoisonError::into_inner);
        if s.fc0_worker_tid.is_none() {
            s.fc0_worker_tid = Some(tid);
            s.fc0_parked = true;
            cv.notify_all();
        } else if Some(tid) != s.fc0_worker_tid && !s.fc1_parked {
            s.fc1_parked = true;
            cv.notify_all();
        }
        while !s.armed {
            s = cv.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn may_report(&self) -> bool {
        true
    }
}

impl how_far::Pulse for PinnedFc0OneShotTimeoutPulse {
    fn record_issue(&self, error: how_far::PlanError) {
        self.inner.as_pulse().record_issue(error);
    }

    fn split(
        &self,
        execution: how_far::Execution,
        parts: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        self.inner.as_pulse().split(execution, parts)
    }

    fn start(&self) -> Result<(), how_far::PlanError> {
        self.inner.as_pulse().start()
    }

    fn set_total(&self, total: Total) -> Result<(), how_far::PlanError> {
        self.inner.as_pulse().set_total(total)
    }

    fn share(&self) -> Result<how_far::SharedPulse, how_far::PlanError> {
        Ok(how_far::SharedPulse::new(self.clone()))
    }
}

/// Submit 3 frames on a 2-slot frame-threaded decoder with `fc[0]`'s worker
/// pinned before `pkt1` is submitted so `fc[1]` cannot steal the one-shot
/// `TimedOut`. After `pkt2` finishes waiting on `fc[0]`, clears the pulse.
fn retire_pinned_fc0_timeout(decoder: &mut Decoder) -> PulseTree {
    let tree = PulseTree::new(
        Phase::new("pinned_fc0_timeout", Total::Unknown),
        Unstoppable,
    );
    let shared_state = Arc::new((Mutex::new(PinnedState::default()), Condvar::new()));
    let pulse = PinnedFc0OneShotTimeoutPulse {
        inner: how_far_along::Pulse::share(&tree).unwrap(),
        shared: Arc::clone(&shared_state),
    };
    decoder.share_pulse(&pulse).unwrap();

    let mut pkt0 = Packet::new(KODIM03.to_vec()).unwrap();
    assert_eq!(
        decoder.send_packet(&mut pkt0).unwrap(),
        rav1d_safe::SendStatus::Accepted
    );
    {
        let (lock, cv) = &*shared_state;
        let mut s = lock.lock().unwrap_or_else(PoisonError::into_inner);
        while !s.fc0_parked {
            s = cv.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
    }

    let mut pkt1 = Packet::new(KODIM03.to_vec()).unwrap();
    assert_eq!(
        decoder.send_packet(&mut pkt1).unwrap(),
        rav1d_safe::SendStatus::Accepted
    );
    {
        let (lock, cv) = &*shared_state;
        let mut s = lock.lock().unwrap_or_else(PoisonError::into_inner);
        while !s.fc1_parked {
            s = cv.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
        s.armed = true;
        cv.notify_all();
    }

    let mut pkt2 = Packet::new(KODIM03.to_vec()).unwrap();
    assert_eq!(
        decoder.send_packet(&mut pkt2).unwrap(),
        rav1d_safe::SendStatus::Accepted
    );
    assert!(
        shared_state
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .fired
    );

    decoder.set_pulse(None);
    tree
}

#[test]
fn frame_threaded_accepted_one_shot_timed_out_preserved_across_clear() {
    // Path 1: retired via `rav1d_submit_frame` (`cached_cancel_reason`), then
    // `set_pulse(None)` clears `latched_stop` before `receive()`.
    {
        let mut settings = Settings::default();
        settings.threads = 2;
        settings.max_frame_delay = 2;
        let mut decoder = Decoder::with_settings(settings).unwrap();
        let tree = retire_pinned_fc0_timeout(&mut decoder);

        decoder.end_input();
        match decoder.receive() {
            Err(e) => assert_eq!(*e.error(), Error::Cancelled(StopReason::TimedOut)),
            Ok(_) => panic!("accepted one-shot TimedOut must surface on receive()"),
        }
        drop(decoder);
        tree.finish(Outcome::Cancelled).unwrap();
    }

    // Path 2: drained directly by `drain_picture` on `receive()`.
    {
        let one_shot = Arc::new(OneShotReasonWorkerStop::new(1, StopReason::TimedOut));
        let mut settings = Settings::default();
        settings.threads = 2;
        settings.max_frame_delay = 2;
        let mut decoder = Decoder::with_settings(settings).unwrap();
        decoder.set_stop(Some(one_shot.clone()));

        let mut pkt0 = Packet::new(KODIM03.to_vec()).unwrap();
        assert_eq!(
            decoder.send_packet(&mut pkt0).unwrap(),
            rav1d_safe::SendStatus::Accepted
        );
        decoder.end_input();
        match decoder.receive() {
            Err(e) => assert_eq!(*e.error(), Error::Cancelled(StopReason::TimedOut)),
            Ok(_) => panic!("accepted one-shot TimedOut must surface during drain_picture"),
        }
        assert!(one_shot.fired.load(Ordering::Acquire));
    }
}

#[test]
fn single_threaded_same_token_reports_current_frame_reason_not_prior() {
    struct MutableReasonStop {
        reason: Mutex<StopReason>,
    }

    impl Stop for MutableReasonStop {
        fn check(&self) -> Result<(), StopReason> {
            Err(*self.reason.lock().unwrap_or_else(PoisonError::into_inner))
        }
    }

    let stop = Arc::new(MutableReasonStop {
        reason: Mutex::new(StopReason::TimedOut),
    });
    let mut decoder = Decoder::new().unwrap();
    decoder.set_stop(Some(Arc::clone(&stop) as Arc<dyn Stop>));

    match decoder.decode(KODIM03) {
        Err(e) => assert_eq!(*e.error(), Error::Cancelled(StopReason::TimedOut)),
        Ok(_) => panic!("first decode must stop with TimedOut"),
    }

    // Switch the same installed token to Cancelled without calling set_pulse or reset.
    *stop.reason.lock().unwrap_or_else(PoisonError::into_inner) = StopReason::Cancelled;
    match decoder.decode(KODIM03) {
        Err(e) => assert_eq!(*e.error(), Error::Cancelled(StopReason::Cancelled)),
        Ok(_) => panic!("second decode must stop with Cancelled"),
    }
}

#[test]
fn malformed_packet_returns_invalid_data_even_when_token_fires_or_prior_frame_timed_out() {
    struct AlwaysTimeoutStop;
    impl Stop for AlwaysTimeoutStop {
        fn check(&self) -> Result<(), StopReason> {
            Err(StopReason::TimedOut)
        }
    }

    // 1. Single-threaded: already-firing token must not mask malformed OBU InvalidData.
    {
        let mut decoder = Decoder::new().unwrap();
        decoder.set_stop(Some(Arc::new(AlwaysTimeoutStop)));
        let mut corrupt = Packet::new(vec![0xff; 64]).unwrap();
        match decoder.send_packet(&mut corrupt) {
            Err(e) => assert_eq!(*e.error(), Error::InvalidData),
            Ok(_) => panic!("malformed packet must return InvalidData"),
        }
    }

    // 2a. Frame-threaded with one-shot TimedOut retained in `latched_stop` (no
    // pulse replacement): after `receive()` drains the cancelled `fc[0]`,
    // `latched_stop` remains `Some(TimedOut)` and `send_packet` with corrupt
    // OBUs must still return `InvalidData`.
    {
        let one_shot = Arc::new(OneShotReasonWorkerStop::new(1, StopReason::TimedOut));
        let mut settings = Settings::default();
        settings.threads = 2;
        settings.max_frame_delay = 2;
        let mut decoder = Decoder::with_settings(settings).unwrap();
        decoder.set_stop(Some(one_shot.clone()));

        let mut pkt0 = Packet::new(KODIM03.to_vec()).unwrap();
        assert_eq!(
            decoder.send_packet(&mut pkt0).unwrap(),
            rav1d_safe::SendStatus::Accepted
        );
        let mut pkt1 = Packet::new(KODIM03.to_vec()).unwrap();
        assert_eq!(
            decoder.send_packet(&mut pkt1).unwrap(),
            rav1d_safe::SendStatus::Accepted
        );
        let mut pkt2 = Packet::new(KODIM03.to_vec()).unwrap();
        assert_eq!(
            decoder.send_packet(&mut pkt2).unwrap(),
            rav1d_safe::SendStatus::Accepted
        );
        assert!(one_shot.fired.load(Ordering::Acquire));

        match decoder.receive() {
            Err(e) => assert_eq!(*e.error(), Error::Cancelled(StopReason::TimedOut)),
            Ok(_) => panic!("expected Cancelled(TimedOut) from prior frame"),
        }

        // No set_stop / set_pulse / reset before submitting malformed OBU.
        let mut corrupt = Packet::new(vec![0xff; 64]).unwrap();
        match decoder.send_packet(&mut corrupt) {
            Err(e) => assert_eq!(*e.error(), Error::InvalidData),
            Ok(_) => panic!("malformed packet must return InvalidData"),
        }
    }

    // 2b. Frame-threaded with an always-firing sticky TimedOut token kept
    // installed (no pulse replacement): malformed `send_packet` still reports
    // `InvalidData` rather than `Cancelled`.
    {
        let sticky = Arc::new(ReasonAtPoll::new(1, StopReason::TimedOut));
        let mut settings = Settings::default();
        settings.threads = 2;
        settings.max_frame_delay = 2;
        let mut decoder = Decoder::with_settings(settings).unwrap();
        decoder.set_stop(Some(sticky.clone()));

        let mut pkt0 = Packet::new(KODIM03.to_vec()).unwrap();
        assert_eq!(
            decoder.send_packet(&mut pkt0).unwrap(),
            rav1d_safe::SendStatus::Accepted
        );
        let mut pkt1 = Packet::new(KODIM03.to_vec()).unwrap();
        assert_eq!(
            decoder.send_packet(&mut pkt1).unwrap(),
            rav1d_safe::SendStatus::Accepted
        );
        let mut pkt2 = Packet::new(KODIM03.to_vec()).unwrap();
        assert_eq!(
            decoder.send_packet(&mut pkt2).unwrap(),
            rav1d_safe::SendStatus::Accepted
        );
        assert!(sticky.fired.load(Ordering::Acquire));

        match decoder.receive() {
            Err(e) => assert_eq!(*e.error(), Error::Cancelled(StopReason::TimedOut)),
            Ok(_) => panic!("expected Cancelled(TimedOut) from prior frame"),
        }

        let mut corrupt = Packet::new(vec![0xff; 64]).unwrap();
        match decoder.send_packet(&mut corrupt) {
            Err(e) => assert_eq!(*e.error(), Error::InvalidData),
            Ok(_) => panic!("malformed packet must return InvalidData"),
        }
    }
}

#[test]
fn cancel_reason_surfaces_on_flush_and_clears_on_reset_ok_and_invalid_data() {
    // 1. `flush()` surfaces `Error::Cancelled(StopReason::TimedOut)` and resets cleanly.
    let mut settings = Settings::default();
    settings.threads = 2;
    settings.max_frame_delay = 2;
    let mut decoder = Decoder::with_settings(settings).unwrap();
    decoder.set_stop(Some(Arc::new(ReasonAtPoll::new(1, StopReason::TimedOut))));
    assert!(decoder.decode(KODIM03).unwrap().is_none());
    match decoder.flush() {
        Err(e) => assert_eq!(*e.error(), Error::Cancelled(StopReason::TimedOut)),
        Ok(_) => panic!("flush() must propagate Cancelled(TimedOut)"),
    }

    // After `flush()` reset and clearing stop, corrupt input reports `InvalidData`, not stale `Cancelled`.
    decoder.set_stop(None);
    let mut corrupt = Packet::new(vec![0xff; 64]).unwrap();
    match decoder.send_packet(&mut corrupt) {
        Err(e) => assert_eq!(*e.error(), Error::InvalidData),
        Ok(_) => panic!("corrupt OBU after flush() must return InvalidData"),
    }

    // 2. Non-cancel `InvalidData` error after `receive()` cancellation without `reset()` does not leak cancel reason.
    decoder.reset();
    let tree = retire_pinned_fc0_timeout(&mut decoder);
    match decoder.receive() {
        Err(e) => assert_eq!(*e.error(), Error::Cancelled(StopReason::TimedOut)),
        Ok(_) => panic!("expected Cancelled(TimedOut) on receive()"),
    }

    let mut corrupt = Packet::new(vec![0xff; 64]).unwrap();
    match decoder.send_packet(&mut corrupt) {
        Err(e) => assert_eq!(*e.error(), Error::InvalidData),
        Ok(_) => panic!("corrupt OBU must return InvalidData"),
    }

    // 3. `Ok(...)` call after cancel clears state and returns `NeedInput` / decodes cleanly after `reset()`.
    let mut single = Decoder::new().unwrap();
    single.set_stop(Some(Arc::new(ReasonAtPoll::new(1, StopReason::TimedOut))));
    match single.decode(KODIM03) {
        Err(e) => assert_eq!(*e.error(), Error::Cancelled(StopReason::TimedOut)),
        Ok(_) => panic!("expected Cancelled(TimedOut)"),
    }
    match single.receive() {
        Ok(ReceiveStatus::NeedInput) => {}
        Ok(_) => panic!("expected NeedInput"),
        Err(e) => panic!("unexpected error on receive(): {e:?}"),
    }
    single.set_stop(None);
    single.reset();
    let frames = decode_frames(&mut single, KODIM03).expect("clean decode after reset()");
    assert_eq!(frames.len(), 1);
    drop(decoder);
    tree.finish(Outcome::Cancelled).unwrap();
}
