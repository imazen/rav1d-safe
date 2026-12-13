//! Progress and cancellation through `how_far::Pulse`.
//!
//! These tests decode a real frame and use wall-clock cancellation latency, so
//! they follow `tests/cancellation.rs` in requiring release codegen.
//!
//! Run: cargo test --release --test pulse

#[cfg(debug_assertions)]
compile_error!("pulse tests require release mode: cargo test --release");

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use enough::{Stop, StopReason};
use how_far_along::{Outcome, Phase, PulseTree, Total, Unstoppable};
use rav1d_safe::{Decoder, Error, Frame, Planes, Settings};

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
    fire_at: u64,
    polls: AtomicU64,
    fired_nanos: AtomicU64,
}

impl FireAtPoll {
    fn new(fire_at: u64) -> (Self, Arc<FireAtPollState>) {
        let state = Arc::new(FireAtPollState {
            started: Instant::now(),
            fire_at,
            polls: AtomicU64::new(0),
            fired_nanos: AtomicU64::new(0),
        });
        (Self(state.clone()), state)
    }
}

impl Stop for FireAtPoll {
    fn check(&self) -> Result<(), StopReason> {
        let poll = self.0.polls.fetch_add(1, Ordering::AcqRel) + 1;
        if poll < self.0.fire_at {
            return Ok(());
        }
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
        Err(error) => assert_eq!(error.error(), &Error::Cancelled),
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
