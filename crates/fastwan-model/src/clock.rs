//! Step timing without a synchronize per step: fastvideo-rs's `StepClock`
//! (its `docs/perf/h3-denoise-graphs.md`, lever (a), "lazy step events").
//!
//! A step loop that syncs after every step only to time it leaves the GPU
//! idle while the host draws the next step's noise and queues its first
//! kernels. Here a backend marker is recorded after each step instead; a
//! step's time is the device time between two markers, reported once its
//! marker has completed (polled at the next step, never waited for), and the
//! last ones at [`StepClock::finish`]. The queued work is the same, so the
//! output is too. A backend without markers ([`Backend::mark`] `None`) and
//! `FASTWAN_STEP_SYNC=1` keep the old sync per step and host timing.

use std::time::Instant;

use fastwan_core::backend::{Backend, Mark};

pub struct StepClock {
    marks: Vec<Box<dyn Mark>>,
    reported: usize,
    /// Host timing with a sync per step (no markers, or forced).
    host: Option<Instant>,
}

impl StepClock {
    /// Start at the work queued so far.
    pub fn start<B: Backend>(be: &B) -> Self {
        let sync = std::env::var("FASTWAN_STEP_SYNC").is_ok_and(|v| v == "1");
        match (!sync).then(|| be.mark()).flatten() {
            Some(m) => Self {
                marks: vec![m],
                reported: 0,
                host: None,
            },
            None => {
                be.sync();
                Self {
                    marks: Vec::new(),
                    reported: 0,
                    host: Some(Instant::now()),
                }
            }
        }
    }

    /// Close the step just queued. Returns the steps `(index, seconds)` whose
    /// time is known now, in order, without waiting for the device.
    pub fn step<B: Backend>(&mut self, be: &B) -> Vec<(usize, f64)> {
        if let Some(t) = &mut self.host {
            be.sync();
            let secs = t.elapsed().as_secs_f64();
            *t = Instant::now();
            self.reported += 1;
            return vec![(self.reported - 1, secs)];
        }
        match be.mark() {
            Some(m) => self.marks.push(m),
            None => {
                // Not expected (a backend has markers or not), but stay correct.
                be.sync();
                self.host = Some(Instant::now());
                return self.poll(true);
            }
        }
        self.poll(false)
    }

    /// Wait for the queued steps and return the ones not reported yet.
    pub fn finish(&mut self) -> Vec<(usize, f64)> {
        self.poll(true)
    }

    fn poll(&mut self, wait: bool) -> Vec<(usize, f64)> {
        let mut out = Vec::new();
        while self.reported + 1 < self.marks.len() {
            let m = &self.marks[self.reported + 1];
            if !wait && !m.done() {
                break;
            }
            m.wait();
            let secs = m
                .secs_since(&*self.marks[self.reported])
                .unwrap_or(0.0)
                .max(0.0);
            out.push((self.reported, secs));
            self.reported += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// A marker whose completion the test controls.
    struct M(f64, Arc<AtomicBool>);
    impl Mark for M {
        fn done(&self) -> bool {
            self.1.load(Ordering::SeqCst)
        }
        fn wait(&self) {
            self.1.store(true, Ordering::SeqCst);
        }
        fn secs_since(&self, earlier: &dyn Mark) -> Option<f64> {
            earlier.as_any().downcast_ref::<M>().map(|e| self.0 - e.0)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn steps_are_reported_in_order_once_done_and_all_at_finish() {
        let flags: Vec<Arc<AtomicBool>> =
            (0..4).map(|_| Arc::new(AtomicBool::new(false))).collect();
        flags[0].store(true, Ordering::SeqCst);
        let mut c = StepClock {
            marks: vec![Box::new(M(0.0, flags[0].clone()))],
            reported: 0,
            host: None,
        };
        c.marks.push(Box::new(M(1.5, flags[1].clone())));
        assert!(c.poll(false).is_empty(), "step 0 not done yet");
        flags[1].store(true, Ordering::SeqCst);
        c.marks.push(Box::new(M(2.0, flags[2].clone())));
        assert_eq!(c.poll(false), vec![(0, 1.5)]);
        c.marks.push(Box::new(M(4.0, flags[3].clone())));
        assert_eq!(c.finish(), vec![(1, 0.5), (2, 2.0)]);
        assert!(c.finish().is_empty());
    }
}
