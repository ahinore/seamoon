//! Queue between the renderer and the Web Workers that build terrain tiles and city cells.
//! JavaScript only ferries messages; without workers the renderer builds everything itself.

use std::collections::{HashSet, VecDeque};

use seamoon_core::jobs::{build_cell, build_tile, build_town, encode_cell, encode_tile, encode_town};
use seamoon_core::tiles::{BodyKind, TileKey};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum JobKind {
    Earth,
    Sea,
    Moon,
    Cell,
    /// The sheet of one settlement; the key is its L11 tile.
    Town,
}

impl JobKind {
    /// Built by the second worker, delivered one per frame.
    fn slow(self) -> bool {
        matches!(self, JobKind::Cell | JobKind::Town)
    }
}

const JOB_WORDS: usize = 6;
/// Kept short so that priorities stay fresh while the camera moves.
const MAX_TILES: usize = 12;
const MAX_CELLS: usize = 2;
const MAX_TOWNS: usize = 1;
const UPLOADS_PER_FRAME: usize = 5;

#[derive(Default)]
pub struct JobQueue {
    on: bool,
    pending: HashSet<(JobKind, TileKey)>,
    outbox: Vec<u32>,
    inbox: VecDeque<(JobKind, TileKey, Vec<u8>)>,
}

fn parse(job: &[u32]) -> (JobKind, TileKey, usize) {
    let kind = [JobKind::Earth, JobKind::Sea, JobKind::Moon, JobKind::Cell, JobKind::Town][job[0] as usize];
    (kind, TileKey { face: job[1] as u8, level: job[2] as u8, ix: job[3], iy: job[4] }, job[5] as usize)
}

impl JobQueue {
    pub fn is_async(&self) -> bool {
        self.on
    }

    pub fn set_async(&mut self, on: bool) {
        self.on = on;
        self.pending.clear();
        self.outbox.clear();
    }

    /// Ask for one build; ignored while it is already under way or the queue is full.
    pub fn request(&mut self, kind: JobKind, key: TileKey, res: usize) {
        let queued = self.pending.iter().filter(|p| if kind.slow() { p.0 == kind } else { !p.0.slow() }).count();
        let max = match kind {
            JobKind::Cell => MAX_CELLS,
            JobKind::Town => MAX_TOWNS,
            _ => MAX_TILES,
        };
        if queued < max && self.pending.insert((kind, key)) {
            self.outbox.extend_from_slice(&[kind as u32, key.face as u32, key.level as u32, key.ix, key.iy, res as u32]);
        }
    }

    pub fn take_outbox(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.outbox)
    }

    pub fn deliver(&mut self, job: &[u32], bytes: Vec<u8>) {
        let (kind, key, _) = parse(&job[..JOB_WORDS]);
        self.inbox.push_back((kind, key, bytes));
    }

    /// Results to upload this frame: a handful of tiles, or one cell or town.
    pub fn take_ready(&mut self) -> Vec<(JobKind, TileKey, Vec<u8>)> {
        let mut out = Vec::new();
        while let Some(r) = self.inbox.pop_front() {
            self.pending.remove(&(r.0, r.1));
            let slow = r.0.slow();
            out.push(r);
            if slow || out.len() >= UPLOADS_PER_FRAME {
                break;
            }
        }
        out
    }
}

/// Executed on a worker.
pub fn run(job: &[u32], mobile: bool) -> Vec<u8> {
    let (kind, key, res) = parse(job);
    let body = match kind {
        JobKind::Cell => return encode_cell(&build_cell(key, mobile)),
        // Nothing there: an empty sheet
        JobKind::Town => return encode_town(&build_town(key).unwrap_or_default()),
        JobKind::Earth => BodyKind::Earth,
        JobKind::Sea => BodyKind::Sea,
        JobKind::Moon => BodyKind::Moon,
    };
    encode_tile(&build_tile(body, key, res))
}
