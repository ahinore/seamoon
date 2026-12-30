//! Queue between the renderer and the Web Workers that build terrain tiles and city cells.
//! JavaScript only ferries messages; without workers the renderer builds everything itself.

use std::collections::VecDeque;
use seamoon_core::quick::HashMap;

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
    /// The next state of the air that clouds are taken from.
    Air,
    /// A tree as splats; the key's `ix` and `iy` are shape and variant.
    Splats,
    /// The net of an animal; the key's `ix` and `iy` are kind and fineness.
    Creature,
    /// The settlements of a square of land, see `settlement::survey_block`.
    Survey,
    /// A building one can enter. What it is like comes along in the words behind the key.
    Hero,
    /// What stands in a cell of the unknown people, see `ruin_key`.
    Ruin,
}

impl JobKind {
    /// Built by the slower workers, delivered one per frame.
    fn slow(self) -> bool {
        matches!(self, JobKind::Cell | JobKind::Town | JobKind::Air | JobKind::Splats | JobKind::Creature | JobKind::Survey | JobKind::Hero | JobKind::Ruin)
    }
}

/// Kind, key and fineness, then what only some kinds need. `main.ts` knows this number too.
const JOB_WORDS: usize = 20;
pub type Extra = [u32; JOB_WORDS - 6];
/// Kept short so that priorities stay fresh while the camera moves.
const MAX_TILES: usize = 12;
/// For each worker that builds them.
const MAX_CELLS: usize = 2;
const MAX_TOWNS: usize = 1;
const MAX_SURVEYS: usize = 2;
const UPLOADS_PER_FRAME: usize = 5;

#[derive(Default)]
pub struct JobQueue {
    on: bool,
    builders: usize,
    /// What is under way, and whether it is only needed later.
    pending: HashMap<(JobKind, TileKey), bool>,
    outbox: Vec<u32>,
    inbox: VecDeque<(JobKind, TileKey, Vec<u8>)>,
}

fn parse(job: &[u32]) -> (JobKind, TileKey, usize) {
    let kind = [JobKind::Earth, JobKind::Sea, JobKind::Moon, JobKind::Cell, JobKind::Town, JobKind::Air, JobKind::Splats, JobKind::Creature, JobKind::Survey, JobKind::Hero, JobKind::Ruin][job[0] as usize];
    (kind, TileKey { face: job[1] as u8, level: job[2] as u8, ix: job[3], iy: job[4] }, job[5] as usize)
}

impl JobQueue {
    pub fn is_async(&self) -> bool {
        self.on
    }

    /// `builders` workers build cells.
    pub fn set_async(&mut self, on: bool, builders: usize) {
        self.on = on;
        self.builders = builders;
        seamoon_core::settlement::leave_to_others(on);
        self.pending.clear();
        self.outbox.clear();
    }

    /// Ask for one build; ignored while it is already under way or the queue is full.
    pub fn request(&mut self, kind: JobKind, key: TileKey, res: usize) {
        let queued = self.pending.iter().filter(|(p, later)| if kind.slow() { p.0 == kind } else { !p.0.slow() && !**later }).count();
        let max = match kind {
            JobKind::Cell => MAX_CELLS * self.builders,
            JobKind::Ruin | JobKind::Town | JobKind::Air | JobKind::Splats | JobKind::Creature => MAX_TOWNS,
            JobKind::Survey | JobKind::Hero => MAX_SURVEYS,
            // What only flies past must not hold up the goal
            _ if self.pending.values().any(|later| *later) => MAX_TILES / 3,
            _ => MAX_TILES,
        };
        if queued < max {
            self.push(kind, key, res, false, [0; JOB_WORDS - 6]);
        }
    }

    /// The same for a building. Is it, or was it already, on its way?
    pub fn request_hero(&mut self, key: TileKey, like: Extra) -> bool {
        if self.pending.keys().filter(|p| p.0 == JobKind::Hero).count() < MAX_SURVEYS {
            self.push(JobKind::Hero, key, 0, false, like);
        }
        self.pending.contains_key(&(JobKind::Hero, key))
    }

    /// Ask for the cell somebody stands in, however long the queue is.
    pub fn request_first(&mut self, key: TileKey) {
        self.push(JobKind::Cell, key, 0, false, [0; JOB_WORDS - 6]);
    }

    /// Ask for something needed only later, next to what is needed now.
    pub fn request_ahead(&mut self, kind: JobKind, key: TileKey, res: usize) {
        if kind.slow() {
            self.request(kind, key, res);
        } else if self.pending.values().filter(|later| **later).count() < MAX_TILES {
            self.push(kind, key, res, true, [0; JOB_WORDS - 6]);
        }
    }

    fn push(&mut self, kind: JobKind, key: TileKey, res: usize, later: bool, extra: Extra) {
        if let std::collections::hash_map::Entry::Vacant(e) = self.pending.entry((kind, key)) {
            e.insert(later);
            self.outbox.extend_from_slice(&[kind as u32, key.face as u32, key.level as u32, key.ix, key.iy, res as u32]);
            self.outbox.extend_from_slice(&extra);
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
            // A few lines in a table
            let slow = r.0.slow() && !matches!(r.0, JobKind::Survey | JobKind::Ruin);
            out.push(r);
            if slow || out.len() >= UPLOADS_PER_FRAME {
                break;
            }
        }
        out
    }
}

pub fn ruin_key(id: seamoon_core::ruins::RuinId) -> TileKey {
    let c = id.c.map(|v| (v + 0x8000) as u32);
    TileKey { face: id.moon as u8, level: 0, ix: c[0] | c[1] << 16, iy: c[2] }
}

pub fn ruin_id(k: TileKey) -> seamoon_core::ruins::RuinId {
    seamoon_core::ruins::RuinId { moon: k.face == 1, c: [k.ix & 0xffff, k.ix >> 16, k.iy].map(|v| v as i32 - 0x8000) }
}

/// Executed on a worker.
pub fn run(job: &[u32], mobile: bool) -> Vec<u8> {
    if mobile {
        // The grid of the ground as phones draw it, see `renderer`
        seamoon_core::tiles::set_corners(21);
    }
    let (kind, key, res) = parse(job);
    let body = match kind {
        JobKind::Cell => return encode_cell(&build_cell(key, mobile)),
        // Nothing there: an empty sheet
        JobKind::Town => return encode_town(&build_town(key).unwrap_or_default()),
        JobKind::Survey => return seamoon_core::jobs::encode_survey(&seamoon_core::settlement::survey_block(key)),
        JobKind::Ruin => return seamoon_core::jobs::encode_ruin(seamoon_core::ruins::get(ruin_id(key)).map(|r| *r)),
        JobKind::Hero => {
            seamoon_core::room_things::set_light(mobile);
            return crate::gpu_scatter::hero_mesh(key, &job[6..]);
        }
        JobKind::Air => return next_air(),
        JobKind::Splats => return splats(key),
        JobKind::Creature => return crate::gpu_creatures::encode(key),
        JobKind::Earth => BodyKind::Earth,
        JobKind::Sea => BodyKind::Sea,
        JobKind::Moon => BodyKind::Moon,
    };
    encode_tile(&build_tile(body, key, res))
}

pub fn splats(key: TileKey) -> Vec<u8> {
    use seamoon_core::{splats, trees};
    // Of trees the photographs come behind
    splats::bytes(&match trees::ALL.get(key.ix as usize) {
        Some(s) => {
            let all = splats::tree(*s, key.iy as usize);
            let mut out = splats::bytes(&all);
            out.extend(splats::photographs(&all));
            return out;
        }
        None => match key.iy {
            v @ 0..4 => splats::undergrowth(v as usize),
            v @ 4..12 => splats::wild(v as usize - 4),
            v => {
                use seamoon_core::splat_things::{thing, KINDS, THINGS};
                let v = (v as usize - 12).min(THINGS.len() * KINDS - 1);
                thing(THINGS[v / KINDS], v % KINDS)
            }
        },
    })
}

/// The air lives on the worker that is asked for it. The first answer brings the billows along.
fn next_air() -> Vec<u8> {
    use seamoon_core::convection::{grain, Air};
    thread_local!(static AIR: std::cell::RefCell<Option<Air>> = const { std::cell::RefCell::new(None) });
    AIR.with(|a| match &mut *a.borrow_mut() {
        Some(air) => {
            air.step();
            air.surplus()
        }
        none => {
            let air = none.insert(Air::new(7));
            [air.surplus(), grain()].concat()
        }
    })
}
