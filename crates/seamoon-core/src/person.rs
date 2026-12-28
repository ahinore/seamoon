//! What people look like: one mesh holds every garment, hair style and bag, and a packed code per person picks
//! which of them are drawn and in which colours (`PERSON_GLSL` in the web crate reads it).

use crate::living_city::VoxelActorBuilder;

/// Vertex flags of the mesh: trunk and head, then the swinging limbs.
const TRUNK: f32 = -20.0;
const ARM_L: f32 = -21.0;
const ARM_R: f32 = -22.0;
const LEG_L: f32 = -23.0;
const LEG_R: f32 = -24.0;

/// Materials, resolved per person in the shader.
const SKIN: f32 = 0.0;
const HAIR: f32 = 1.0;
const TOP: f32 = 2.0;
const BOTTOM: f32 = 3.0;
const SHOE: f32 = 4.0;
const ACCENT: f32 = 5.0;
const EYE: f32 = 6.0;
/// Bare below a skirt or shorts.
const SHIN: f32 = 7.0;
/// Bare below short sleeves.
const FOREARM: f32 = 8.0;

/// Shown always, or only with some options of a feature: `feature * 32 + bit mask of the options`.
const ALWAYS: f32 = 0.0;
const fn when(feature: u32, mask: u32) -> f32 {
    (feature * 32 + mask) as f32
}
const F_HAIR: u32 = 1;
const F_LEGS: u32 = 2;
const F_HAT: u32 = 3;
const F_BAG: u32 = 4;
const F_SUIT: u32 = 5;

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Look {
    pub top: [f32; 3],
    /// See `pack`; a whole number below 2^24, so exact in an `f32`.
    pub code: f32,
    /// 1 for the 1.74 m of the mesh.
    pub height: f32,
}

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Style {
    /// 0..=5 from light to dark.
    pub skin: u32,
    /// Black, dark brown, brown, blond, red, grey, white, dyed.
    pub hair_colour: u32,
    /// Short, long, tied up, shaved, bob.
    pub hair: u32,
    /// Navy, black, blue jeans, grey, khaki, brown, white, wine.
    pub bottom: u32,
    /// Trousers, skirt, shorts.
    pub legs: u32,
    /// None, cap, woollen hat, straw hat.
    pub hat: u32,
    /// None, rucksack, shoulder bag, briefcase.
    pub bag: u32,
    pub short_sleeves: bool,
    /// Slim to stout, 0..=3.
    pub build: u32,
    /// Build and features of a woman.
    pub woman: bool,
}

impl Style {
    pub fn pack(&self) -> f32 {
        (self.skin | self.hair_colour << 3 | self.hair << 6 | self.bottom << 9 | self.legs << 12 | self.hat << 14
            | self.bag << 16 | (self.short_sleeves as u32) << 18 | self.build << 19 | (self.woman as u32) << 23) as f32
    }
}

const SUITS: [([f32; 3], u32); 4] = [([0.10, 0.13, 0.24], 0), ([0.07, 0.07, 0.09], 1), ([0.30, 0.31, 0.34], 3), ([0.42, 0.33, 0.24], 5)];
const TOPS: [[f32; 3]; 14] = [
    [0.80, 0.16, 0.15], [0.14, 0.38, 0.78], [0.14, 0.52, 0.30], [0.90, 0.68, 0.12], [0.88, 0.88, 0.86], [0.55, 0.22, 0.62],
    [0.88, 0.40, 0.12], [0.15, 0.17, 0.21], [0.93, 0.56, 0.66], [0.36, 0.66, 0.80], [0.44, 0.46, 0.24], [0.62, 0.50, 0.36],
    [0.10, 0.52, 0.54], [0.52, 0.54, 0.58],
];

/// Dress a person. `worker` goes to work by day, `child` is small.
pub fn dress(seed: u32, worker: bool, child: bool) -> Look {
    let mut r = seed ^ 0x9e37_79b9;
    let mut pick = |n: u32| {
        r = (r ^ (r >> 15)).wrapping_mul(0x2c1b_3c6d);
        r = (r ^ (r >> 12)).wrapping_mul(0x297a_2d39);
        r ^= r >> 15;
        ((r as u64 * n as u64) >> 32) as u32
    };
    let mut s = Style {
        skin: [0, 0, 1, 1, 1, 2, 2, 3, 4, 5][pick(10) as usize],
        hair_colour: [0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 7][pick(12) as usize],
        build: [0, 1, 1, 1, 2, 2, 3][pick(7) as usize],
        ..Default::default()
    };
    let womanly = pick(2) == 0;
    s.woman = womanly;
    s.hair = if womanly { [1, 1, 2, 4, 0][pick(5) as usize] } else { [0, 0, 0, 0, 3, 1][pick(6) as usize] };
    let mut top = TOPS[pick(TOPS.len() as u32) as usize];
    s.bottom = pick(8);
    s.legs = if womanly { [0, 0, 1, 1, 2][pick(5) as usize] } else { [0, 0, 0, 0, 2][pick(5) as usize] };
    s.short_sleeves = pick(3) == 0;
    s.hat = [0, 0, 0, 0, 0, 1, 1, 2, 3][pick(9) as usize];
    s.bag = [0, 0, 1, 1, 2][pick(5) as usize];
    let mut height = if womanly { 0.90 } else { 0.96 } + pick(100) as f32 * 0.0011;
    if child {
        height = 0.60 + pick(100) as f32 * 0.0018;
        s.build = pick(2);
        s.bag = pick(2);
        s.hat = pick(2);
    } else if worker && pick(5) < 2 {
        // Dressed for the office
        let (t, b) = SUITS[pick(4) as usize];
        (top, s.bottom, s.short_sleeves, s.hat) = (t, b, false, 0);
        s.legs = (womanly && pick(2) == 0) as u32;
        s.bag = [3, 3, 2, 0][pick(4) as usize];
    } else if pick(6) == 0 {
        // Getting on in years
        s.hair_colour = 5 + pick(2);
        height *= 0.96;
    }
    Look { top, code: s.pack(), height }
}

/// Working clothes for the fields (straw hat) or the boats (cap, yellow oilskins).
pub fn work_clothes(l: Look, at_sea: bool) -> Look {
    let bits = l.code as u32 & !(0b11 << 14) & !(0b11 << 16) & !(0b11 << 12);
    Look {
        top: if at_sea { [0.90, 0.70, 0.10] } else { l.top },
        code: (bits | if at_sea { 1 } else { 3 } << 14) as f32,
        height: l.height,
    }
}

/// Added to `Look::code` of somebody in a lit room.
pub const INDOORS: f32 = 2097152.0;

/// Added to `Look::code` of somebody out in the vacuum: a helmet and a suit over everything.
pub const SUIT: f32 = 4194304.0;

/// The player on foot: a red jacket, jeans, a cap and a rucksack.
pub fn player_look() -> Look {
    let s = Style { skin: 1, hair_colour: 1, hair: 0, bottom: 2, legs: 0, hat: 1, bag: 1, short_sleeves: false, build: 1, woman: false };
    Look { top: [0.86, 0.15, 0.13], code: s.pack(), height: 1.0 }
}

/// Everything anybody may wear. The colour of a vertex is `(shade, when shown, material)`.
pub fn build_person() -> (Vec<f32>, Vec<u16>) {
    let mut b = VoxelActorBuilder::new();
    let mut add = |x: (f32, f32), y: (f32, f32), z: (f32, f32), shade: f32, shown: f32, material: f32, flag: f32| {
        b.add_box(x.0, x.1, y.0, y.1, z.0, z.1, [shade, shown, material], flag);
    };
    // Head, neck, face
    add((-0.125, 0.125), (1.44, 1.70), (-0.13, 0.13), 1.0, ALWAYS, SKIN, TRUNK);
    add((-0.06, 0.06), (1.38, 1.46), (-0.06, 0.06), 0.9, ALWAYS, SKIN, TRUNK);
    add((-0.022, 0.022), (1.53, 1.58), (0.13, 0.155), 0.94, ALWAYS, SKIN, TRUNK);
    for x in [-0.062f32, 0.062] {
        add((x - 0.02, x + 0.02), (1.58, 1.62), (0.128, 0.134), 1.0, ALWAYS, EYE, TRUNK);
    }
    // Hair: crown for all but the shaved, then the back and sides by style
    let hair = |mask| when(F_HAIR, mask);
    add((-0.138, 0.138), (1.655, 1.755), (-0.145, 0.14), 1.0, hair(0b10111), HAIR, TRUNK);
    add((-0.138, 0.138), (1.54, 1.67), (-0.145, -0.04), 0.94, hair(0b10111), HAIR, TRUNK);
    add((-0.130, 0.130), (1.66, 1.71), (-0.135, 0.132), 0.9, hair(0b01000), HAIR, TRUNK);
    add((-0.150, 0.150), (1.18, 1.68), (-0.175, -0.07), 0.92, hair(0b00010), HAIR, TRUNK);
    add((-0.152, 0.152), (1.44, 1.70), (-0.165, 0.045), 0.95, hair(0b10010), HAIR, TRUNK);
    add((-0.055, 0.055), (1.64, 1.76), (-0.245, -0.14), 0.9, hair(0b00100), HAIR, TRUNK);
    add((-0.040, 0.040), (1.36, 1.66), (-0.225, -0.155), 0.88, hair(0b00100), HAIR, TRUNK);
    // Hats
    let hat = |mask| when(F_HAT, mask);
    add((-0.150, 0.150), (1.68, 1.80), (-0.158, 0.152), 1.0, hat(0b0110), ACCENT, TRUNK);
    add((-0.120, 0.120), (1.675, 1.70), (0.15, 0.27), 0.8, hat(0b0010), ACCENT, TRUNK);
    add((-0.156, 0.156), (1.64, 1.70), (-0.164, 0.158), 0.78, hat(0b0100), ACCENT, TRUNK);
    add((-0.29, 0.29), (1.685, 1.71), (-0.29, 0.29), 1.0, hat(0b1000), ACCENT, TRUNK);
    add((-0.145, 0.145), (1.71, 1.83), (-0.145, 0.145), 0.92, hat(0b1000), ACCENT, TRUNK);
    // Trunk: chest, waist, hips
    add((-0.215, 0.215), (1.10, 1.40), (-0.125, 0.125), 1.0, ALWAYS, TOP, TRUNK);
    add((-0.190, 0.190), (0.84, 1.10), (-0.115, 0.115), 0.97, ALWAYS, TOP, TRUNK);
    add((-0.195, 0.195), (0.74, 0.86), (-0.12, 0.12), 0.92, ALWAYS, BOTTOM, TRUNK);
    add((-0.215, 0.215), (0.62, 0.80), (-0.155, 0.155), 1.0, when(F_LEGS, 0b010), BOTTOM, TRUNK);
    add((-0.240, 0.240), (0.44, 0.63), (-0.195, 0.195), 0.94, when(F_LEGS, 0b010), BOTTOM, TRUNK);
    // Limbs; opposite arm and leg swing together
    for (side, arm, leg) in [(-1.0f32, ARM_L, LEG_L), (1.0, ARM_R, LEG_R)] {
        let x = |a: f32, b: f32| if side < 0.0 { (-b, -a) } else { (a, b) };
        add(x(0.215, 0.325), (1.10, 1.385), (-0.062, 0.062), 0.95, ALWAYS, TOP, arm);
        add(x(0.222, 0.318), (0.85, 1.10), (-0.052, 0.052), 0.95, ALWAYS, FOREARM, arm);
        add(x(0.228, 0.312), (0.76, 0.85), (-0.048, 0.055), 1.0, ALWAYS, SKIN, arm);
        add(x(0.015, 0.180), (0.42, 0.78), (-0.088, 0.088), 0.96, ALWAYS, BOTTOM, leg);
        add(x(0.028, 0.168), (0.08, 0.42), (-0.074, 0.074), 0.94, ALWAYS, SHIN, leg);
        add(x(0.022, 0.174), (0.0, 0.09), (-0.085, 0.165), 1.0, ALWAYS, SHOE, leg);
    }
    // Bags
    let bag = |mask| when(F_BAG, mask);
    add((-0.155, 0.155), (0.92, 1.36), (-0.29, -0.125), 1.0, bag(0b0010), ACCENT, TRUNK);
    add((-0.115, 0.115), (0.95, 1.14), (-0.33, -0.29), 0.82, bag(0b0010), ACCENT, TRUNK);
    for x in [-0.13f32, 0.13] {
        add((x - 0.022, x + 0.022), (0.98, 1.405), (0.122, 0.138), 0.8, bag(0b0010), ACCENT, TRUNK);
    }
    add((0.325, 0.42), (0.72, 0.96), (-0.15, 0.15), 1.0, bag(0b0100), ACCENT, TRUNK);
    add((0.335, 0.355), (0.96, 1.40), (-0.02, 0.02), 0.8, bag(0b0100), ACCENT, TRUNK);
    add((0.235, 0.305), (0.44, 0.72), (-0.20, 0.20), 0.5, bag(0b1000), ACCENT, ARM_R);
    add((0.255, 0.285), (0.72, 0.77), (-0.05, 0.05), 0.4, bag(0b1000), ACCENT, ARM_R);
    // Space suit: helmet with a visor, life support on the back, its hoses and controls
    let suit = when(F_SUIT, 0b10);
    add((-0.205, 0.205), (1.47, 1.80), (-0.215, 0.195), 1.0, suit, TOP, TRUNK);
    add((-0.165, 0.165), (1.80, 1.86), (-0.175, 0.155), 0.96, suit, TOP, TRUNK);
    add((-0.160, 0.160), (1.51, 1.77), (0.195, 0.222), 1.0, suit, EYE, TRUNK);
    add((-0.175, 0.175), (1.40, 1.48), (-0.18, 0.17), 0.8, suit, ACCENT, TRUNK);
    add((-0.200, 0.200), (0.90, 1.44), (-0.33, -0.12), 0.93, suit, TOP, TRUNK);
    add((-0.120, 0.120), (1.02, 1.30), (-0.355, -0.33), 0.9, suit, ACCENT, TRUNK);
    add((-0.110, 0.110), (1.12, 1.28), (0.125, 0.175), 0.85, suit, ACCENT, TRUNK);
    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn people_look_different() {
        let mut looks: Vec<(u32, [u32; 3])> = (0..400).map(|i| {
            let l = dress(i * 7919, i % 2 == 0, i % 9 == 0);
            assert!(l.code >= 0.0 && l.code < (1 << 24) as f32 && l.code.fract() == 0.0);
            assert!((0.55..1.1).contains(&l.height));
            (l.code as u32, l.top.map(f32::to_bits))
        }).collect();
        looks.sort();
        looks.dedup();
        assert!(looks.len() > 370, "only {} of 400 differ", looks.len());
        let (v, i) = build_person();
        assert!(i.iter().all(|&k| (k as usize) < v.len() / crate::living_city::ACTOR_VERTEX_STRIDE));
    }
}
