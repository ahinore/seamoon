//! Skins for living things: a body is a field of distances, and nets of rings are pressed onto it from inside.
//! The rows of the net stay in order, so the same body gives a fine net and a coarse one, and nets for bodies of
//! other proportions differ only by a shift of every vertex.

pub type P = [f32; 3];

pub fn add(a: P, b: P) -> P { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
pub fn sub(a: P, b: P) -> P { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
pub fn mul(a: P, k: f32) -> P { [a[0] * k, a[1] * k, a[2] * k] }
pub fn dot(a: P, b: P) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
pub fn cross(a: P, b: P) -> P { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
pub fn len(a: P) -> f32 { dot(a, a).sqrt() }
pub fn unit(a: P) -> P { mul(a, 1.0 / len(a).max(1e-9)) }
pub fn mix(a: f32, b: f32, t: f32) -> f32 { a + (b - a) * t }
pub fn mix3(a: P, b: P, t: f32) -> P { add(a, mul(sub(b, a), t)) }
pub fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Union that fills the crease between two bodies over a width of `k`.
pub fn join(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}
/// What both have in common, with a rounded edge.
pub fn meet(a: f32, b: f32, k: f32) -> f32 { -join(-a, -b, k) }

pub fn egg(p: P, c: P, r: P) -> f32 {
    let q = sub(p, c);
    let k0 = len([q[0] / r[0], q[1] / r[1], q[2] / r[2]]);
    let k1 = len([q[0] / (r[0] * r[0]), q[1] / (r[1] * r[1]), q[2] / (r[2] * r[2])]);
    if k1 < 1e-6 { -r[0].min(r[1]).min(r[2]) } else { k0 * (k0 - 1.0) / k1 }
}
/// Rod with round ends, `ra` thick at `a` and `rb` at `b`.
pub fn rod(p: P, a: P, b: P, ra: f32, rb: f32) -> f32 {
    let (pa, ba) = (sub(p, a), sub(b, a));
    let h = (dot(pa, ba) / dot(ba, ba)).clamp(0.0, 1.0);
    len(sub(pa, mul(ba, h))) - mix(ra, rb, h)
}
/// Rows `(at, values..)` read at `x`, eased from row to row.
pub fn table<const N: usize>(rows: &[(f32, [f32; N])], x: f32) -> [f32; N] {
    let k = rows.iter().position(|r| r.0 > x).unwrap_or(rows.len());
    if k == 0 || k == rows.len() {
        return rows[k.saturating_sub(1)].1;
    }
    let (a, b) = (&rows[k - 1], &rows[k]);
    let t = (x - a.0) / (b.0 - a.0);
    let t = mix(t, t * t * (3.0 - 2.0 * t), 0.5);
    std::array::from_fn(|i| mix(a.1[i], b.1[i], t))
}

/// Where a ring of the net starts from: rays leave `c` in the plane of `u` and `v`, tilted towards the third axis.
#[derive(Clone, Copy)]
pub struct Ring {
    pub c: P,
    pub u: P,
    pub v: P,
    pub tilt: f32,
    /// How far down its limb this is, see `Vert::joint`.
    pub joint: f32,
}

impl Ring {
    pub fn level(c: P, joint: f32) -> Ring { Ring { c, u: [1.0, 0.0, 0.0], v: [0.0, 0.0, 1.0], tilt: 0.0, joint } }
    /// Square to `d`, `v` as far ahead as can be.
    pub fn across(c: P, d: P, joint: f32) -> Ring {
        let d = unit(d);
        let u = unit(if d[2].abs() > 0.8 { cross(d, [0.0, 1.0, 0.0]) } else { cross([0.0, 0.0, 1.0], d) });
        let v = cross(d, u);
        Ring { c, u, v, tilt: 0.0, joint }
    }
    pub fn tilted(self, a: f32) -> Ring { Ring { tilt: a, ..self } }
    pub fn dir(&self, a: f32) -> P {
        let flat = add(mul(self.u, a.sin()), mul(self.v, a.cos()));
        add(mul(flat, self.tilt.cos()), mul(cross(self.u, self.v), -self.tilt.sin()))
    }
}

/// Rings around one point, from the top down.
pub fn globe(c: P, rows: usize, joint: f32) -> Vec<Ring> {
    (0..=rows).map(|j| Ring::level(c, joint).tilted((0.5 - j as f32 / rows as f32) * std::f32::consts::PI)).collect()
}

#[derive(Clone, Copy)]
pub struct Vert {
    pub p: P,
    pub n: P,
    /// Shift for the second and third proportions of the body.
    pub other: [P; 2],
    /// Along a limb: 0 on the trunk, 1 behind the first joint, 2 behind the second, 3 behind the third.
    pub joint: f32,
    /// Light that gets in between the folds, 0..1.
    pub open: f32,
}

#[derive(Clone)]
pub struct Net {
    pub verts: Vec<Vert>,
    pub indices: Vec<u16>,
}

type Field<'a> = &'a dyn Fn(P, usize) -> f32;

pub fn surface(f: Field, k: usize, c: P, d: P) -> P { let mut t = 0.0; march(f, k, c, d, &mut t) }

/// `near`: how far it was for the ray before, which saves most of the way.
fn march(f: Field, k: usize, c: P, d: P, near: &mut f32) -> P {
    let mut t = (*near - 0.012).max(0.0);
    if t > 0.0 && f(add(c, mul(d, t)), k) > -2e-4 {
        t = 0.0;
    }
    for _ in 0..60 {
        let q = f(add(c, mul(d, t)), k);
        if q > -2e-4 || t > 1.5 {
            break;
        }
        t += (-q * 0.95).max(4e-4);
    }
    *near = t;
    add(c, mul(d, t))
}

pub fn slope(f: Field, k: usize, p: P, e: f32) -> P {
    // Four corners of a cube tell the slope
    let mut n = [0.0; 3];
    for s in [[1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, 1.0f32]] {
        n = add(n, mul(s, f(add(p, mul(s, e)), k)));
    }
    unit(n)
}

/// Press a net of `segs` columns onto `part`. `whole` is all of the body: creases with the rest are smoothed after it.
/// `rings(k)` are for proportions `k`, 0 the usual ones; `lean` crowds the columns towards the front.
pub fn press(rings: &dyn Fn(usize) -> Vec<Ring>, segs: usize, lean: f32, part: Field, whole: Field, shapes: usize) -> Net {
    let sets: Vec<Vec<Ring>> = (0..shapes).map(rings).collect();
    let rows = sets[0].len();
    let mut verts = Vec::with_capacity(rows * segs);
    let mut near = [0.0; 3];
    for j in 0..rows {
        for i in 0..segs {
            let a = i as f32 / segs as f32 * std::f32::consts::TAU;
            let a = a - lean * a.sin();
            let mut at = |k: usize| {
                let r = &sets[k][j];
                let mut p = march(part, k, r.c, r.dir(a), &mut near[k]);
                for _ in 0..2 {
                    let d = whole(p, k);
                    if d > -2e-4 || d < -0.03 {
                        break;
                    }
                    p = add(p, mul(slope(whole, k, p, 2e-3), -d));
                }
                p
            };
            let p = at(0);
            let n = slope(whole, 0, p, 1.5e-3);
            let n = if whole(p, 0) < -0.012 { slope(part, 0, p, 1.5e-3) } else { n };
            let other = [1, 2].map(|k| if k < shapes { sub(at(k), p) } else { [0.0; 3] });
            let open = [0.02f32, 0.06].iter().map(|h| (whole(add(p, mul(n, *h)), 0) / h).clamp(0.0, 1.0)).sum::<f32>() * 0.5;
            verts.push(Vert { p, n, other, joint: sets[0][j].joint, open });
        }
    }
    let mut net = Net { verts, indices: Vec::new() };
    net.weave(0, rows, segs);
    net
}

impl Net {
    /// Triangles between rows of `segs` that close to a ring.
    pub fn weave(&mut self, first: usize, rows: usize, segs: usize) {
        for j in 0..rows - 1 {
            for i in 0..segs {
                let i2 = (i + 1) % segs;
                let at = |j: usize, i: usize| (first + j * segs + i) as u16;
                self.face(at(j, i), at(j, i2), at(j + 1, i));
                self.face(at(j, i2), at(j + 1, i2), at(j + 1, i));
            }
        }
    }

    /// Adds a triangle the right way round, or not at all if it has no size.
    pub fn face(&mut self, a: u16, b: u16, c: u16) {
        let [x, y, z] = [a, b, c].map(|k| self.verts[k as usize]);
        let n = cross(sub(y.p, x.p), sub(z.p, x.p));
        if len(n) < 1e-9 {
            return;
        }
        if dot(n, add(x.n, add(y.n, z.n))) > 0.0 { self.indices.extend([a, b, c]) } else { self.indices.extend([a, c, b]) }
    }

    /// Box with round edges of radius `r`, turned and moved by `place`.
    pub fn boxy(half: P, r: f32, n: usize, joint: f32, place: &dyn Fn(P) -> P) -> Net {
        let mut net = Net { verts: Vec::new(), indices: Vec::new() };
        let zero = place([0.0; 3]);
        for axis in 0..3 {
            for s in [-1.0f32, 1.0] {
                let first = net.verts.len();
                for j in 0..=n {
                    for i in 0..=n {
                        // Rows close to the edges, where it is round
                        let g = |k: usize| {
                            let t = k as f32 / n as f32 * 2.0 - 1.0;
                            t.signum() * (1.0 - (1.0 - t.abs()).powf(1.6))
                        };
                        let mut q = [0.0; 3];
                        q[axis] = s;
                        q[(axis + 1) % 3] = g(i);
                        q[(axis + 2) % 3] = g(j);
                        let q: P = std::array::from_fn(|k| q[k] * half[k]);
                        let inner: P = std::array::from_fn(|k| q[k].clamp(r - half[k], half[k] - r));
                        let d = unit(sub(q, inner));
                        let p = add(inner, mul(d, r));
                        net.verts.push(Vert { p: place(p), n: unit(sub(place(d), zero)), other: [[0.0; 3]; 2], joint, open: 1.0 });
                    }
                }
                for j in 0..n {
                    for i in 0..n {
                        let at = |i: usize, j: usize| (first + j * (n + 1) + i) as u16;
                        net.face(at(i, j), at(i + 1, j), at(i, j + 1));
                        net.face(at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                    }
                }
            }
        }
        net
    }
}
