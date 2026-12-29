//! Shapes of the ship, the submarine and the spaceship. +Z is ahead, +Y up. Moving parts have flags of their own, see
//! `CRAFT_GLSL` in the shaders: -13 propeller, -14 landing legs, -15 ramp, -18 sliding door, -19 hatch (-16 and -17
//! are the doors of the car and the plane).

use crate::living_city::VoxelActorBuilder;

type Ring = Vec<[f32; 2]>;
type P = [f32; 3];
/// Points of a curved skin, ring after ring.
type Net = Vec<Vec<P>>;

const WHITE: [f32; 3] = [0.92, 0.94, 0.96];
const DARK: [f32; 3] = [0.13, 0.15, 0.18];
const STEEL: [f32; 3] = [0.62, 0.65, 0.69];
const GLASS: [f32; 3] = [0.10, 0.20, 0.30];
const TINT: [f32; 3] = [1.0; 3];
const LAMP: [f32; 3] = [1.0, 0.95, 0.82];

/// The second field: with curved skins, rounded edges and round posts instead of flat faces.
struct Shape(VoxelActorBuilder, bool);

impl Shape {
    fn block(&mut self, x: (f32, f32), y: (f32, f32), z: (f32, f32), c: [f32; 3], flag: f32) {
        if !self.1 {
            return self.0.add_box(x.0, x.1, y.0, y.1, z.0, z.1, c, flag);
        }
        let d = [x.1 - x.0, y.1 - y.0, z.1 - z.0];
        let mid = [(x.0 + x.1) * 0.5, (y.0 + y.1) * 0.5, (z.0 + z.1) * 0.5];
        let long = if d[0] >= d[1] && d[0] >= d[2] { 0 } else if d[1] >= d[2] { 1 } else { 2 };
        let (p, q) = ((long + 1) % 3, (long + 2) % 3);
        if flag == 3.0 && d[2] < 0.1 {
            // Glow of a drive
            let a = [mid[0], mid[1], z.0];
            self.tube(a, [mid[0], mid[1], z.1], (d[0].min(d[1]) * 0.5, d[0].min(d[1]) * 0.5), 20, c, flag);
        } else if d[p].max(d[q]) < 0.29 && d[p].max(d[q]) < 1.6 * d[p].min(d[q]) && d[long] > 3.0 * d[p].max(d[q]) {
            let (mut a, mut b) = (mid, mid);
            a[long] -= d[long] * 0.5;
            b[long] += d[long] * 0.5;
            let r = (d[p] + d[q]) * 0.25;
            self.tube(a, b, (r, r), if r > 0.06 { 12 } else { 6 }, c, flag);
        } else {
            self.soft(mid, d.map(|v| v * 0.5), c, flag);
        }
    }

    /// A box with rounded edges.
    fn soft(&mut self, m: [f32; 3], h: [f32; 3], c: [f32; 3], flag: f32) {
        let e = (h[0].min(h[1]).min(h[2]) * 0.45).min(0.07);
        let unit = |k: usize, s: f32| std::array::from_fn(|i| if i == k { s } else { 0.0 });
        // Corner of the face across `k`
        let at = |k: usize, s: [f32; 3]| -> [f32; 3] { std::array::from_fn(|i| m[i] + s[i] * (h[i] - if i == k { 0.0 } else { e })) };
        for k in 0..3 {
            let (p, q) = ((k + 1) % 3, (k + 2) % 3);
            let sign = |a: f32, b: f32, d: f32| { let mut s = [0.0; 3]; s[k] = a; s[p] = b; s[q] = d; s };
            for a in [-1.0f32, 1.0] {
                let n: [f32; 3] = unit(k, a);
                crate::herd::face(&mut self.0, [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(b, d)| (at(k, sign(a, b, d)), n)), c, flag);
                for b in [-1.0f32, 1.0] {
                    let o: [f32; 3] = unit(p, b);
                    crate::herd::face(&mut self.0, [(at(k, sign(a, b, -1.0)), n), (at(k, sign(a, b, 1.0)), n), (at(p, sign(a, b, 1.0)), o), (at(p, sign(a, b, -1.0)), o)], c, flag);
                    if k == 0 {
                        for d in [-1.0f32, 1.0] {
                            let s = sign(a, b, d);
                            let v = (at(2, s), unit(2, d));
                            crate::herd::face(&mut self.0, [(at(0, s), n), (at(1, s), o), v, v], c, flag);
                        }
                    }
                }
            }
        }
    }

    /// A round bar or cone from `a` to `b` with closed ends.
    fn tube(&mut self, a: [f32; 3], b: [f32; 3], r: (f32, f32), n: usize, c: [f32; 3], flag: f32) {
        let d: [f32; 3] = std::array::from_fn(|i| b[i] - a[i]);
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let d = d.map(|v| v / l);
        let u = if d[1].abs() < 0.8 { [d[2], 0.0, -d[0]] } else { [0.0, -d[2], d[1]] };
        let k = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        let u = u.map(|v| v / k);
        let v = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]];
        let way = |i: usize| -> [f32; 3] { let (s, c) = (i as f32 / n as f32 * std::f32::consts::TAU).sin_cos(); std::array::from_fn(|j| u[j] * c + v[j] * s) };
        for i in 0..n {
            let (p, q) = (way(i), way(i + 1));
            let on = |o: [f32; 3], w: [f32; 3], r: f32| -> [f32; 3] { std::array::from_fn(|j| o[j] + w[j] * r) };
            crate::herd::face(&mut self.0, [(on(a, p, r.0), p), (on(a, q, r.0), q), (on(b, q, r.1), q), (on(b, p, r.1), p)], c, flag);
            // Wires need no ends
            for (o, r, m) in [(a, r.0, d.map(|v| -v)), (b, r.1, d)].into_iter().take(if n < 6 { 0 } else { 2 }) {
                crate::herd::face(&mut self.0, [(o, m), (on(o, p, r), m), (on(o, q, r), m), (on(o, q, r), m)], c, flag);
            }
        }
    }

    /// A hoop round the line ahead, for seams and flanges.
    fn hoop(&mut self, (cx, cy, z): (f32, f32, f32), r: f32, thick: f32, c: [f32; 3], flag: f32) {
        let n = 28;
        for i in 0..n {
            let on = |i: usize, k: usize| {
                let (s, co) = (i as f32 / n as f32 * std::f32::consts::TAU).sin_cos();
                let (t, u) = (k as f32 / 6.0 * std::f32::consts::TAU).sin_cos();
                ([cx + (r + thick * u) * co, cy + (r + thick * u) * s, z + thick * t], [u * co, u * s, t])
            };
            for k in 0..6 {
                crate::herd::face(&mut self.0, [on(i, k), on(i + 1, k), on(i + 1, k + 1), on(i, k + 1)], c, flag);
            }
        }
    }

    /// A curved skin through the cross sections: edges stay where the outline or the line of rings turns sharply.
    fn skin(&mut self, rings: &[(f32, Ring)], paint: impl Fn(usize) -> ([f32; 3], f32)) -> Net {
        let net = Shape::weave(rings);
        let (n, m) = (rings[0].1.len(), net[0].len());
        self.cover(&net, |j, _| Some(paint(j * n / m)));
        net
    }

    /// The points of such a skin.
    fn weave(rings: &[(f32, Ring)]) -> Net {
        let sharp = corners(rings.iter().map(|r| &r.1));
        let fine: Vec<(f32, Ring)> = rings.iter().map(|(z, r)| (*z, bend(r, &sharp))).collect();
        // Between the rings along the line ahead
        let m = fine[0].1.len();
        let last = fine.len() - 1;
        let mut net: Vec<Vec<P>> = Vec::new();
        for i in 0..last {
            let (z0, z1) = (fine[i].0, fine[i + 1].0);
            let k = (((z1 - z0) / 0.55).ceil() as usize).clamp(1, 8);
            for s in 0..k {
                let t = s as f32 / k as f32;
                net.push((0..m).map(|j| {
                    let p: [f32; 2] = std::array::from_fn(|c| {
                        let g = |a: usize, b: usize| (fine[b].1[j][c] - fine[a].1[j][c]) / (fine[b].0 - fine[a].0);
                        let here = g(i, i + 1);
                        let ease = |o: f32| if o * here <= 0.0 { 0.0 } else { let v = (o + here) * 0.5; v.signum() * v.abs().min(2.5 * o.abs().min(here.abs())) };
                        let a = if i > 0 { ease(g(i - 1, i)) } else { here };
                        let b = if i + 1 < last { ease(g(i + 1, i + 2)) } else { here };
                        let (t2, t3, w) = (t * t, t * t * t, z1 - z0);
                        (2.0 * t3 - 3.0 * t2 + 1.0) * fine[i].1[j][c] + (t3 - 2.0 * t2 + t) * w * a + (3.0 * t2 - 2.0 * t3) * fine[i + 1].1[j][c] + (t3 - t2) * w * b
                    });
                    [p[0], p[1], z0 + (z1 - z0) * t]
                }).collect());
            }
        }
        net.push(fine[last].1.iter().map(|p| [p[0], p[1], fine[last].0]).collect());
        net
    }

    /// Faces between them; `paint(strip, z)` leaves a hole where there is none.
    fn cover(&mut self, net: &Net, paint: impl Fn(usize, f32) -> Option<([f32; 3], f32)>) {
        let sub = |a: P, b: P| -> P { std::array::from_fn(|i| a[i] - b[i]) };
        let dot = |a: P, b: P| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let m = net[0].len();
        let rows = net.len() - 1;
        let mean: Vec<P> = net.iter().map(|r| [0.0, 1.0, 2.0].map(|c| r.iter().map(|p| p[c as usize]).sum::<f32>() / m as f32)).collect();
        // Facets with their outward normals, as long as they are large
        let normal = |i: usize, j: usize| -> P {
            let q = [net[i][j], net[i][(j + 1) % m], net[i + 1][(j + 1) % m], net[i + 1][j]];
            let (a, b) = (sub(q[2], q[0]), sub(q[3], q[1]));
            let x = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
            let c: P = std::array::from_fn(|k| (q[0][k] + q[2][k] - mean[i][k] - mean[i + 1][k]) * 0.5);
            if dot(x, c) < 0.0 { x.map(|v| -v) } else { x }
        };
        let facets: Vec<Vec<P>> = (0..rows).map(|i| (0..m).map(|j| normal(i, j)).collect()).collect();
        let unit = |a: P| { let l = dot(a, a).sqrt().max(1e-9); a.map(|v| v / l) };
        for i in 0..rows {
            for j in 0..m {
                let own = unit(facets[i][j]);
                let corner = |r: usize, k: usize| {
                    let mut sum = [0.0; 3];
                    for a in r.saturating_sub(1)..(r + 1).min(rows) {
                        for b in [(k + m - 1) % m, k % m] {
                            if dot(unit(facets[a][b]), own) > 0.72 { sum = std::array::from_fn(|c| sum[c] + facets[a][b][c]); }
                        }
                    }
                    (net[r][k % m], unit(sum))
                };
                let Some((c, f)) = paint(j, 0.5 * (net[i][0][2] + net[i + 1][0][2])) else { continue };
                crate::herd::face(&mut self.0, [corner(i, j), corner(i, j + 1), corner(i + 1, j + 1), corner(i + 1, j)], c, f);
            }
        }
    }

    /// Half the width of a skin at `z` and the height `y`, and how it leans there (outward normal in the plane across).
    fn girth(net: &Net, z: f32, y: f32) -> (f32, [f32; 2]) {
        let i = net.iter().rposition(|r| r[0][2] <= z).unwrap_or(0).min(net.len() - 2);
        let t = ((z - net[i][0][2]) / (net[i + 1][0][2] - net[i][0][2])).clamp(0.0, 1.0);
        let m = net[i].len();
        let at = |j: usize| -> [f32; 2] { std::array::from_fn(|c| net[i][j % m][c] * (1.0 - t) + net[i + 1][j % m][c] * t) };
        let mut best = (0.0, [1.0, 0.0]);
        for j in 0..m {
            let (a, b) = (at(j), at(j + 1));
            if a[0].max(b[0]) <= 0.0 || (a[1] - y) * (b[1] - y) > 0.0 || a[1] == b[1] { continue }
            let x = a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]);
            if x > best.0 {
                let d = [b[0] - a[0], b[1] - a[1]];
                let l = d[0].hypot(d[1]) * d[1].signum();
                best = (x, [d[1] / l, -d[0] / l]);
            }
        }
        best
    }

    /// Round windows with a rim on both sides of a skin.
    fn ports(&mut self, net: &Net, y: f32, zs: &[f32], r: f32, rim: P, glass: (P, f32)) {
        for &z in zs {
            let (x, n) = Shape::girth(net, z, y);
            for m in [-1.0f32, 1.0] {
                let p = |d: f32| [m * (x + n[0] * d), y + n[1] * d, z];
                self.tube(p(-0.12), p(0.035), (r * 1.15, r * 1.08), 16, rim, 0.0);
                self.tube(p(0.0), p(0.045), (r * 0.82, r * 0.80), 16, glass.0, glass.1);
            }
        }
    }

    /// Windows with round corners in a row on both sides of a skin.
    fn panes(&mut self, net: &Net, y: f32, zs: &[f32], (hw, hh): (f32, f32), rim: P, glass: (P, f32)) {
        for &z in zs {
            for m in [-1.0f32, 1.0] {
                for (out, grow, c, f) in [(0.012, 0.055, rim, 0.0), (0.022, 0.0, glass.0, glass.1)] {
                    let ring: Vec<(P, P)> = (0..16).map(|k| {
                        let (s, c) = ((k as f32 + 0.5) / 16.0 * std::f32::consts::TAU).sin_cos();
                        let round = |v: f32| v.signum() * v.abs().powf(0.45);
                        let (q, h) = (z + (hw + grow) * round(c), y + (hh + grow) * round(s));
                        let (x, n) = Shape::girth(net, q, h);
                        ([m * (x + n[0] * out), h + n[1] * out, q], [m * n[0], n[1], 0.0])
                    }).collect();
                    let (x, n) = Shape::girth(net, z, y);
                    let mid = ([m * (x + n[0] * out), y + n[1] * out, z], [m * n[0], n[1], 0.0]);
                    for k in 0..16 {
                        let b = ring[(k + 1) % 16];
                        crate::herd::face(&mut self.0, [mid, ring[k], b, b], c, f);
                    }
                }
            }
        }
    }

    /// Joints of the plates across a skin.
    fn seams(&mut self, net: &Net, zs: &[f32], c: P) {
        for &z in zs {
            let i = net.iter().rposition(|r| r[0][2] <= z).unwrap_or(0).min(net.len() - 2);
            let t = ((z - net[i][0][2]) / (net[i + 1][0][2] - net[i][0][2])).clamp(0.0, 1.0);
            let m = net[i].len();
            let at = |j: usize| -> P { std::array::from_fn(|c| net[i][j % m][c] * (1.0 - t) + net[i + 1][j % m][c] * t) };
            for j in 0..m {
                self.wire(at(j), at(j + 1), 0.011, c, 0.0);
            }
        }
    }

    fn wire(&mut self, a: P, b: P, r: f32, c: P, flag: f32) {
        if (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>() > 1e-6 {
            self.tube(a, b, (r, r), 5, c, flag);
        }
    }

    /// Mouth of a drive at `z` that looks ahead: a lip, blades and a cone.
    fn intake(&mut self, [cx, cy, z]: P, r: f32) {
        self.hoop((cx, cy, z), r * 0.95, r * 0.07, STEEL, 0.0);
        self.tube([cx, cy, z - 0.02], [cx, cy, z + 0.01], (r * 0.9, r * 0.9), 24, [0.03, 0.035, 0.045], 0.0);
        for k in 0..18 {
            let (s, c) = (k as f32 / 18.0 * std::f32::consts::TAU).sin_cos();
            let (s2, c2) = ((k as f32 + 0.55) / 18.0 * std::f32::consts::TAU).sin_cos();
            let n = [0.0, 0.0, 1.0];
            let q = [([cx + r * 0.2 * c, cy + r * 0.2 * s, z + 0.05], n), ([cx + r * 0.88 * c, cy + r * 0.88 * s, z + 0.02], n), ([cx + r * 0.88 * c2, cy + r * 0.88 * s2, z + 0.05], n), ([cx + r * 0.2 * c2, cy + r * 0.2 * s2, z + 0.07], n)];
            crate::herd::face(&mut self.0, q, [0.34, 0.36, 0.39], 0.0);
        }
        self.tube([cx, cy, z], [cx, cy, z + r * 0.42], (r * 0.24, r * 0.03), 16, STEEL, 0.0);
    }

    /// Bell of a drive whose edge is at `z`, looking back.
    fn bell(&mut self, [cx, cy, z]: P, r: f32) {
        let n = 24;
        let ring = |q: f32, d: f32| -> Vec<P> { (0..=n).map(|k| { let (s, c) = (k as f32 / n as f32 * std::f32::consts::TAU).sin_cos(); [cx + q * c, cy + q * s, z + d] }).collect() };
        for ((r0, d0), (r1, d1), out, c, f) in [((r * 0.80, 0.42), (r, 0.0), 1.0, [0.20, 0.21, 0.23], 0.0), ((r * 0.62, 0.36), (r * 0.94, 0.0), -1.0, [0.30, 0.25, 0.22], 0.0)] {
            let (a, b) = (ring(r0, d0), ring(r1, d1));
            for k in 0..n {
                let way = |p: P| [(p[0] - cx) * out, (p[1] - cy) * out, 0.35 * out * -r];
                let unit = |v: P| { let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt(); v.map(|x| x / l) };
                crate::herd::face(&mut self.0, [(a[k], unit(way(a[k]))), (a[k + 1], unit(way(a[k + 1]))), (b[k + 1], unit(way(b[k + 1]))), (b[k], unit(way(b[k])))], c, f);
            }
        }
        self.hoop((cx, cy, z), r * 0.97, 0.03, STEEL, 0.0);
        self.tube([cx, cy, z + 0.34], [cx, cy, z + 0.36], (r * 0.64, r * 0.64), n, [0.30, 0.72, 1.0], 3.0);
    }

    /// A wing whose section is a lens: corners as in `plate` and `fin`, turned by `put`.
    fn foil(&mut self, p: [[f32; 2]; 4], y: [f32; 2], put: impl Fn([f32; 2], f32) -> P, c: P, flag: f32) {
        let mid = (y[0] + y[1]) * 0.5;
        let k = p.iter().fold([0.0; 2], |a, q| [a[0] + q[0] * 0.25, a[1] + q[1] * 0.25]);
        let inner = p.map(|q| [q[0] + (k[0] - q[0]) * 0.34, q[1] + (k[1] - q[1]) * 0.34]);
        for (h, up) in [(y[0], -1.0f32), (y[1], 1.0)] {
            let n = |q: [f32; 2], w: f32| {
                let d = [q[0] - k[0], q[1] - k[1]];
                let l = d[0].hypot(d[1]).max(1e-6);
                let v = put([d[0] / l * w, d[1] / l * w], up);
                let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                v.map(|x| x / l)
            };
            let (o, i) = (p.map(|q| (put(q, mid), n(q, 0.8))), inner.map(|q| (put(q, h), n(q, 0.12))));
            crate::herd::face(&mut self.0, i, c, flag);
            for j in 0..4 {
                let e = (j + 1) % 4;
                crate::herd::face(&mut self.0, [o[j], o[e], i[e], i[j]], c, flag);
            }
        }
    }

    /// The same on both sides.
    fn pair(&mut self, x: (f32, f32), y: (f32, f32), z: (f32, f32), c: [f32; 3], flag: f32) {
        self.block(x, y, z, c, flag);
        self.block((-x.1, -x.0), y, z, c, flag);
    }

    /// A flat face looking away from `inner`.
    fn face(&mut self, p: [[f32; 3]; 4], inner: [f32; 3], c: [f32; 3], flag: f32) {
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        // Diagonals, which works for bent faces as well
        let (a, b) = (sub(p[2], p[0]), sub(p[3], p[1]));
        let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
        let mid: [f32; 3] = std::array::from_fn(|i| (p[0][i] + p[1][i] + p[2][i] + p[3][i]) * 0.25 - inner[i]);
        let s = if n[0] * mid[0] + n[1] * mid[1] + n[2] * mid[2] < 0.0 { -1.0 } else { 1.0 } / l;
        self.0.push_quad_auto(p, [n[0] * s, n[1] * s, n[2] * s], c, flag);
    }

    /// Skin over cross sections `(z, outline)`; `paint(side)` gives colour and flag of each strip along it.
    fn loft(&mut self, rings: &[(f32, Ring)], paint: impl Fn(usize) -> ([f32; 3], f32)) -> Net {
        if self.1 {
            return self.skin(rings, paint);
        }
        for w in rings.windows(2) {
            let (za, a, zb, b) = (w[0].0, &w[0].1, w[1].0, &w[1].1);
            let n = a.len();
            let mean = |i: usize| a.iter().chain(b).map(|p| p[i]).sum::<f32>() / (2 * n) as f32;
            let inner = [mean(0), mean(1), (za + zb) * 0.5];
            for j in 0..n {
                let k = (j + 1) % n;
                let (c, f) = paint(j);
                self.face([[a[j][0], a[j][1], za], [a[k][0], a[k][1], za], [b[k][0], b[k][1], zb], [b[j][0], b[j][1], zb]], inner, c, f);
            }
        }
        Net::new()
    }

    /// Closes an outline that starts at the left of its top and is the same left and right.
    fn cap(&mut self, z: f32, r: &Ring, ahead: bool, c: [f32; 3], flag: f32) {
        if self.1 {
            let q = bend(r, &corners(std::iter::once(r)));
            let m = [0, 1].map(|k| q.iter().map(|p| p[k]).sum::<f32>() / q.len() as f32);
            let n = [0.0, 0.0, if ahead { 1.0 } else { -1.0 }];
            for j in 0..q.len() {
                let (a, b) = (q[j], q[(j + 1) % q.len()]);
                let b = ([b[0], b[1], z], n);
                crate::herd::face(&mut self.0, [([m[0], m[1], z], n), ([a[0], a[1], z], n), b, b], c, flag);
            }
            return;
        }
        let n = r.len();
        let at = |i: usize| [r[i][0], r[i][1], z];
        for j in 0..n / 2 - 1 {
            self.face([at(j), at(j + 1), at(n - 2 - j), at(n - 1 - j)], [0.0, r[0][1] * 0.5, z - if ahead { 1.0 } else { -1.0 }], c, flag);
        }
    }

    /// A round face looking ahead.
    fn disc(&mut self, z: f32, (cx, cy): (f32, f32), r: f32, c: [f32; 3]) {
        let q = round(cx, cy, r, 12);
        for j in (0..12).step_by(2) {
            let at = |i: usize| [q[i % 12][0], q[i % 12][1], z];
            self.0.push_quad_auto([[cx, cy, z], at(j), at(j + 1), at(j + 2)], [0.0, 0.0, 1.0], c, 0.0);
        }
    }

    /// A plate with corners `(x, z)` between the heights `y0` and `y1`.
    fn plate(&mut self, p: [[f32; 2]; 4], y: [f32; 2], c: [f32; 3], flag: f32) {
        if self.1 && y[1] - y[0] > 0.1 {
            return self.foil(p, y, |q, h| [q[0], h, q[1]], c, flag);
        }
        let at = |i: usize, y: f32| [p[i][0], y, p[i][1]];
        let m = [p.iter().map(|q| q[0]).sum::<f32>() * 0.25, (y[0] + y[1]) * 0.5, p.iter().map(|q| q[1]).sum::<f32>() * 0.25];
        for h in y {
            self.face([at(0, h), at(1, h), at(2, h), at(3, h)], m, c, flag);
        }
        for i in 0..4 {
            let k = (i + 1) % 4;
            self.face([at(i, y[0]), at(k, y[0]), at(k, y[1]), at(i, y[1])], m, c, flag);
        }
    }

    /// A fin with corners `(y, z)` between `x0` and `x1`.
    fn fin(&mut self, p: [[f32; 2]; 4], x: [f32; 2], c: [f32; 3], flag: f32) {
        if self.1 {
            return self.foil(p, x, |q, h| [h, q[0], q[1]], c, flag);
        }
        let at = |i: usize, x: f32| [x, p[i][0], p[i][1]];
        let m = [(x[0] + x[1]) * 0.5, p.iter().map(|q| q[0]).sum::<f32>() * 0.25, p.iter().map(|q| q[1]).sum::<f32>() * 0.25];
        for h in x {
            self.face([at(0, h), at(1, h), at(2, h), at(3, h)], m, c, flag);
        }
        for i in 0..4 {
            let k = (i + 1) % 4;
            self.face([at(i, x[0]), at(k, x[0]), at(k, x[1]), at(i, x[1])], m, c, flag);
        }
    }

    fn done(self) -> (Vec<f32>, Vec<u16>) { self.0.finish() }
}

/// Which corners of outlines stay sharp: where they turn by more than some 55 degrees on the average.
fn corners<'a>(rings: impl Iterator<Item = &'a Ring>) -> Vec<bool> {
    let mut sum = Vec::new();
    let mut count = 0.0;
    for r in rings {
        let n = r.len();
        sum.resize(n, 0.0);
        count += 1.0;
        for j in 0..n {
            let (a, b, c) = (r[(j + n - 1) % n], r[j], r[(j + 1) % n]);
            let (u, v) = ([b[0] - a[0], b[1] - a[1]], [c[0] - b[0], c[1] - b[1]]);
            sum[j] += (u[0] * v[0] + u[1] * v[1]) / (u[0].hypot(u[1]) * v[0].hypot(v[1])).max(1e-9);
        }
    }
    sum.into_iter().map(|s| s / count < 0.57).collect()
}

/// An outline with its sides bent through the corners that are not sharp, three points for one.
fn bend(r: &Ring, sharp: &[bool]) -> Ring {
    let n = r.len();
    let mut out = Vec::with_capacity(3 * n);
    for j in 0..n {
        let (a, b, c, d) = (r[(j + n - 1) % n], r[j], r[(j + 1) % n], r[(j + 2) % n]);
        let side = [c[0] - b[0], c[1] - b[1]];
        let l = side[0].hypot(side[1]);
        let way = |p: [f32; 2], q: [f32; 2]| { let v = [q[0] - p[0], q[1] - p[1]]; let k = v[0].hypot(v[1]).max(1e-9); [v[0] / k * l, v[1] / k * l] };
        // The direction at a corner is that of the tangent of the circle through it and its neighbours, near enough
        let u = if sharp[j] { side } else { let (p, q) = (way(a, b), side); way([0.0; 2], [p[0] + q[0], p[1] + q[1]]) };
        let v = if sharp[(j + 1) % n] { side } else { let (p, q) = (side, way(c, d)); way([0.0; 2], [p[0] + q[0], p[1] + q[1]]) };
        for k in 0..3 {
            let t = k as f32 / 3.0;
            let (t2, t3) = (t * t, t * t * t);
            out.push(std::array::from_fn(|i| (2.0 * t3 - 3.0 * t2 + 1.0) * b[i] + (t3 - 2.0 * t2 + t) * u[i] + (3.0 * t2 - 2.0 * t3) * c[i] + (t3 - t2) * v[i]));
        }
    }
    out
}

/// Points on a circle, starting at the left of the top; `n` even.
fn round(cx: f32, cy: f32, r: f32, n: usize) -> Ring {
    (0..n).map(|i| {
        let a = std::f32::consts::TAU * (i as f32 + 0.5) / n as f32;
        [cx - r * a.sin(), cy + r * a.cos()]
    }).collect()
}

/// A left half from the top down, and its mirror image.
fn both(half: &[[f32; 2]]) -> Ring {
    half.iter().copied().chain(half.iter().rev().map(|p| [-p[0], p[1]])).collect()
}

/// The rover for the Moon, 5.6 m long: a glass nose, a lab behind the seats and six wheels with claws. Seats and door
/// are where those of the car are.
pub fn build_rover(fine: bool) -> (Vec<f32>, Vec<u16>) {
    let mut s = Shape(VoxelActorBuilder::new(), fine);
    let (paint, foil, frame) = (TINT, [0.86, 0.62, 0.20], [0.24, 0.26, 0.29]);
    // Frame, floor and lower walls; the right door opens
    s.block((-0.95, 0.95), (0.34, 0.48), (-3.12, 1.62), frame, 0.0);
    s.block((-1.02, -0.84), (0.48, 0.98), (-1.18, 0.62), paint, -1.0);
    s.block((0.84, 1.02), (0.48, 0.98), (-1.18, 0.62), paint, -16.0);
    s.block((1.02, 1.05), (0.66, 0.80), (-1.00, -0.10), foil, -16.0);
    s.block((-1.05, -1.02), (0.66, 0.80), (-1.18, 0.62), foil, 0.0);
    s.block((-0.98, 0.98), (0.48, 0.92), (0.62, 1.10), paint, -1.0);
    // Glass from the knees up: solid from outside, clear from within
    let hoop = |w: f32, y0: f32, y1: f32| both(&[[-w * 0.62, y1], [-w * 0.94, y1 - 0.17], [-w, y0 + (y1 - y0) * 0.45], [-w * 0.96, y0]]);
    let nose = [(0.64, hoop(0.99, 0.94, 1.74)), (1.10, hoop(0.94, 0.90, 1.66)), (1.42, hoop(0.80, 0.86, 1.46)), (1.58, hoop(0.52, 0.84, 1.18))];
    s.loft(&nose, |_| (GLASS, 0.0));
    s.cap(1.58, &nose[3].1, true, GLASS, 0.0);
    for x in [-1.0f32, 1.0] {
        let n = [x, 0.0, 0.0];
        s.0.add_pane(n, [x * 0.90, x * 0.90, 0.98, 1.60, -1.18, 0.62], GLASS, if x > 0.0 { -16.0 } else { 0.0 });
    }
    s.pair((0.86, 0.94), (0.96, 1.66), (0.56, 0.66), frame, 0.0);
    s.pair((0.86, 0.94), (0.96, 1.66), (-1.24, -1.14), frame, 0.0);
    s.block((-0.92, 0.92), (1.62, 1.76), (-1.24, 0.66), WHITE, 0.0);
    s.block((-0.70, 0.70), (1.76, 1.84), (-1.10, 0.50), paint, -1.0);
    // Below the glass: lamps, a bumper and the folded arm
    s.block((-0.80, 0.80), (0.42, 0.86), (1.10, 1.56), WHITE, 0.0);
    s.block((-0.98, 0.98), (0.40, 0.54), (1.56, 1.76), frame, 0.0);
    s.pair((0.44, 0.74), (0.58, 0.80), (1.54, 1.62), LAMP, 1.0);
    s.block((-0.62, 0.62), (1.84, 1.96), (0.36, 0.50), frame, 0.0);
    for i in 0..4 {
        let x = -0.54 + 0.29 * i as f32;
        s.block((x, x + 0.21), (1.855, 1.945), (0.49, 0.53), LAMP, 1.0);
    }
    s.block((-0.34, -0.22), (0.54, 0.66), (1.62, 2.18), STEEL, 0.0);
    s.block((-0.34, 0.30), (0.66, 0.76), (2.06, 2.18), STEEL, 0.0);
    s.block((0.20, 0.38), (0.44, 0.66), (2.03, 2.21), foil, 0.0);
    // Inside
    crate::cabin::dashboard(&mut s.0, 0.82, 0.38, 0.98, 0.50);
    for x in [-0.38, 0.38] {
        crate::cabin::bucket_seat(&mut s.0, x, 0.64, -0.10, [0.86, 0.46, 0.12]);
    }
    s.block((-0.09, 0.09), (0.48, 0.64), (-0.50, 0.40), frame, 0.0);
    // The lab: foil below, white above, a hatch, lockers and lamps at the back
    s.block((-0.94, 0.94), (0.48, 0.86), (-3.06, -1.24), foil, 0.0);
    let bay = |w: f32| both(&[[-w * 0.80, 1.72], [-w, 1.50], [-w, 1.04], [-w * 0.98, 0.86]]);
    let lab = [(-3.06, bay(0.86)), (-2.90, bay(0.96)), (-1.24, bay(0.96))];
    s.loft(&lab, |j| if j == 2 || j == 4 { (paint, -1.0) } else { (WHITE, 0.0) });
    s.cap(-3.06, &lab[0].1, false, WHITE, 0.0);
    s.cap(-1.24, &lab[2].1, true, WHITE, 0.0);
    s.block((-0.36, 0.36), (0.92, 1.56), (-3.10, -3.05), STEEL, 0.0);
    s.block((-0.18, 0.18), (1.22, 1.42), (-3.12, -3.09), GLASS, 0.0);
    s.pair((0.52, 0.78), (0.94, 1.08), (-3.12, -3.05), [1.0, 0.12, 0.08], 2.0);
    s.pair((0.955, 0.985), (1.10, 1.40), (-2.52, -2.02), GLASS, 0.0);
    // Solar panel on struts
    s.pair((0.60, 0.66), (1.70, 1.98), (-2.80, -2.74), STEEL, 0.0);
    s.pair((0.60, 0.66), (1.70, 1.86), (-1.60, -1.54), STEEL, 0.0);
    s.plate([[-1.18, -2.98], [1.18, -2.98], [1.18, -1.36], [-1.18, -1.36]], [1.94, 1.98], [0.05, 0.10, 0.28], 0.0);
    for i in 0..5 {
        let x = -1.18 + 0.59 * i as f32;
        s.block((x - 0.012, x + 0.012), (1.975, 1.99), (-2.98, -1.36), STEEL, 0.0);
    }
    s.block((-1.18, 1.18), (1.975, 1.99), (-2.19, -2.15), STEEL, 0.0);
    // A dish on its mast, turned ahead and up, and a whip aerial
    s.block((-0.80, -0.74), (1.76, 2.62), (-1.16, -1.10), STEEL, 0.0);
    let dish = [(-1.12, round(-0.77, 2.70, 0.05, 10)), (-0.98, round(-0.77, 2.70, 0.30, 10)), (-0.90, round(-0.77, 2.70, 0.40, 10))];
    s.loft(&dish, |_| (WHITE, 0.0));
    s.disc(-0.90, (-0.77, 2.70), 0.40, foil);
    s.block((-0.79, -0.75), (2.68, 2.72), (-0.92, -0.68), DARK, 0.0);
    s.block((0.80, 0.83), (1.76, 3.30), (-1.16, -1.13), DARK, 0.0);
    s.block((0.785, 0.845), (3.30, 3.36), (-1.175, -1.115), [1.0, 0.30, 0.10], 1.0);
    // Six wheels on rocking arms, under mudguards. The number behind the point says that they belong to the rover
    if fine {
        // Joints of the glass, straps over the foil, cables, a spare wheel for tools
        for x in [-0.55f32, 0.55] { s.wire([x, 1.72, 0.66], [x * 0.86, 1.47, 1.42], 0.018, frame, 0.0); s.wire([x * 0.86, 1.47, 1.42], [x * 0.6, 1.19, 1.58], 0.018, frame, 0.0); }
        for z in [-2.6f32, -2.1, -1.6] { s.pair((0.935, 0.955), (0.49, 0.86), (z - 0.03, z + 0.03), DARK, 0.0); }
        for m in [-1.0f32, 1.0] {
            s.tube([m * 0.78, 0.60, -3.10], [m * 0.78, 0.84, -3.10], (0.10, 0.10), 14, [0.80, 0.80, 0.78], 0.0);
            s.wire([m * 0.3, 0.52, -3.10], [m * 0.70, 0.62, -3.14], 0.02, DARK, 0.0);
            s.wire([m * 0.98, 0.62, 0.7], [m * 0.98, 0.90, -1.2], 0.018, STEEL, 0.0);
        }
        s.hoop((-0.77, 2.70, -0.90), 0.40, 0.018, STEEL, 0.0);
        for k in 0..3 { let (a, b) = (k as f32 * 2.094).sin_cos(); s.wire([-0.77 + 0.36 * a, 2.70 + 0.36 * b, -0.91], [-0.77, 2.70, -0.66], 0.012, STEEL, 0.0); }
    }
    for x in [-1.0f32, 1.0] {
        for (z, k) in [(1.75f32, 0.25f32), (-1.72, 0.40), (-2.80, 0.25)] {
            let base = if z > 0.0 { 4.0 } else { 6.0 } + if x > 0.0 { 1.0 } else { 0.0 };
            s.0.add_round_wheel(1.30 * x, 0.50, z, 0.51, 0.36, 0.19, x, [0.80, 0.82, 0.85], -(base + k));
            let (a, b) = (1.12 * x, 1.50 * x);
            if fine {
                // Curved mudguard
                let at = |i: usize, r: f32| { let t = (i as f32 / 10.0 - 0.5) * 2.3; (0.50 + r * t.cos(), z + r * t.sin(), [t.cos(), t.sin()]) };
                for i in 0..10 {
                    for (r, o) in [(0.61f32, 1.0f32), (0.58, -1.0)] {
                        let (p, q) = (at(i, r), at(i + 1, r));
                        let v = |x: f32, p: (f32, f32, [f32; 2])| ([x, p.0, p.1], [0.0, p.2[0] * o, p.2[1] * o]);
                        crate::herd::face(&mut s.0, [v(a, p), v(b, p), v(b, q), v(a, q)], WHITE, 0.0);
                    }
                }
            } else {
                s.block((a.min(b), a.max(b)), (1.05, 1.10), (z - 0.42, z + 0.42), WHITE, 0.0);
            }
            for e in if fine { &[][..] } else { &[-1.0f32, 1.0][..] }.iter().copied() {
                s.0.push_quad_auto([[a, 1.10, z + 0.42 * e], [b, 1.10, z + 0.42 * e], [b, 0.90, z + 0.60 * e], [a, 0.90, z + 0.60 * e]], [0.0, 0.67, 0.74 * e], WHITE, 0.0);
            }
            let (a, b) = (0.90 * x, 1.14 * x);
            s.block((a.min(b), a.max(b)), (0.44, 0.56), (z - 0.07, z + 0.07), STEEL, 0.0);
            s.block((1.00 * x - 0.05, 1.00 * x + 0.05), (0.50, 1.08), (z - 0.05, z + 0.05), foil, 0.0);
        }
        s.block((0.99 * x - 0.05, 0.99 * x + 0.05), (0.56, 0.68), (-2.86, -1.66), frame, 0.0);
    }
    s.done()
}

/// A motor cruiser 16.5 m long. The origin is on the water line.
pub fn build_ship(fine: bool) -> (Vec<f32>, Vec<u16>) {
    let mut s = Shape(VoxelActorBuilder::new(), fine);
    let teak = [0.56, 0.38, 0.22];
    let ring = |w: f32, deck: f32, chine: (f32, f32), keel: (f32, f32)| {
        let band = 0.30 * (deck - chine.1);
        both(&[[-w, deck], [-w + (w - chine.0) * 0.3, deck - band], [-chine.0, chine.1], [-keel.0, keel.1]])
    };
    let hull = [
        (-7.0, ring(2.10, 1.10, (1.95, 0.16), (0.60, -0.55))),
        (-2.0, ring(2.30, 1.10, (2.10, 0.10), (0.40, -0.85))),
        (2.6, ring(2.20, 1.10, (1.85, 0.14), (0.28, -0.85))),
        (5.2, ring(1.62, 1.12, (1.15, 0.28), (0.16, -0.62))),
        (7.0, ring(0.86, 1.20, (0.50, 0.50), (0.09, -0.22))),
        (8.5, ring(0.13, 1.34, (0.09, 0.90), (0.05, 0.42))),
    ];
    let net = s.loft(&hull, |j| match j {
        0 | 6 => (TINT, -1.0),
        1 | 5 => (WHITE, 0.0),
        7 => (teak, 0.0),
        _ => ([0.42, 0.10, 0.09], 0.0),
    });
    s.cap(-7.0, &hull[0].1, false, WHITE, 0.0);
    s.cap(8.5, &hull[5].1, true, WHITE, 0.0);
    if fine {
        s.ports(&net, 0.62, &[3.0, 3.9, 4.8], 0.17, STEEL, (GLASS, 0.0));
        s.panes(&net, 0.62, &[-1.2, 0.1, 1.4], (0.48, 0.15), STEEL, (GLASS, 0.0));
        for m in [-1.0f32, 1.0] {
            // Rubbing strake along the edge of the deck, fenders on lines, cleats
            for i in 0..net.len() - 1 {
                let at = |r: &Vec<P>| { let p = r[0]; [m * (p[0].abs() + 0.01), p[1] - 0.03, p[2]] };
                s.tube(at(&net[i]), at(&net[i + 1]), (0.055, 0.055), 8, [0.20, 0.13, 0.08], 0.0);
            }
            for z in [-4.6f32, -2.6, 2.2] {
                let x = m * (Shape::girth(&net, z, 0.6).0 + 0.13);
                s.tube([x, 0.22, z], [x, 0.32, z], (0.03, 0.12), 12, [0.86, 0.86, 0.84], 0.0);
                s.tube([x, 0.32, z], [x, 0.80, z], (0.12, 0.12), 12, [0.86, 0.86, 0.84], 0.0);
                s.tube([x, 0.80, z], [x, 0.90, z], (0.12, 0.03), 12, [0.10, 0.16, 0.32], 0.0);
                s.wire([x, 0.90, z], [m * (x.abs() - 0.2), 1.14, z], 0.012, WHITE, 0.0);
            }
            for z in [-6.2f32, 0.0, 6.2] {
                let x = m * (Shape::girth(&net, z, 1.06).0 - 0.22);
                for e in [-0.06f32, 0.06] { s.tube([x, 1.10, z + e], [x, 1.18, z + e], (0.02, 0.02), 6, STEEL, 0.0); }
                s.tube([x, 1.19, z - 0.17], [x, 1.19, z + 0.17], (0.022, 0.022), 6, STEEL, 0.0);
            }
            // A lower wire of the rail
            for (a, b) in [([2.08f32, 0.4f32], [1.96f32, 3.2f32]), ([1.96, 3.2], [1.26, 5.9]), ([1.26, 5.9], [0.30, 7.9])] {
                s.wire([m * a[0], 1.45, a[1]], [m * b[0], 1.45, b[1]], 0.010, STEEL, 0.0);
            }
            // Wipers
            s.wire([m * 0.7, 1.98, 3.32], [m * 0.35, 2.52, 2.86], 0.014, DARK, 0.0);
        }
        // Cushions on the foredeck, a hatch, the anchor, a flag at the stern
        for x in [-0.62f32, 0.62] {
            s.block((x - 0.56, x + 0.56), (1.10, 1.30), (3.55, 5.15), [0.84, 0.82, 0.76], 0.0);
            s.block((x - 0.50, x + 0.50), (1.28, 1.44), (3.50, 3.85), TINT, -1.0);
        }
        s.block((-0.30, 0.30), (1.14, 1.20), (6.45, 6.95), GLASS, 0.0);
        s.wire([0.0, 1.30, 8.55], [0.0, 0.95, 8.75], 0.035, STEEL, 0.0);
        for m in [-1.0f32, 1.0] { s.wire([0.0, 0.95, 8.75], [m * 0.26, 1.10, 8.62], 0.04, STEEL, 0.0); }
        s.wire([1.6, 1.10, -6.95], [1.6, 2.70, -7.35], 0.02, STEEL, 0.0);
        s.fin([[2.62, -7.36], [2.50, -8.15], [2.05, -8.10], [2.16, -7.24]], [1.585, 1.615], TINT, -1.0);
    }
    // Rubbing strake and planks
    for i in 0..7 {
        let x = -1.5 + i as f32 * 0.5;
        s.block((x - 0.012, x + 0.012), (1.10, 1.108), (-6.9, -1.75), [0.34, 0.22, 0.13], 0.0);
    }
    // Wheelhouse with a raked front
    s.pair((1.30, 1.45), (1.10, 1.95), (-1.68, 3.30), WHITE, 0.0);
    s.block((-1.45, 1.45), (1.10, 1.95), (3.10, 3.40), WHITE, 0.0);
    s.block((-1.44, -0.50), (1.10, 2.85), (-1.70, -1.58), WHITE, 0.0);
    s.block((0.50, 1.44), (1.10, 2.85), (-1.70, -1.58), WHITE, 0.0);
    s.block((-0.50, 0.50), (2.70, 2.85), (-1.70, -1.58), WHITE, 0.0);
    s.block((-0.50, 0.50), (1.10, 2.70), (-1.60, -1.56), [0.03, 0.035, 0.04], 0.0);
    s.block((-0.47, 0.47), (1.12, 2.68), (-1.77, -1.71), [0.70, 0.73, 0.76], -18.0);
    s.block((-0.28, 0.28), (1.95, 2.50), (-1.785, -1.765), GLASS, -18.0);
    for x in [-1.42f32, 1.42] {
        s.face([[x, 1.95, -1.60], [x, 1.95, 3.30], [x * 0.94, 2.85, 2.55], [x * 0.94, 2.85, -1.60]], [0.0, 2.2, 1.0], GLASS, 0.0);
        for z in [-0.35f32, 0.95] {
            s.block((x - 0.02, x + 0.02), (1.95, 2.85), (z - 0.05, z + 0.05), WHITE, 0.0);
        }
    }
    s.face([[-1.42, 1.95, 3.32], [1.42, 1.95, 3.32], [1.33, 2.85, 2.55], [-1.33, 2.85, 2.55]], [0.0, 2.2, 1.0], GLASS, 0.0);
    s.block((-1.60, 1.60), (2.85, 3.00), (-2.35, 2.95), WHITE, 0.0);
    s.block((-1.62, 1.62), (2.88, 2.97), (-2.37, 2.97), TINT, -1.0);
    s.block((-1.30, 1.30), (3.00, 3.07), (-1.5, 2.3), WHITE, 0.0);
    // Arch with radar, lights and aerials
    s.pair((1.12, 1.26), (3.00, 4.05), (-1.65, -1.25), WHITE, 0.0);
    s.block((-1.26, 1.26), (4.00, 4.14), (-1.70, -1.20), WHITE, 0.0);
    s.block((-0.62, 0.62), (4.24, 4.36), (-1.52, -1.38), STEEL, 0.0);
    s.block((-0.10, 0.10), (4.12, 4.26), (-1.55, -1.35), DARK, 0.0);
    s.pair((0.92, 0.95), (4.14, 6.3), (-1.60, -1.57), STEEL, 0.0);
    s.block((-0.05, 0.05), (4.14, 4.95), (-1.68, -1.60), STEEL, 0.0);
    s.block((-0.07, 0.07), (4.95, 5.07), (-1.71, -1.57), LAMP, 1.0);
    s.block((-1.64, -1.56), (2.70, 2.84), (1.6, 1.9), [1.0, 0.10, 0.08], 1.0);
    s.block((1.56, 1.64), (2.70, 2.84), (1.6, 1.9), [0.10, 1.0, 0.35], 1.0);
    s.block((-0.16, 0.16), (3.07, 3.32), (2.0, 2.3), DARK, 0.0);
    s.block((-0.13, 0.13), (3.10, 3.29), (2.29, 2.34), LAMP, 1.0);
    // Rail around the bow and the stern, with gates for getting on
    for (x, z) in [(2.10f32, 0.4f32), (2.06, 1.8), (1.98, 3.2), (1.72, 4.6), (1.28, 5.9), (0.78, 7.0)] {
        s.pair((x - 0.02, x + 0.02), (1.10, 1.78), (z - 0.02, z + 0.02), STEEL, 0.0);
    }
    for (a, b) in [([2.10f32, 0.4f32], [1.98f32, 3.2f32]), ([1.98, 3.2], [1.28, 5.9]), ([1.28, 5.9], [0.30, 7.9])] {
        for m in [-1.0f32, 1.0] {
            s.plate([[m * a[0], a[1]], [m * b[0], b[1]], [m * (b[0] - 0.05), b[1]], [m * (a[0] - 0.05), a[1]]], [1.76, 1.81], STEEL, 0.0);
        }
    }
    for z in [-6.8f32, -5.4] {
        s.pair((2.00, 2.04), (1.10, 1.80), (z - 0.02, z + 0.02), STEEL, 0.0);
    }
    s.pair((2.00, 2.05), (1.76, 1.81), (-6.8, -5.4), STEEL, 0.0);
    // Bench, life rings, anchor locker, bathing platform and the jets below it
    s.block((-1.25, 1.25), (1.10, 1.52), (-6.75, -6.15), [0.86, 0.84, 0.78], 0.0);
    s.block((-1.25, 1.25), (1.52, 2.00), (-6.86, -6.70), [0.86, 0.84, 0.78], 0.0);
    s.pair((1.46, 1.52), (1.35, 1.85), (-1.30, -0.80), [0.95, 0.35, 0.08], 0.0);
    s.block((-0.35, 0.35), (1.12, 1.34), (5.6, 6.3), WHITE, 0.0);
    s.block((-0.05, 0.05), (1.20, 1.44), (7.3, 8.9), STEEL, 0.0);
    s.block((-1.85, 1.85), (0.40, 0.50), (-8.3, -7.0), teak, 0.0);
    s.pair((0.55, 1.15), (-0.45, 0.10), (-7.6, -7.0), DARK, 0.0);
    s.pair((1.45, 1.85), (0.62, 0.80), (-7.05, -6.98), [1.0, 0.12, 0.08], 2.0);
    s.done()
}

/// A small submarine, 17 m long. The origin is in the middle of the pressure hull.
pub fn build_sub(fine: bool) -> (Vec<f32>, Vec<u16>) {
    let mut s = Shape(VoxelActorBuilder::new(), fine);
    const N: usize = 14;
    let body: Vec<(f32, Ring)> = [(-8.2, 0.30), (-7.2, 0.72), (-5.6, 1.22), (-3.4, 1.58), (-1.0, 1.70), (4.4, 1.70), (5.9, 1.56)].map(|(z, r)| (z, round(0.0, 0.0, r, N))).to_vec();
    let net = s.loft(&body, |j| if (4..=9).contains(&j) { ([0.17, 0.19, 0.22], 0.0) } else { (TINT, -1.0) });
    s.cap(-8.2, &body[0].1, false, DARK, 0.0);
    // The bow is a dome of glass in a steel frame
    s.loft(&[(5.85, round(0.0, 0.0, 1.60, N)), (6.10, round(0.0, 0.0, 1.60, N))], |_| (STEEL, 0.0));
    let dome: Vec<(f32, Ring)> = [(6.10, 1.50), (7.0, 1.32), (7.75, 0.96), (8.20, 0.50), (8.36, 0.14)].map(|(z, r)| (z, round(0.0, 0.0, r, N))).to_vec();
    let glass = s.loft(&dome, |_| ([0.20, 0.42, 0.52], 0.0));
    if fine {
        s.seams(&net, &[-6.4, -4.5, -2.7, -0.9, 0.9, 2.7, 4.4], [0.08, 0.09, 0.10]);
        for z in [5.86f32, 6.09] { s.hoop((0.0, 0.0, z), 1.61, 0.05, STEEL, 0.0); }
        for k in 0..20 {
            let (a, b) = (k as f32 / 20.0 * std::f32::consts::TAU).sin_cos();
            s.tube([1.56 * a, 1.56 * b, 6.10], [1.56 * a, 1.56 * b, 6.16], (0.035, 0.03), 6, DARK, 0.0);
        }
        // Ribs of the dome
        s.hoop((0.0, 0.0, 7.0), 1.325, 0.035, STEEL, 0.0);
        for k in 0..6 {
            let j = k * glass[0].len() / 6;
            for i in 0..glass.len() - 1 { s.wire(glass[i][j], glass[i + 1][j], 0.03, STEEL, 0.0); }
        }
        s.tube([0.0, 0.0, 8.34], [0.0, 0.0, 8.40], (0.17, 0.12), 12, STEEL, 0.0);
        s.ports(&net, 0.42, &[-2.4, -0.6, 1.2, 3.0], 0.21, STEEL, ([0.62, 0.50, 0.28], 1.0));
        for m in [-1.0f32, 1.0] {
            // Vents of the tanks, grab rails, two arms with claws under the bow
            for i in 0..14 {
                let z = -4.4 + 0.62 * i as f32;
                let x = Shape::girth(&net, z, -0.72).0;
                s.tube([m * (x - 0.03), -0.72, z - 0.17], [m * (x - 0.03), -0.72, z + 0.17], (0.045, 0.045), 6, [0.03, 0.03, 0.035], 0.0);
            }
            for i in 0..8 {
                let z = -3.6 + 1.0 * i as f32;
                let x = |z: f32| m * (Shape::girth(&net, z, 1.15).0 + 0.07);
                s.wire([x(z), 1.17, z], [x(z + 1.0), 1.17, z + 1.0], 0.018, STEEL, 0.0);
                s.wire([x(z), 1.17, z], [x(z) - m * 0.12, 1.12, z], 0.016, STEEL, 0.0);
            }
            let arm = [[m * 0.62, -1.50, 5.2], [m * 0.95, -1.62, 6.6], [m * 0.55, -1.30, 7.7]];
            for w in arm.windows(2) { s.tube(w[0], w[1], (0.09, 0.07), 10, [0.80, 0.52, 0.08], 0.0); }
            for p in arm { s.tube([p[0] - 0.11, p[1], p[2]], [p[0] + 0.11, p[1], p[2]], (0.11, 0.11), 12, DARK, 0.0); }
            for e in [-1.0f32, 1.0] { s.wire(arm[2], [arm[2][0] + e * 0.13, -1.27, 7.92], 0.03, STEEL, 0.0); s.wire([arm[2][0] + e * 0.13, -1.27, 7.92], [arm[2][0] + e * 0.04, -1.25, 8.12], 0.025, STEEL, 0.0); }
        }
    }
    s.cap(8.36, &dome[4].1, true, [0.20, 0.42, 0.52], 0.0);
    s.cap(6.10, &round(0.0, 0.0, 1.60, N), true, STEEL, 0.0);
    // Walkway, tower and hatch
    s.block((-0.62, 0.62), (1.55, 1.72), if fine { (-3.6, 4.6) } else { (-5.2, 5.4) }, [0.22, 0.24, 0.27], 0.0);
    let tower = |w: f32, y0: f32, y1: f32| both(&[[-w, y1], [-w * 1.12, y0]]);
    let sail = [(-1.25, tower(0.14, 1.6, 3.15)), (-0.60, tower(0.50, 1.6, 3.38)), (1.70, tower(0.58, 1.6, 3.40)), (2.65, tower(0.16, 1.6, 3.10))];
    s.loft(&sail, |j| if j == 3 { ([0.22, 0.24, 0.27], 0.0) } else { (TINT, -1.0) });
    s.cap(-1.25, &sail[0].1, false, TINT, -1.0);
    s.cap(2.65, &sail[3].1, true, TINT, -1.0);
    s.block((-0.36, 0.36), (3.405, 3.415), (0.25, 1.15), [0.03, 0.03, 0.04], 0.0);
    s.block((-0.40, 0.40), (3.42, 3.52), (0.20, 1.25), STEEL, -19.0);
    s.pair((0.42, 0.46), (3.40, 4.05), (-0.45, -0.41), STEEL, 0.0);
    s.pair((0.42, 0.46), (3.40, 4.05), (1.45, 1.49), STEEL, 0.0);
    s.pair((0.42, 0.46), (4.01, 4.05), (-0.45, 1.49), STEEL, 0.0);
    s.block((-0.05, 0.05), (3.35, 5.0), (1.85, 1.95), STEEL, 0.0);
    s.block((-0.09, 0.09), (4.85, 5.02), (1.80, 2.08), DARK, 0.0);
    s.block((-0.06, 0.06), (3.30, 3.44), (2.05, 2.20), LAMP, 1.0);
    // Rungs from the walkway to the hatch
    for i in 0..5 {
        s.block((-0.24, 0.24), (1.90 + i as f32 * 0.32, 1.95 + i as f32 * 0.32), (-1.36, -1.30), STEEL, 0.0);
    }
    // Planes and rudders
    if fine {
        for m in [-1.0f32, 1.0] { s.plate([[m * 1.45, 4.6], [m * 2.75, 4.2], [m * 2.75, 3.5], [m * 1.45, 3.2]], [-0.11, 0.07], TINT, -1.0); }
    } else {
        s.pair((1.50, 2.75), (-0.10, 0.06), (3.4, 4.5), [0.22, 0.24, 0.27], 0.0);
    }
    for m in [-1.0f32, 1.0] {
        s.plate([[m * 0.60, -5.9], [m * 2.45, -6.9], [m * 2.45, -7.7], [m * 0.55, -7.4]], [-0.08, 0.08], TINT, -1.0);
        s.fin([[m * 0.60, -5.9], [m * 2.20, -6.9], [m * 2.20, -7.7], [m * 0.55, -7.4]], [-0.08, 0.08], TINT, -1.0);
    }
    // Ducted propeller
    let (duct, bore) = (round(0.0, 0.0, 1.05, N), round(0.0, 0.0, 0.94, N));
    s.loft(&[(-8.95, duct.clone()), (-8.15, duct)], |_| (DARK, 0.0));
    for j in 0..N {
        let (a, b) = (bore[j], bore[(j + 1) % N]);
        // Seen from inside
        s.face([[a[0], a[1], -8.95], [b[0], b[1], -8.95], [b[0], b[1], -8.15], [a[0], a[1], -8.15]], [a[0] * 2.0, a[1] * 2.0, -8.55], STEEL, 0.0);
    }
    s.block((-0.16, 0.16), (-0.16, 0.16), (-8.85, -8.2), STEEL, -13.0);
    for k in 0..5 {
        let a = k as f32 * std::f32::consts::TAU / 5.0;
        let (si, co) = a.sin_cos();
        let at = |r: f32, side: f32, z: f32| [si * r + co * side, co * r - si * side, z];
        let blade = [at(0.12, -0.10, -8.45), at(0.90, -0.22, -8.35), at(0.90, 0.22, -8.68), at(0.12, 0.10, -8.58)];
        s.face(blade, [0.0, 0.0, -20.0], [0.80, 0.62, 0.26], -13.0);
        s.face(blade, [0.0, 0.0, 20.0], [0.80, 0.62, 0.26], -13.0);
    }
    // Headlights, portholes, skids
    s.pair((1.05, 1.45), (-1.35, -0.95), (5.6, 6.35), DARK, 0.0);
    s.pair((1.10, 1.40), (-1.30, -1.00), (6.34, 6.40), LAMP, 1.0);
    for z in if fine { &[][..] } else { &[-2.4f32, -0.6, 1.2, 3.0][..] }.iter().copied() {
        s.pair((1.60, 1.70), (0.24, 0.62), (z - 0.19, z + 0.19), STEEL, 0.0);
        s.pair((1.68, 1.72), (0.30, 0.56), (z - 0.13, z + 0.13), [0.62, 0.50, 0.28], 1.0);
    }
    s.pair((0.75, 0.95), (-2.05, -1.85), (-3.4, 4.0), DARK, 0.0);
    for z in [-2.6f32, 3.0] {
        s.pair((0.78, 0.92), (-1.90, -1.30), (z - 0.1, z + 0.1), DARK, 0.0);
    }
    s.done()
}

/// Opening in the belly of the liner: from and to along it, half its width.
const HATCH: [f32; 3] = [-5.2, -1.7, 0.97];

/// The lobby above the ramp of the liner, with a way into the cabin on either side.
fn lobby(s: &mut Shape) {
    let ([z0, z1, w], floor, top, end) = (HATCH, -0.63f32, 1.62f32, 0.25f32);
    let (wall, trim, soft) = ([0.80, 0.79, 0.75], [0.26, 0.29, 0.34], [0.33, 0.20, 0.13]);
    let belly = |z: f32| if z < z1 { -0.24 - 0.38 * (z - z0) / (z1 - z0) } else { floor };
    let (d0, d1, lintel) = (-1.50f32, -0.40f32, 1.45f32);
    s.face([[-w, floor, z1 - 0.1], [w, floor, z1 - 0.1], [w, floor, end], [-w, floor, end]], [0.0, -9.0, 0.0], soft, 0.0);
    s.face([[-w, top, z0], [w, top, z0], [w, top, end], [-w, top, end]], [0.0, 9.0, 0.0], wall, 0.0);
    s.face([[-w, belly(z0), z0], [w, belly(z0), z0], [w, top, z0], [-w, top, z0]], [0.0, 0.0, -20.0], wall, 0.0);
    s.face([[-w, floor, end], [w, floor, end], [w, top, end], [-w, top, end]], [0.0, 0.0, 20.0], wall, 0.0);
    // Straight on, the closed door of the crew, and a map of the line beside it
    s.block((-0.44, 0.44), (floor, 1.42), (end - 0.03, end), trim, 0.0);
    s.block((-0.12, 0.12), (0.86, 1.16), (end - 0.04, end), [0.30, 0.72, 1.0], 1.0);
    s.block((0.56, 0.90), (0.40, 0.92), (end - 0.02, end), [0.52, 0.80, 0.74], 1.0);
    for m in [-1.0f32, 1.0] {
        let x = m * w;
        let out = [m * 20.0, 0.0, -2.0];
        for i in 0..4 {
            let at = |i: usize| z0 + (z1 - z0) * i as f32 / 4.0;
            let (a, b) = (at(i), at(i + 1));
            s.face([[x, belly(a), a], [x, belly(b), b], [x, top, b], [x, top, a]], out, wall, 0.0);
        }
        s.face([[x, floor, z1], [x, floor, d0], [x, top, d0], [x, top, z1]], out, wall, 0.0);
        s.face([[x, floor, d1], [x, floor, end], [x, top, end], [x, top, d1]], out, wall, 0.0);
        s.face([[x, lintel, d0], [x, lintel, d1], [x, top, d1], [x, top, d0]], out, wall, 0.0);
        // The passage behind the doorway
        let deep = m * 1.80;
        s.face([[x, floor, d0], [x, floor, d1], [deep, floor, d1], [deep, floor, d0]], [0.0, -9.0, 0.0], soft, 0.0);
        s.face([[x, lintel, d0], [x, lintel, d1], [deep, lintel, d1], [deep, lintel, d0]], [0.0, 9.0, 0.0], [0.80, 0.70, 0.52], 1.0);
        s.face([[deep, floor, d0], [deep, floor, d1], [deep, lintel, d1], [deep, lintel, d0]], out, trim, 0.0);
        for (z, far) in [(d0, -20.0f32), (d1, 20.0)] {
            s.face([[x, floor, z], [deep, floor, z], [deep, lintel, z], [x, lintel, z]], [m * 1.4, 0.0, far], wall, 0.0);
            s.block((x.min(x - m * 0.03), x.max(x - m * 0.03)), (floor, lintel + 0.05), (z - 0.04, z + 0.04), trim, 0.0);
        }
        // Lights along the ceiling, handrails, a frame around the hole
        s.block((m * 0.62 - 0.06, m * 0.62 + 0.06), (top - 0.03, top), (z0 + 0.2, end - 0.2), [1.0, 0.90, 0.72], 1.0);
        s.wire([x - m * 0.07, 0.42, z0 + 0.3], [x - m * 0.07, 0.32, z1], 0.022, STEEL, 0.0);
        for z in [z0 + 0.4, 0.5 * (z0 + z1), z1 - 0.1] { s.wire([x, 0.37, z], [x - m * 0.07, 0.37, z], 0.014, STEEL, 0.0); }
        s.tube([x, belly(z0) - 0.005, z0], [x, belly(z1) - 0.005, z1], (0.035, 0.035), 6, DARK, 0.0);
    }
    for (z, y) in [(z0, belly(z0)), (z1, floor)] { s.tube([-w, y - 0.005, z], [w, y - 0.005, z], (0.035, 0.035), 6, DARK, 0.0); }
}

/// Passenger ship, 28 m long, two engines on short wings. The origin is 2.37 m above the feet of its legs; ramp and legs
/// move like those of the small spaceship.
pub fn build_liner(fine: bool) -> (Vec<f32>, Vec<u16>) {
    let mut s = Shape(VoxelActorBuilder::new(), fine);
    let grey = [0.34, 0.37, 0.42];
    let ring = |w: f32, t: f32, b: f32| {
        let m = b + (t - b) * 0.42;
        both(&[[-w * 0.52, t], [-w * 0.90, m + (t - m) * 0.55], [-w, m], [-w * 0.62, b]])
    };
    let hull = [
        (-11.6, ring(1.30, 2.70, 1.50)), (-8.4, ring(2.30, 3.35, 0.75)), (-6.3, ring(2.80, 3.55, 0.10)), (-5.2, ring(2.95, 3.62, -0.60)),
        (0.0, ring(3.05, 3.70, -0.62)), (8.0, ring(2.95, 3.50, -0.62)), (12.0, ring(2.25, 2.55, -0.50)), (14.8, ring(1.20, 1.35, -0.20)), (16.2, ring(0.35, 0.55, 0.10)),
    ];
    let paint = |j: usize| match j {
        3 => (grey, 0.0),
        1 | 5 => (TINT, -1.0),
        _ => (WHITE, 0.0),
    };
    let net = if fine {
        // The belly rises towards the stern as the closed ramp does, and is open above it
        let mut l = hull.to_vec();
        l[3].1 = ring(2.95, 3.62, -0.24);
        l.insert(4, (HATCH[1], ring(3.02, 3.67, -0.62)));
        let mut net = Shape::weave(&l);
        for r in &mut net {
            let w = (r[12][0] - r[9][0]).abs() * 0.5;
            for (j, m) in [(10, r[9][0].signum()), (11, r[12][0].signum())] {
                r[j][0] = m * HATCH[2].min(w * 0.6);
            }
        }
        s.cover(&net, |j, z| if j == 10 && z > HATCH[0] && z < HATCH[1] { None } else { Some(paint(j / 3)) });
        net
    } else {
        s.loft(&hull, paint)
    };
    s.cap(-11.6, &hull[0].1, false, DARK, 0.0);
    s.cap(16.2, &hull[8].1, true, WHITE, 0.0);
    // Two decks of windows, the upper one with fewer
    if fine {
        let zs: Vec<f32> = (0..16).map(|i| -5.2 + 0.98 * i as f32).collect();
        s.panes(&net, 1.66, &zs, (0.27, 0.23), STEEL, ([0.72, 0.60, 0.42], 1.0));
        s.panes(&net, 2.62, &zs[1..12], (0.25, 0.19), STEEL, ([0.72, 0.60, 0.42], 1.0));
        s.seams(&net, &[-8.4, -6.2, -1.6, 2.2, 5.0, 7.8, 10.6, 13.2, 15.2], [0.22, 0.24, 0.27]);
        // Doors of the crew and the hold
        for m in [-1.0f32, 1.0] {
            for (z, w) in [(9.9f32, 0.45f32), (-7.3, 0.6)] {
                let x = |z: f32, y: f32| m * (Shape::girth(&net, z, y).0 + 0.012);
                let (y0, y1) = if z > 0.0 { (0.25, 1.75) } else { (1.1, 2.3) };
                let q = [[z - w, y0], [z + w, y0], [z + w, y1], [z - w, y1]];
                for k in 0..4 {
                    let (a, b) = (q[k], q[(k + 1) % 4]);
                    for i in 0..4 {
                        let at = |t: f32| { let (z, y) = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t); [x(z, y), y, z] };
                        s.wire(at(i as f32 / 4.0), at((i + 1) as f32 / 4.0), 0.018, DARK, 0.0);
                    }
                }
            }
        }
    }
    for i in 0..if fine { 0 } else { 15 } {
        let z = -5.4 + 0.98 * i as f32;
        s.pair((2.50, 2.97), (1.42, 1.86), (z, z + 0.52), [0.72, 0.60, 0.42], 1.0);
    }
    s.pair((2.60, 3.075), (1.02, 1.12), (-5.0, 9.2), [0.30, 0.72, 1.0], 1.0);
    // Bridge
    let roof = |w: f32, y: f32, h: f32| both(&[[-w * 0.6, y + h], [-w, y]]);
    s.loft(&[(8.8, roof(1.5, 3.2, 0.10)), (10.4, roof(1.7, 2.75, 0.75)), (12.0, roof(1.5, 2.25, 0.62)), (13.9, roof(0.9, 1.55, 0.15))], |_| ([0.06, 0.12, 0.18], 0.0));
    // Roof: spine, antennas, fin
    s.block((-0.7, 0.7), (3.55, 4.05), (-7.4, 6.4), WHITE, 0.0);
    for i in 0..6 {
        let z = -6.6 + 2.1 * i as f32;
        s.block((-0.5, 0.5), (4.05, 4.12), (z, z + 1.2), DARK, 0.0);
    }
    s.fin([[3.6, -5.6], [7.6, -10.4], [7.6, -12.2], [2.8, -11.2]], [-0.12, 0.12], TINT, -1.0);
    s.block((-0.14, 0.14), (7.55, 7.75), (-12.2, -10.6), [1.0, 0.20, 0.12], 1.0);
    for m in [-1.0f32, 1.0] {
        s.plate([[m * 2.5, 2.6], [m * 5.0, -1.6], [m * 5.0, -7.6], [m * 2.2, -8.4]], [1.45, 1.85], WHITE, 0.0);
        s.plate([[m * 2.5, 3.2], [m * 5.0, -1.0], [m * 5.0, -1.6], [m * 2.5, 2.6]], [1.5, 1.8], TINT, -1.0);
        let cx = m * 5.6;
        let shell = [(-9.4, 1.05), (-8.0, 1.38), (-2.2, 1.45), (-0.6, 1.15)].map(|(z, r)| (z, round(cx, 1.65, r, 14)));
        s.loft(&shell, |j| if j == 6 || j == 7 { (grey, 0.0) } else { (WHITE, 0.0) });
        if fine {
            s.intake([cx, 1.65, -0.58], 1.15);
            s.bell([cx, 1.65, -9.95], 0.98);
            for z in [-7.4f32, -5.6, -2.3, -1.4] { s.hoop((cx, 1.65, z), if z < -7.0 { 1.41 } else if z > -2.0 { 1.31 } else { 1.455 }, 0.014, [0.22, 0.24, 0.27], 0.0); }
        }
        s.loft(&[(-4.4, round(cx, 1.65, 1.50, 14)), (-3.4, round(cx, 1.65, 1.50, 14))], |_| (TINT, -1.0));
        s.cap(-0.6, &shell[3].1, true, DARK, 0.0);
        s.cap(-9.4, &shell[0].1, false, DARK, 0.0);
        if !fine { s.block((cx - 0.68, cx + 0.68), (0.97, 2.33), (-9.47, -9.4), [0.30, 0.72, 1.0], 3.0); }
        s.block((cx - 0.40, cx + 0.40), (0.10, 0.18), (-5.6, -4.8), [0.30, 0.72, 1.0], 3.0);
        let c = if m < 0.0 { [1.0, 0.12, 0.08] } else { [0.10, 1.0, 0.35] };
        s.block((cx + m * 1.40 - 0.07, cx + m * 1.40 + 0.07), (1.55, 1.78), (-3.0, -2.4), c, 1.0);
    }
    s.pair((0.42, 0.86), (-0.02, 0.22), (14.6, 15.0), LAMP, 1.0);
    // Way in behind the ramp
    if fine {
        lobby(&mut s);
    } else {
        s.face([[-0.95, -0.63, -1.80], [0.95, -0.63, -1.80], [0.95, -0.61, -5.18], [-0.95, -0.61, -5.18]], [0.0, 5.0, -3.0], [0.80, 0.70, 0.52], 1.0);
    }
    s.plate([[-0.92, -1.80], [0.92, -1.80], [0.92, -5.15], [-0.92, -5.15]], [-0.72, -0.65], grey, -15.0);
    for i in 0..9 {
        let z = -2.1 - i as f32 * 0.35;
        s.block((-0.80, 0.80), (-0.65, -0.625), (z - 0.05, z), [0.85, 0.62, 0.12], -15.0);
    }
    for (x, z) in [(0.0f32, 10.6f32), (-1.7, 0.6), (1.7, 0.6)] {
        s.block((x - 0.13, x + 0.13), (-2.20, -0.40), (z - 0.13, z + 0.13), STEEL, -14.0);
        s.block((x - 0.24, x + 0.24), (-1.30, -0.40), (z - 0.24, z + 0.24), grey, -14.0);
        if fine {
            s.tube([x, -2.37, z], [x, -2.20, z], (0.62, 0.50), 20, DARK, -14.0);
            s.tube([x, -2.20, z], [x, -2.02, z], (0.30, 0.16), 14, STEEL, -14.0);
            s.tube([x, -1.95, z + 0.18], [x, -0.60, z + 0.62], (0.07, 0.07), 10, STEEL, -14.0);
        } else {
            s.block((x - 0.50, x + 0.50), (-2.37, -2.20), (z - 0.62, z + 0.62), DARK, -14.0);
        }
    }
    s.done()
}

/// A spaceship for a small crew, 14 m long: a flat hull between two ring drives. The origin is in the middle of it.
pub fn build_spaceship(fine: bool) -> (Vec<f32>, Vec<u16>) {
    let mut s = Shape(VoxelActorBuilder::new(), fine);
    let grey = [0.30, 0.33, 0.38];
    let ring = |w: f32, t: f32, b: f32| {
        let m = b + (t - b) * 0.42;
        both(&[[-w * 0.52, t], [-w * 0.90, m + (t - m) * 0.55], [-w, m], [-w * 0.62, b]])
    };
    let hull = [
        (-5.6, ring(1.35, 0.95, -0.10)),
        (-4.8, ring(1.75, 1.20, -0.22)),
        (-1.8, ring(2.08, 1.42, -0.60)),
        (2.4, ring(1.95, 1.25, -0.60)),
        (4.8, ring(1.40, 0.82, -0.46)),
        (6.4, ring(0.80, 0.46, -0.28)),
        (7.4, ring(0.26, 0.16, -0.10)),
    ];
    let net = s.loft(&hull, |j| match j {
        2 | 4 => (grey, 0.0),
        3 => (DARK, 0.0),
        1 | 5 => (TINT, -1.0),
        _ => (WHITE, 0.0),
    });
    s.cap(-5.6, &hull[0].1, false, DARK, 0.0);
    s.cap(7.4, &hull[6].1, true, WHITE, 0.0);
    if fine {
        s.seams(&net, &[-4.0, -2.6, -1.2, 0.2, 1.6, 3.0, 4.6, 5.8], [0.20, 0.22, 0.25]);
        for m in [-1.0f32, 1.0] {
            // Little jets for turning, grab bars, a lamp on the belly, probes at the nose
            for z in [5.2f32, -4.2] {
                let (x, n) = Shape::girth(&net, z, 0.10);
                for e in [-0.13f32, 0.13] { s.tube([m * (x - 0.05), 0.10, z + e], [m * (x + 0.07 * n[0]), 0.10, z + e], (0.035, 0.06), 10, DARK, 0.0); }
            }
            let x = m * (Shape::girth(&net, 0.4, 0.62).0 + 0.06);
            s.wire([x, 0.62, 0.0], [x, 0.62, 0.9], 0.018, STEEL, 0.0);
            for z in [0.0f32, 0.9] { s.wire([x, 0.62, z], [x - m * 0.15, 0.62, z], 0.018, STEEL, 0.0); }
            s.wire([m * 0.16, 0.0, 7.2], [m * 0.20, 0.0, 8.0], 0.014, STEEL, 0.0);
        }
        for x in [-0.65f32, 0.65] { s.bell([x, 0.50, -6.02], 0.30); }
    }
    // Canopy
    let roof = |w: f32, y: f32, h: f32| both(&[[-w * 0.5, y + h], [-w, y]]);
    let glass = [(1.0, roof(0.78, 1.28, 0.10)), (2.0, roof(1.00, 1.18, 0.62)), (3.4, roof(0.95, 0.98, 0.62)), (5.4, roof(0.48, 0.60, 0.12))];
    s.loft(&glass, |_| ([0.07, 0.14, 0.20], 0.0));
    for z in [2.0f32, 3.4] {
        let (w, y) = if z < 3.0 { (1.02, 1.18) } else { (0.97, 0.98) };
        s.loft(&[(z - 0.05, roof(w, y, 0.645)), (z + 0.05, roof(w, y, 0.645))], |_| (WHITE, 0.0));
    }
    // Spine with vents and a fin
    s.block((-0.42, 0.42), (1.18, 1.56), (-4.4, 0.9), WHITE, 0.0);
    for i in 0..5 {
        s.block((-0.30, 0.30), (1.56, 1.60), (-3.9 + i as f32 * 0.9, -3.4 + i as f32 * 0.9), DARK, 0.0);
    }
    s.fin([[1.45, -2.6], [2.95, -4.7], [2.95, -5.7], [1.05, -5.2]], [-0.07, 0.07], TINT, -1.0);
    s.block((-0.09, 0.09), (2.90, 3.02), (-5.7, -4.8), [1.0, 0.20, 0.12], 1.0);
    // Wings to the drives, and their rings
    for m in [-1.0f32, 1.0] {
        s.plate([[m * 1.7, 1.2], [m * 3.3, -0.4], [m * 3.3, -3.6], [m * 1.6, -4.6]], [0.02, 0.24], WHITE, 0.0);
        s.plate([[m * 1.7, 1.55], [m * 3.3, -0.1], [m * 3.3, -0.4], [m * 1.7, 1.2]], [0.04, 0.22], TINT, -1.0);
        let cx = m * 4.15;
        let shell = [(-5.0, 0.86), (-4.2, 1.06), (0.2, 1.10), (1.2, 0.92)].map(|(z, r)| (z, round(cx, 0.12, r, 12)));
        s.loft(&shell, |j| if j == 5 || j == 6 { (grey, 0.0) } else { (WHITE, 0.0) });
        if fine {
            s.intake([cx, 0.12, 1.22], 0.92);
            s.bell([cx, 0.12, -5.46], 0.80);
            for z in [-3.9f32, -2.7, -0.2] { s.hoop((cx, 0.12, z), 1.085, 0.013, [0.20, 0.22, 0.25], 0.0); }
        }
        s.loft(&[(-1.5, round(cx, 0.12, 1.16, 12)), (-0.9, round(cx, 0.12, 1.16, 12))], |_| (TINT, -1.0));
        for z in [-1.5f32, -0.9] {
            s.cap(z, &round(0.0, 0.12, 1.16, 12).iter().map(|p| [p[0] + cx, p[1]]).collect(), z > -1.0, TINT, -1.0);
        }
        s.cap(1.2, &shell[3].1, true, DARK, 0.0);
        s.cap(-5.0, &shell[0].1, false, DARK, 0.0);
        if !fine {
            s.block((cx - 0.10, cx + 0.10), (0.02, 0.22), (1.2, 1.75), STEEL, 0.0);
            s.block((cx - 0.55, cx + 0.55), (-0.43, 0.67), (-5.06, -5.0), [0.30, 0.72, 1.0], 3.0);
            s.block((cx - 0.75, cx + 0.75), (0.06, 0.18), (1.2, 1.26), [0.30, 0.72, 1.0], 1.0);
        }
        // Hover jets under them
        s.block((cx - 0.30, cx + 0.30), (-1.02, -0.96), (-2.6, -1.9), [0.30, 0.72, 1.0], 3.0);
        let c = if m < 0.0 { [1.0, 0.12, 0.08] } else { [0.10, 1.0, 0.35] };
        s.block((cx + m * 1.04 - 0.05, cx + m * 1.04 + 0.05), (0.06, 0.20), (-0.4, 0.0), c, 1.0);
    }
    if !fine { s.pair((0.35, 0.95), (0.30, 0.70), (-5.68, -5.6), [0.30, 0.72, 1.0], 3.0); }
    s.pair((0.34, 0.62), (-0.14, 0.02), (6.3, 6.62), LAMP, 1.0);
    // Way in: a lit opening in the belly behind the ramp
    s.face([[-0.75, -0.615, -1.85], [0.75, -0.615, -1.85], [0.75, -0.235, -4.85], [-0.75, -0.235, -4.85]], [0.0, 5.0, -3.0], [0.55, 0.62, 0.70], 0.0);
    s.plate([[-0.72, -1.80], [0.72, -1.80], [0.72, -5.15], [-0.72, -5.15]], [-0.70, -0.63], grey, -15.0);
    for i in 0..9 {
        let z = -2.1 - i as f32 * 0.35;
        s.block((-0.60, 0.60), (-0.63, -0.605), (z - 0.05, z), [0.85, 0.62, 0.12], -15.0);
    }
    // Three legs
    for (x, z) in [(0.0f32, 4.0f32), (-1.55, -1.1), (1.55, -1.1)] {
        s.block((x - 0.09, x + 0.09), (-2.25, -0.40), (z - 0.09, z + 0.09), STEEL, -14.0);
        s.block((x - 0.15, x + 0.15), (-1.35, -0.40), (z - 0.15, z + 0.15), grey, -14.0);
        if fine {
            s.tube([x, -2.40, z], [x, -2.26, z], (0.42, 0.34), 20, DARK, -14.0);
            s.tube([x, -2.26, z], [x, -2.10, z], (0.20, 0.11), 14, STEEL, -14.0);
            s.tube([x, -2.00, z + 0.12], [x, -0.70, z + 0.42], (0.045, 0.045), 8, STEEL, -14.0);
        } else {
            s.block((x - 0.34, x + 0.34), (-2.40, -2.25), (z - 0.42, z + 0.42), DARK, -14.0);
        }
    }
    s.done()
}
