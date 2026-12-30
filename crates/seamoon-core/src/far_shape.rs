//! What is left of a vehicle when it is seen from afar: only the triangles that show from outside.
//!
//! The mesh is drawn small from many sides into a depth picture; a triangle that wins no pixel (seats, floors,
//! linings, bolts) is left out. The shape itself stays the same, so nothing jumps when the two are swapped.

type Mesh = (Vec<f32>, Vec<u16>);
const STRIDE: usize = 10;

/// Corners closer together than `cell` metres become one, each with its own light and colour, and what shrinks to a line goes.
fn melt(mesh: Mesh, cell: f32) -> Mesh {
    let (mut v, idx) = mesh;
    let mut heaps: std::collections::HashMap<([i32; 3], i32), ([f32; 3], f32)> = std::collections::HashMap::new();
    // Parts that move or belong to one make only stay by themselves
    let key = |c: &[f32]| ([0, 1, 2].map(|k| (c[k] / cell).round() as i32), if (-1.6..=2.6).contains(&c[9]) { ((c[9] - (c[9] + 0.5).floor()) * 10.0).round() as i32 } else { (c[9] * 10.0).round() as i32 });
    for c in v.chunks_exact(STRIDE) {
        let h = heaps.entry(key(c)).or_insert(([0.0; 3], 0.0));
        (0..3).for_each(|k| h.0[k] += c[k]);
        h.1 += 1.0;
    }
    let keys: Vec<_> = v.chunks_exact(STRIDE).map(key).collect();
    for (c, k) in v.chunks_exact_mut(STRIDE).zip(&keys) {
        let h = &heaps[k];
        (0..3).for_each(|i| c[i] = h.0[i] / h.1);
    }
    let mut out = Vec::with_capacity(idx.len());
    let mut had = std::collections::HashSet::new();
    for t in idx.chunks_exact(3) {
        let k = [t[0], t[1], t[2]].map(|i| keys[i as usize]);
        if k[0] == k[1] || k[1] == k[2] || k[0] == k[2] {
            continue;
        }
        // Two that have come to lie on each other: the first will do
        let mut same = k;
        same.sort();
        let n = v[t[0] as usize * STRIDE + 3..][..3].iter().map(|x| x.round() as i32).collect::<Vec<_>>();
        if had.insert((same, n)) {
            out.extend_from_slice(t);
        }
    }
    let (mut verts, mut new) = (Vec::new(), vec![u16::MAX; v.len() / STRIDE]);
    for i in &mut out {
        let o = *i as usize;
        if new[o] == u16::MAX {
            new[o] = (verts.len() / STRIDE) as u16;
            verts.extend_from_slice(&v[o * STRIDE..(o + 1) * STRIDE]);
        }
        *i = new[o];
    }
    (verts, out)
}

/// `mesh` without what cannot be seen when it is `side` pixels large. The parts of each make of car (`carPart` in the shaders) are looked at apart.
/// With `makes` false there are none, as with ships.
pub fn from_afar(mesh: &Mesh, side: usize, makes: bool) -> Mesh {
    let (v, idx) = mesh;
    let at = |i: u16| [v[i as usize * STRIDE], v[i as usize * STRIDE + 1], v[i as usize * STRIDE + 2]];
    let with_makes = makes;
    let make = |i: u16| {
        if !with_makes { return 0; }
        let flag = v[i as usize * STRIDE + 9];
        let f = flag - (flag + 0.5).floor();
        if !(-1.5..=2.5).contains(&flag) { 0 } else if (f - 0.2).abs() < 0.03 { 1 } else if (f - 0.4).abs() < 0.03 { 2 } else if (f - 0.1).abs() < 0.03 { 3 } else if (f + 0.1).abs() < 0.03 { 4 }
            else if (f - 0.32).abs() < 0.015 { 5 } else if (f + 0.42).abs() < 0.03 { 6 } else if (f + 0.32).abs() < 0.03 { 7 } else { 0 }
    };
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for &i in idx {
        let p = at(i);
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let mid = [0, 1, 2].map(|k| (lo[k] + hi[k]) * 0.5);
    let reach = (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f32>().sqrt() * 0.5;
    let scale = side as f32 * 0.5 / reach.max(1e-6);
    let tris = idx.len() / 3;
    let mut seen = vec![false; tris];
    let mut makes: Vec<u8> = idx.iter().map(|&i| make(i)).collect();
    makes.sort_unstable();
    makes.dedup();
    // What every kind has is no kind of its own
    if makes.iter().any(|m| !matches!(m, 0 | 7)) {
        makes.retain(|m| !matches!(m, 0 | 7));
    }
    for which in makes {
        for turn in 0..9 {
            for lift in [0.06f32, 0.45, 1.0] {
                let (s, c) = (turn as f32 * std::f32::consts::TAU / 9.0 + lift).sin_cos();
                let (sl, cl) = lift.sin_cos();
                let eye = [s * cl, sl, c * cl];
                let (right, up) = ([c, 0.0, -s], [-s * sl, cl, -c * sl]);
                let on = |a: [f32; 3], p: [f32; 3]| (0..3).map(|k| a[k] * (p[k] - mid[k])).sum::<f32>();
                let mut depth = vec![(f32::MIN, usize::MAX); side * side];
                for t in 0..tris {
                    let i = [idx[t * 3], idx[t * 3 + 1], idx[t * 3 + 2]];
                    let m = make(i[0]);
                    let n = &v[i[0] as usize * STRIDE + 3..i[0] as usize * STRIDE + 6];
                    let (a, b, d) = (at(i[0]), at(i[1]), at(i[2]));
                    // Which way it faces, by its corners; the winding is told by the normal
                    let (e1, e2) = ([0, 1, 2].map(|k| b[k] - a[k]), [0, 1, 2].map(|k| d[k] - a[k]));
                    let mut g = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
                    if (0..3).map(|k| g[k] * n[k]).sum::<f32>() < 0.0 {
                        g = g.map(|x| -x);
                    }
                    // The frame below all the wagons (7) is there with every load, but not with the locomotive (1)
                    if (m > 0 && m != which && (m != 7 || which == 1)) || (0..3).map(|k| g[k] * eye[k]).sum::<f32>() <= 0.0 {
                        continue;
                    }
                    let q = [a, b, d].map(|p| [on(right, p) * scale + side as f32 * 0.5, on(up, p) * scale + side as f32 * 0.5, on(eye, p)]);
                    let area = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[1][1] - q[0][1]) * (q[2][0] - q[0][0]);
                    if area.abs() < 1e-6 {
                        continue;
                    }
                    let span = |k: usize| {
                        let (l, h) = (q[0][k].min(q[1][k]).min(q[2][k]), q[0][k].max(q[1][k]).max(q[2][k]));
                        ((l - 0.5).ceil().max(0.0) as usize, ((h - 0.5).floor().max(-1.0) + 1.0).min(side as f32) as usize)
                    };
                    let ((x0, x1), (y0, y1)) = (span(0), span(1));
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let p = [x as f32 + 0.5, y as f32 + 0.5];
                            let w = |a: [f32; 3], b: [f32; 3]| ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / area;
                            let (w2, w0, w1) = (w(q[0], q[1]), w(q[1], q[2]), w(q[2], q[0]));
                            if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                                let z = w0 * q[0][2] + w1 * q[1][2] + w2 * q[2][2];
                                let here = &mut depth[y * side + x];
                                if z > here.0 {
                                    *here = (z, t);
                                }
                            }
                        }
                    }
                }
                for (_, t) in depth {
                    if t != usize::MAX {
                        seen[t] = true;
                    }
                }
            }
        }
    }
    let (mut verts, mut out, mut new) = (Vec::new(), Vec::new(), vec![u16::MAX; v.len() / STRIDE]);
    for t in (0..tris).filter(|&t| seen[t]) {
        for &i in &idx[t * 3..t * 3 + 3] {
            let i = i as usize;
            if new[i] == u16::MAX {
                new[i] = (verts.len() / STRIDE) as u16;
                verts.extend_from_slice(&v[i * STRIDE..(i + 1) * STRIDE]);
            }
            out.push(new[i]);
        }
    }
    melt((verts, out), reach * 2.0 / side as f32 * 0.8)
}

#[cfg(test)]
mod tests {
    use crate::living_city::build_all_actor_meshes;

    #[test]
    fn vehicles_get_lighter_from_afar() {
        let all = build_all_actor_meshes(false);
        // The road and railway ones, a spacecraft, a liner; each step from the one before,
        // but for the goods cars, which would lose their thin upper parts
        for (k, m, side, far) in [0, 1, 2, 3, 4, 16, 17].into_iter().flat_map(|k| {
            let mut last = all[k].clone();
            [100, 40, 20].map(|side| { last = super::from_afar(if k == 4 { &all[k] } else { &last }, side, k < 5); (k, &all[k], side, last.clone()) })
        }) {
            println!("FAR {k}: {} -> {}", m.1.len() / 3, far.1.len() / 3);
            assert!(far.1.len() <= m.1.len() && far.1.len() > 60);
            // The thin arms of the pantograph may go, and the probes at the nose of the spacecraft, as thick as a finger
            let reach = |m: &super::Mesh| (0..3).map(|a| m.0.chunks(super::STRIDE).filter(|c| (c[9] + 0.2).abs() > 0.01 && !(k == 16 && c[2] > 7.45)).map(|c| c[a].abs()).fold(0.0, f32::max)).collect::<Vec<_>>();
            assert!(reach(m).iter().zip(reach(&far)).all(|(a, b)| (a - b).abs() < 0.03 + reach(m).into_iter().fold(0.0, f32::max) / side as f32), "vehicle {k} changed its size: {:?} {:?}", reach(m), reach(&far));
        }
    }

    #[test]
    fn all_goods_cars_are_there_from_afar() {
        let mesh = crate::goods::cars();
        for side in [100, 40, 20] {
            let far = super::from_afar(&mesh, side, true);
            for mark in [0.22f32, 0.42, 0.32, -0.42, 0.12] {
                let n = far.0.chunks(super::STRIDE).filter(|v| { let f = v[9]; (f - (f + 0.5).floor() - mark).abs() < 0.015 }).count();
                assert!(n > 20, "only {n} corners left of {mark} at {side}");
            }
        }
    }
}
