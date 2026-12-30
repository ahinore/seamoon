//! Double-precision 3D math for real-scale Earth–Moon space (meters)
//! plus Float32 GPU matrix helpers (column-major OpenGL / WebGL2 layout).

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DVec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl DVec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    pub const X: Self = Self { x: 1.0, y: 0.0, z: 0.0 };
    pub const Y: Self = Self { x: 0.0, y: 1.0, z: 0.0 };
    pub const Z: Self = Self { x: 0.0, y: 0.0, z: 1.0 };

    #[inline(always)]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    #[inline(always)]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    #[inline(always)]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline(always)]
    pub fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }

    #[inline(always)]
    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline(always)]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline(always)]
    pub fn len_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline(always)]
    pub fn len(self) -> f64 {
        self.len_sq().sqrt()
    }

    #[inline(always)]
    pub fn dist(self, o: Self) -> f64 {
        self.sub(o).len()
    }

    #[inline(always)]
    pub fn normalize(self) -> Self {
        let l = self.len();
        if l > 1e-18 {
            self.scale(1.0 / l)
        } else {
            Self::Y
        }
    }

    #[inline(always)]
    pub fn lerp(self, o: Self, t: f64) -> Self {
        Self::new(
            self.x + (o.x - self.x) * t,
            self.y + (o.y - self.y) * t,
            self.z + (o.z - self.z) * t,
        )
    }

    #[inline(always)]
    pub fn to_f32(self) -> [f32; 3] {
        [self.x as f32, self.y as f32, self.z as f32]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DQuat {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub w: f64,
}

impl DQuat {
    pub const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

    #[inline(always)]
    pub fn from_axis_angle(axis: DVec3, angle_rad: f64) -> Self {
        let a = axis.normalize();
        let half = angle_rad * 0.5;
        let (s, c) = half.sin_cos();
        Self { x: a.x * s, y: a.y * s, z: a.z * s, w: c }
    }

    #[inline(always)]
    pub fn mul(self, q: Self) -> Self {
        Self {
            x: self.w * q.x + self.x * q.w + self.y * q.z - self.z * q.y,
            y: self.w * q.y - self.x * q.z + self.y * q.w + self.z * q.x,
            z: self.w * q.z + self.x * q.y - self.y * q.x + self.z * q.w,
            w: self.w * q.w - self.x * q.x - self.y * q.y - self.z * q.z,
        }
    }

    #[inline(always)]
    pub fn normalize(self) -> Self {
        let l = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if l > 1e-18 {
            let inv = 1.0 / l;
            Self { x: self.x * inv, y: self.y * inv, z: self.z * inv, w: self.w * inv }
        } else {
            Self::IDENTITY
        }
    }

    #[inline(always)]
    pub fn rotate_vec(self, v: DVec3) -> DVec3 {
        let qv = DVec3::new(self.x, self.y, self.z);
        let t = qv.cross(v).scale(2.0);
        v.add(t.scale(self.w)).add(qv.cross(t))
    }

    /// Build right-handed camera basis quaternion from orthonormal right, up, back (-forward).
    pub fn from_basis(right: DVec3, up: DVec3, back: DVec3) -> Self {
        let m00 = right.x; let m01 = up.x; let m02 = back.x;
        let m10 = right.y; let m11 = up.y; let m12 = back.y;
        let m20 = right.z; let m21 = up.z; let m22 = back.z;
        let tr = m00 + m11 + m22;
        if tr > 0.0 {
            let s = (tr + 1.0).sqrt() * 2.0;
            Self {
                w: 0.25 * s,
                x: (m21 - m12) / s,
                y: (m02 - m20) / s,
                z: (m10 - m01) / s,
            }.normalize()
        } else if m00 > m11 && m00 > m22 {
            let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
            Self {
                w: (m21 - m12) / s,
                x: 0.25 * s,
                y: (m01 + m10) / s,
                z: (m02 + m20) / s,
            }.normalize()
        } else if m11 > m22 {
            let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
            Self {
                w: (m02 - m20) / s,
                x: (m01 + m10) / s,
                y: 0.25 * s,
                z: (m12 + m21) / s,
            }.normalize()
        } else {
            let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
            Self {
                w: (m10 - m01) / s,
                x: (m02 + m20) / s,
                y: (m12 + m21) / s,
                z: 0.25 * s,
            }.normalize()
        }
    }

    pub fn slerp(self, mut b: Self, t: f64) -> Self {
        let mut dot = self.x * b.x + self.y * b.y + self.z * b.z + self.w * b.w;
        if dot < 0.0 {
            dot = -dot;
            b = Self { x: -b.x, y: -b.y, z: -b.z, w: -b.w };
        }
        if dot > 0.9995 {
            return Self {
                x: self.x + (b.x - self.x) * t,
                y: self.y + (b.y - self.y) * t,
                z: self.z + (b.z - self.z) * t,
                w: self.w + (b.w - self.w) * t,
            }.normalize();
        }
        let theta0 = dot.clamp(-1.0, 1.0).acos();
        let theta = theta0 * t;
        let sin_theta = theta.sin();
        let sin_theta0 = theta0.sin();
        let s0 = theta.cos() - dot * sin_theta / sin_theta0;
        let s1 = sin_theta / sin_theta0;
        Self {
            x: self.x * s0 + b.x * s1,
            y: self.y * s0 + b.y * s1,
            z: self.z * s0 + b.z * s1,
            w: self.w * s0 + b.w * s1,
        }.normalize()
    }
}

/// Column-major 4x4 f32 matrix for WebGL2.
#[derive(Clone, Copy, Debug)]
pub struct Mat4(pub [f32; 16]);

impl Mat4 {
    pub fn identity() -> Self {
        Self([
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ])
    }

    /// Multiply `self * rhs` (column-major).
    pub fn mul(self, rhs: Self) -> Self {
        let a = &self.0;
        let b = &rhs.0;
        let mut out = [0.0f32; 16];
        for col in 0..4 {
            for row in 0..4 {
                out[col * 4 + row] =
                    a[row] * b[col * 4]
                    + a[4 + row] * b[col * 4 + 1]
                    + a[8 + row] * b[col * 4 + 2]
                    + a[12 + row] * b[col * 4 + 3];
            }
        }
        Self(out)
    }

    /// Camera view matrix from camera-relative position (`cam_rel`) and basis vectors.
    pub fn view_from_basis(cam_rel: DVec3, right: DVec3, up: DVec3, fwd: DVec3) -> Self {
        let back = fwd.neg();
        let tx = -right.dot(cam_rel);
        let ty = -up.dot(cam_rel);
        let tz = -back.dot(cam_rel);
        Self([
            right.x as f32, up.x as f32, back.x as f32, 0.0,
            right.y as f32, up.y as f32, back.y as f32, 0.0,
            right.z as f32, up.z as f32, back.z as f32, 0.0,
            tx as f32,      ty as f32,   tz as f32,     1.0,
        ])
    }

    /// Perspective projection matrix supporting BOTH:
    /// - Reversed-Z (`reversed_z = true`, requires `EXT_clip_control` with `ZERO_TO_ONE`): near -> 1.0, far -> 0.0
    /// - Standard WebGL2 Forward-Z (`reversed_z = false`, iOS Safari compatible): near -> -1.0, far -> +1.0
    pub fn perspective(fov_y_rad: f64, aspect: f64, near: f64, far: f64, reversed_z: bool) -> Self {
        let f = 1.0 / (fov_y_rad * 0.5).tan();
        let a = aspect.max(1e-4);
        if reversed_z {
            // Maps z_eye = -near -> z_ndc = 1.0, z_eye = -far -> z_ndc = 0.0 in [0, 1] clip depth
            let m22 = near / (far - near);
            let m32 = (far * near) / (far - near);
            Self([
                (f / a) as f32, 0.0,       0.0,         0.0,
                0.0,            f as f32,  0.0,         0.0,
                0.0,            0.0,       m22 as f32, -1.0,
                0.0,            0.0,       m32 as f32,  0.0,
            ])
        } else {
            // Standard OpenGL [-1, 1] clip depth
            let inv_nf = 1.0 / (near - far);
            let m22 = (far + near) * inv_nf;
            let m32 = (2.0 * far * near) * inv_nf;
            Self([
                (f / a) as f32, 0.0,       0.0,         0.0,
                0.0,            f as f32,  0.0,         0.0,
                0.0,            0.0,       m22 as f32, -1.0,
                0.0,            0.0,       m32 as f32,  0.0,
            ])
        }
    }

    /// Perspective projection matrix supporting BOTH Reversed-Z and Forward-Z, with optional
    /// Halton sub-pixel NDC jitter (`jitter_ndc_x/y` in [-1/w, +1/w]) for Temporal Anti-Aliasing!
    pub fn perspective_jittered(
        fov_y_rad: f64,
        aspect: f64,
        near: f64,
        far: f64,
        reversed_z: bool,
        jitter_ndc_x: f32,
        jitter_ndc_y: f32,
    ) -> Self {
        let mut m = Self::perspective(fov_y_rad, aspect, near, far, reversed_z);
        // Column 2 (indices 8, 9) adds (-jitter * z_eye) = (+jitter * w_clip) since w_clip = -z_eye!
        m.0[8] += jitter_ndc_x;
        m.0[9] += jitter_ndc_y;
        m
    }

    /// Right-handed orthographic projection matrix for cascaded Sun Shadow Maps.
    /// `zero_to_one = true` matches `EXT_clip_control(ZERO_TO_ONE)` (near -> 0.0, far -> 1.0);
    /// `zero_to_one = false` matches standard OpenGL [-1, 1] clip depth (near -> -1.0, far -> +1.0).
    pub fn ortho(half_w: f64, half_h: f64, near: f64, far: f64, zero_to_one: bool) -> Self {
        let sx = (1.0 / half_w.max(1e-4)) as f32;
        let sy = (1.0 / half_h.max(1e-4)) as f32;
        let inv_fn = 1.0 / (far - near).max(1e-4);
        if zero_to_one {
            let sz = (-inv_fn) as f32;
            let tz = (-near * inv_fn) as f32;
            Self([
                sx,  0.0, 0.0, 0.0,
                0.0, sy,  0.0, 0.0,
                0.0, 0.0, sz,  0.0,
                0.0, 0.0, tz,  1.0,
            ])
        } else {
            let sz = (-2.0 * inv_fn) as f32;
            let tz = (-(far + near) * inv_fn) as f32;
            Self([
                sx,  0.0, 0.0, 0.0,
                0.0, sy,  0.0, 0.0,
                0.0, 0.0, sz,  0.0,
                0.0, 0.0, tz,  1.0,
            ])
        }
    }

    /// Texture coordinate bias matrix mapping NDC [-1, 1]^3 -> UV/Depth [0, 1]^3.
    pub fn shadow_bias() -> Self {
        Self([
            0.5, 0.0, 0.0, 0.0,
            0.0, 0.5, 0.0, 0.0,
            0.0, 0.0, 0.5, 0.0,
            0.5, 0.5, 0.5, 1.0,
        ])
    }
}

#[inline(always)]
pub fn clamp01(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}

#[inline(always)]
pub fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

#[inline(always)]
pub fn lerp3(a: [f32; 3], b: [f32; 3], t: f64) -> [f32; 3] {
    let k = t.clamp(0.0, 1.0) as f32;
    [
        a[0] + (b[0] - a[0]) * k,
        a[1] + (b[1] - a[1]) * k,
        a[2] + (b[2] - a[2]) * k,
    ]
}

/// Length of the hypotenuse, by a plain square root: `hypot` is a slow library function on wasm, and guards against
/// numbers no distance here comes near.
pub trait Span: Copy {
    fn span(self, other: Self) -> Self;
}

impl Span for f64 {
    #[inline(always)]
    fn span(self, other: f64) -> f64 {
        (self * self + other * other).sqrt()
    }
}

impl Span for f32 {
    #[inline(always)]
    fn span(self, other: f32) -> f32 {
        (self * self + other * other).sqrt()
    }
}
