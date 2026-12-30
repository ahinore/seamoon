//! How surfaces throw light back, shared by the shaders of people and things: a glossy lobe by roughness, rough
//! undersides of cloth and plaster, the fuzz of fibres, and small relief that fades before it could flicker.

/// All of these leave out the division by pi, as the light in this program is given for a white surface facing it.
pub const MATERIAL_GLSL: &str = r#"
// Gloss of a surface with microscopic facets (GGX, Smith's shading in Hammon's short form, Schlick's edge)
float glossOf(float ndl, float ndv, float ndh, float ldh, float rough, float f0) {
  float a = max(rough * rough, 0.004), a2 = a * a, d = ndh * ndh * (a2 - 1.0) + 1.0;
  float shade = 0.5 / max(mix(2.0 * ndl * ndv, ndl + ndv, a), 0.02);
  return a2 / (d * d) * shade * (f0 + (1.0 - f0) * pow(1.0 - ldh, 5.0)) * ndl;
}
// Share of the sky seen in a surface so rough
float skyGloss(float ndv, float rough, float f0) {
  float e = pow(1.0 - ndv, 5.0);
  return f0 + (max(1.0 - rough, f0) - f0) * e;
}
// Rough matter is brighter against the light and flatter with it (Oren and Nayar)
float dullOf(float ndl, float ndv, float ldv, float rough) {
  float s = ldv - ndl * ndv, r2 = rough * rough;
  return 1.0 - 0.5 * r2 / (r2 + 0.33) + 0.45 * r2 / (r2 + 0.09) * (s > 0.0 ? s / max(max(ndl, ndv), 0.05) : 0.0);
}
// Fibres standing up from cloth catch the light at the edge (Estevez and Kulla)
float fuzzOf(float ndl, float ndv, float ndh, float rough) {
  float i = 1.0 / max(rough, 0.05);
  return (2.0 + i) * pow(max(1.0 - ndh * ndh, 0.0001), i * 0.5) * 0.125 / max(ndl + ndv - ndl * ndv, 0.1) * ndl;
}
// How much is left of a pattern repeating every `size` where a pixel is `px` wide
float seen(float size, float px) { return 1.0 - smoothstep(0.16, 0.36, px / size); }
// Turn a normal by relief `h` in metres at `at`
vec3 relief(vec3 n, vec3 at, float h) {
  vec3 dx = dFdx(at), dy = dFdy(at), r1 = cross(dy, n), r2 = cross(n, dx);
  float det = dot(dx, r1);
  vec3 g = sign(det) * (dFdx(h) * r1 + dFdy(h) * r2);
  float most = 0.9 * abs(det), l = length(g);
  return normalize(abs(det) * n - g * min(1.0, most / max(l, 1e-12)));
}
"#;

/// Light in rooms, for whoever has the frame's block of uniforms: lamps hang in rows under the ceiling, and what
/// is polished shows them, the walls and the windows.
pub const ROOM_LIGHT_GLSL: &str = r#"
const float LAMPS = 3.2;
const vec3 LAMPLIGHT = vec3(1.0, 0.88, 0.72);
void floorPlan(vec3 up, out vec3 t, out vec3 b) { t = normalize(cross(up, vec3(0.31, 0.90, 0.29))); b = cross(up, t); }
// Light of the four nearest lamps on a white surface, and in `shine` what glosses of it
float lampsOn(vec3 world, vec3 up, vec3 N, vec3 V, float rough, float f0, out float shine) {
  vec3 t, b, dp = world + uOriginModMobile.xyz;
  floorPlan(up, t, b);
  vec2 at = vec2(dot(dp, t), dot(dp, b)) / LAMPS, i = floor(at - 0.5);
  float sum = 0.0, nv = max(dot(N, V), 0.02);
  shine = 0.0;
  for (int k = 0; k < 4; k++) {
    vec2 d = (i + vec2(float(k & 1), float(k >> 1)) + 0.5 - at) * LAMPS;
    float fade = max(1.0 - dot(d, d) / (LAMPS * LAMPS), 0.0);
    if (fade <= 0.0) continue;
    vec3 to = t * d.x + b * d.y + up * 1.9, L = normalize(to), H = normalize(L + V);
    // A lamp is wide: its light reaches a little round corners
    float nl = dot(N, L), w = fade * fade * 3.6 / (1.0 + dot(d, d) * 0.6);
    sum += w * max(nl * 0.88 + 0.12, 0.0);
    if (nl > 0.0) shine += w * glossOf(nl, nv, max(dot(N, H), 0.0), max(dot(L, H), 0.0), max(rough, 0.22), f0);
  }
  shine = min(shine, 4.0);
  return sum * 0.36;
}
// What a polished surface in a room mirrors
vec3 roomMirrored(vec3 world, vec3 up, vec3 R, float rough, vec3 sky) {
  vec3 t, b, dp = world + uOriginModMobile.xyz;
  floorPlan(up, t, b);
  float e = dot(R, up), soft = 0.04 + rough * 0.8;
  vec2 h = vec2(dot(R, t), dot(R, b));
  vec3 wall = LAMPLIGHT * 0.17;
  // Windows on some sides
  float side = sin(atan(h.y, h.x) * 5.0 + 1.3);
  wall = mix(wall, sky * 1.3 + 0.10, smoothstep(-soft, soft, side - 0.45) * smoothstep(-0.25 - soft, -0.25 + soft, e) * 0.75);
  if (e > 0.02) {
    vec2 at = (vec2(dot(dp, t), dot(dp, b)) + h / e * 1.9) / LAMPS;
    float d = length(fract(at) - 0.5) * LAMPS, r = 0.22 + soft * 0.9;
    vec3 above = LAMPLIGHT * (0.26 + 2.2 * smoothstep(r, r * 0.45, d) * 0.05 / (r * r));
    wall = mix(wall, above, smoothstep(0.25 - soft * 0.3, 0.45 + soft * 0.3, e));
  }
  return mix(wall, LAMPLIGHT * 0.09, smoothstep(0.05, -0.35 - soft * 0.3, e));
}
"#;
