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
