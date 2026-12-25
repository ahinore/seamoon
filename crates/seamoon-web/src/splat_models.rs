//! What the trial page for splats (`web/splat.ts`) asks for: models and the swing of wood in the wind.

use seamoon_core::splats::{grain, meadow, pack, tree};
use seamoon_core::trees::Shape;
use wasm_bindgen::prelude::*;

/// Splats of a model, four words each, and in front of them the bits of their mean size. Kinds: 0 broadleaf, 1 conifer,
/// 2 meadow.
#[wasm_bindgen]
pub fn splat_model(kind: u32, variant: usize) -> Vec<u32> {
    let all = match kind {
        0 => tree(Shape::Broadleaf, variant),
        1 => tree(Shape::Conifer, variant),
        _ => meadow(variant),
    };
    let mut out = vec![grain(&all).to_bits()];
    out.extend(pack(&all));
    out
}

#[wasm_bindgen]
pub fn sway_table() -> Vec<f32> {
    seamoon_core::sway::table()
}
