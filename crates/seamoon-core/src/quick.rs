//! Hash tables for keys of our own making (tiles, cells, numbers). The standard hasher guards against keys chosen by an
//! attacker and costs several times as much, most of all in WebAssembly.

use std::hash::{BuildHasherDefault, Hasher};

/// Multiply and turn, one step per number.
#[derive(Default, Clone, Copy)]
pub struct Quick(u64);

impl Quick {
    #[inline(always)]
    fn mix(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

impl Hasher for Quick {
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes.chunks(8) {
            let mut w = [0; 8];
            w[..b.len()].copy_from_slice(b);
            self.mix(u64::from_le_bytes(w));
        }
    }
    #[inline(always)]
    fn write_u8(&mut self, x: u8) { self.mix(x as u64) }
    #[inline(always)]
    fn write_u16(&mut self, x: u16) { self.mix(x as u64) }
    #[inline(always)]
    fn write_u32(&mut self, x: u32) { self.mix(x as u64) }
    #[inline(always)]
    fn write_u64(&mut self, x: u64) { self.mix(x) }
    #[inline(always)]
    fn write_usize(&mut self, x: usize) { self.mix(x as u64) }
    #[inline(always)]
    fn write_i32(&mut self, x: i32) { self.mix(x as u32 as u64) }
    /// The table looks at the lowest and the highest bits: bring the well mixed ones to both.
    #[inline(always)]
    fn finish(&self) -> u64 { self.0 ^ self.0 >> 32 }
}

pub type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<Quick>>;
pub type HashSet<K> = std::collections::HashSet<K, BuildHasherDefault<Quick>>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::Hash;

    /// Neighbouring tiles must not crowd the same slots.
    #[test]
    fn neighbours_spread() {
        let mut low = vec![0u32; 4096];
        let mut top = vec![0u32; 128];
        for f in 0..4u8 {
            for x in -32..32i32 {
                for y in -32..32i32 {
                    let mut h = Quick::default();
                    (f, x, y).hash(&mut h);
                    let k = h.finish();
                    low[k as usize & 4095] += 1;
                    top[(k >> 57) as usize] += 1;
                }
            }
        }
        assert!(low.iter().all(|&n| n < 20), "{:?}", low.iter().max());
        assert!(top.iter().all(|&n| (60..220).contains(&n)), "{top:?}");
    }
}
