//! Places worth a visit for their nature: a name, where it is and from where one looks at it.

use crate::biome::Biome;
use crate::math::DVec3;

pub const REALMS: [&str; 6] = ["乾いた大地", "森と草原", "水辺", "山と火山", "氷の国", "海の中"];

#[derive(Clone, Copy, Debug)]
pub struct Sight {
    pub name: &'static str,
    pub what: &'static str,
    /// Number in [`REALMS`].
    pub realm: usize,
    pub biome: Biome,
    pub lat: f64,
    pub lon: f64,
    /// Above the ground; under water above its floor (m).
    pub high: f64,
    pub heading: f64,
    pub pitch: f64,
}

#[allow(clippy::too_many_arguments)]
const fn s(realm: usize, name: &'static str, what: &'static str, biome: Biome, lat: f64, lon: f64, high: f64, heading: f64, pitch: f64) -> Sight {
    Sight { name, what, realm, biome, lat, lon, high, heading, pitch }
}

pub const SIGHTS: [Sight; 47] = [
    s(0, "金の砂の海", "砂丘", Biome::Dunes, 33.756, 131.991, 30.0, 192.0, -8.0),
    s(0, "風紋の谷", "砂丘", Biome::Dunes, 28.492, 139.518, 26.0, 108.0, -8.0),
    s(0, "赤い石門の荒野", "奇岩とサボテン", Biome::Badlands, 38.348, 104.598, 7.0, 40.0, -3.0),
    s(0, "縞岩の台地", "奇岩とサボテン", Biome::Badlands, 36.544, 131.424, 9.0, 0.0, -3.0),
    s(0, "空の鏡塩原", "塩の平原", Biome::SaltPan, 25.038, 131.923, 4.0, 90.0, -5.0),
    s(0, "蜃気楼の泉", "オアシス", Biome::Oasis, 40.0843, 106.0198, 14.0, 14.0, -8.0),
    s(1, "バオバブの原", "サバンナ", Biome::Savanna, 30.185, -170.136, 6.0, 15.0, -3.0),
    s(1, "象の道の草原", "サバンナ", Biome::Savanna, 26.776, 141.847, 7.0, 95.0, -3.0),
    s(1, "雲霧の密林", "熱帯雨林", Biome::Rainforest, 16.773, 148.331, 3.0, 40.0, -2.0),
    s(1, "緑の大伽藍", "熱帯雨林", Biome::Rainforest, 17.459, 143.153, 3.0, 120.0, -2.0),
    s(1, "千本桜の里山", "桜の森", Biome::Blossom, 54.9541, 71.9592, 6.0, 40.0, -1.0),
    s(1, "錦の森", "紅葉の森", Biome::Autumn, 46.943, -26.253, 3.0, 40.0, -2.0),
    s(1, "さやぎの竹林", "竹林", Biome::Bamboo, 45.459, 69.572, 5.0, 40.0, 0.0),
    s(1, "風の大草原", "ステップ", Biome::Steppe, 61.495, 6.462, 8.0, 40.0, -3.0),
    s(1, "北の針葉樹海", "タイガ", Biome::Taiga, 59.895, -160.804, 3.0, 40.0, -2.0),
    s(2, "葦原の大湿地", "湿地", Biome::Marsh, 36.416, 124.484, 5.0, 342.0, -3.0),
    s(2, "鶴の舞う沼", "湿地", Biome::Marsh, 24.378, -127.895, 5.0, 272.0, -3.0),
    s(2, "潮満ちる根の森", "マングローブ", Biome::Mangrove, 22.675, 33.964, 6.0, 68.0, -3.0),
    s(2, "山あいの鏡湖", "湖", Biome::LakeShore, 44.6160, 103.2397, 18.0, 0.0, -8.0),
    s(2, "流木の浜", "海岸", Biome::Beach, 8.60948, 47.02186, 4.0, 22.0, -2.0),
    s(3, "火を噴く山", "活火山", Biome::Volcanic, 1.700, 140.099, 420.0, 180.0, -5.0),
    s(3, "赤い段々の大渓谷", "大渓谷", Biome::Badlands, 1.0117, 113.9400, 28.0, 112.0, -13.0),
    s(3, "地の裂け目の大渓谷", "大渓谷", Biome::Badlands, 11.7518, -145.3424, 28.0, 105.0, -13.0),
    s(3, "轟く白壁の大瀑布", "大瀑布", Biome::Savanna, 16.2885, 137.9896, 42.0, 128.0, -3.0),
    s(3, "霧立つ馬蹄の大瀑布", "大瀑布", Biome::Meadow, 40.0914, 98.6849, 46.0, 258.0, -10.0),
    s(3, "花咲く高嶺", "高山帯", Biome::Alpine, 48.557, -18.549, 8.0, 200.0, -2.0),
    s(3, "羊の岩尾根", "高山帯", Biome::Alpine, 52.306, -7.943, 9.0, 52.0, -4.0),
    s(4, "極光の凍土", "ツンドラ", Biome::Tundra, 69.508, -172.412, 8.0, 15.0, 4.0),
    s(4, "白い王の氷原", "氷河", Biome::IceCap, 62.241, -155.234, 12.0, 100.0, -4.0),
    s(4, "青い割れ目の氷河", "氷河", Biome::IceCap, 58.870, 40.505, 14.0, 90.0, -5.0),
    s(5, "虹色の珊瑚庭園", "サンゴ礁", Biome::Reef, 30.014, -169.788, 4.0, 40.0, -10.0),
    s(5, "南の魚の都", "サンゴ礁", Biome::Reef, -7.814, 73.209, 5.0, 40.0, -10.0),
    s(5, "巨藻の森", "ケルプの森", Biome::Kelp, 50.371, -173.494, 6.0, 40.0, 3.0),
    s(5, "北の海藻林", "ケルプの森", Biome::Kelp, 48.864, -173.852, 5.0, 100.0, 3.0),
    s(5, "海亀の草原", "海草の草原", Biome::SeaGrass, -17.085, 54.587, 2.2, 40.0, -6.0),
    s(5, "潮の草はら", "海草の草原", Biome::SeaGrass, 38.113, 108.358, 3.0, 40.0, -8.0),
    s(5, "白砂の海底", "砂の海底", Biome::SandBed, 60.102, -172.104, 4.0, 40.0, -8.0),
    s(5, "黒い煙突の深淵", "熱水噴出孔", Biome::Vents, -10.737, -126.891, 9.0, 40.0, -8.0),
    s(5, "地の熱の谷", "熱水噴出孔", Biome::Vents, -24.954, 67.051, 9.0, 200.0, -8.0),
    s(5, "光る闇の平原", "深海", Biome::Abyss, 85.311, -161.284, 6.0, 40.0, -10.0),
    s(2, "桜の入り江", "リアス海岸", Biome::Woods, 45.7368, 70.2278, 66.0, 180.0, -10.0),
    s(2, "錦の入り江", "リアス海岸", Biome::Autumn, 38.4830, -75.9901, 67.0, 240.0, -11.0),
    s(2, "石壁の峡湾", "フィヨルド", Biome::Meadow, 58.7023, -18.5153, 90.0, 0.0, -10.0),
    s(2, "千の島の海", "多島海", Biome::Rainforest, 12.8744, 37.4958, 67.0, 30.0, -10.0),
    s(1, "うねる大河の密林", "大河の密林", Biome::Rainforest, -11.7089, -156.0389, 120.0, 103.0, -16.0),
    s(1, "百合の眠る古い川", "大河の密林", Biome::Rainforest, -11.9385, -168.9251, 7.0, 315.0, -6.0),
    s(4, "漂う氷山の海", "氷山", Biome::Abyss, 67.9697, -12.3368, 18.0, 270.0, -2.0),
];

impl Sight {
    pub fn dir(&self) -> DVec3 {
        let (a, b) = (self.lat.to_radians(), self.lon.to_radians());
        DVec3::new(a.cos() * b.cos(), a.sin(), a.cos() * b.sin()).normalize()
    }

    /// Which way one looks at the end.
    pub fn view(&self) -> DVec3 {
        let up = self.dir();
        let east = DVec3::Y.cross(up).normalize();
        let (h, p) = (self.heading.to_radians(), self.pitch.to_radians());
        up.cross(east).scale(h.cos()).add(east.scale(h.sin())).scale(p.cos()).add(up.scale(p.sin()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wild::site_at;

    /// Every place is of the kind its name promises.
    #[test]
    fn sights_are_what_they_say() {
        let mut bad = Vec::new();
        for s in &SIGHTS {
            let q = site_at(s.dir());
            if !matches!(s.what, "活火山" | "大渓谷" | "大瀑布") && q.biome() != s.biome {
                bad.push(format!("{} is {:?} at {:.0} m", s.name, q.biome(), q.h));
            }
            let wonder = crate::wonders::near(s.dir()).map(|w| w.kind);
            assert_eq!(wonder == Some(crate::wonders::Kind::Canyon), s.what == "大渓谷", "{}", s.name);
            assert_eq!(wonder == Some(crate::wonders::Kind::Falls), s.what == "大瀑布", "{}", s.name);
            let coast = crate::coasts::near(s.dir()).map(|c| crate::coasts::WHAT[c.kind as usize]);
            assert_eq!(coast, crate::coasts::WHAT.into_iter().find(|w| *w == s.what), "{}", s.name);
            assert_eq!(crate::basin::near(s.dir()).is_some(), s.what == crate::basin::WHAT, "{}", s.name);
            assert!((s.realm == 5 || s.what == "氷山") == (q.h < 0.0), "{} at {:.0} m", s.name, q.h);
        }
        assert!(bad.is_empty(), "{bad:#?}");
        assert!(crate::wild::live_volcano(SIGHTS[20].dir()).is_some());
    }
}
