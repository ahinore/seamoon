//! What the signs of the towns say and how they are made: each trade has its own words, colours and kinds of sign.

use crate::interior::{facility, Facility};
use crate::voxel_city::NUM_ENTERABLE_ARCHETYPES;

/// Characters per word at most: the width of a column of the atlas.
pub const MAX_LEN: usize = 8;
/// The atlas has four columns of words.
pub const ATLAS_COLS: usize = 4;
pub const ATLAS_ROWS: usize = 40;

/// Colours known to the shader as `SIGN_PAL`.
const MAGENTA: u8 = 0;
const CYAN: u8 = 1;
const VIOLET: u8 = 2;
const AMBER: u8 = 3;
const JADE: u8 = 4;
const RED: u8 = 5;
const NAVY: u8 = 6;
const GREEN: u8 = 7;
const WINE: u8 = 8;
const CREAM: u8 = 9;
const GOLD: u8 = 10;
const BROWN: u8 = 11;
const PINK: u8 = 12;
const SKY: u8 = 13;
const YELLOW: u8 = 14;
pub const COLOURS: usize = 15;

/// How a sign is made; the number goes to the shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// Open neon tubes on black.
    Tube = 0,
    /// Coloured box lit from behind, white letters.
    Box = 1,
    /// White box lit from behind, coloured letters.
    White = 2,
    /// Painted timber.
    Board = 3,
    /// Raised letters on a metal plate.
    Plate = 4,
    /// White with a coloured band along the edge, dark letters.
    Band = 5,
    /// Stripes along the edges like an awning.
    Stripes = 6,
    /// Cloth hung over the door.
    Cloth = 7,
    /// Round.
    Disc = 8,
    /// Letters framed by running bulbs.
    Bulbs = 9,
    /// Letters without anything behind them.
    Letters = 10,
    /// Text running along a dot matrix.
    Dots = 11,
    /// Animated video wall.
    Screen = 15,
}

/// Where it hangs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Over the entrance.
    Fascia,
    /// Sticking out from the wall.
    Blade,
    Roof,
    /// A single character.
    Mark,
    /// In the doorway.
    Door,
    Screen,
}

#[derive(Clone, Copy, Debug)]
pub struct Sign {
    pub word: usize,
    pub pal: u8,
    pub form: Form,
}

/// Words for a trade, and its single characters.
const TRADES: [(Facility, &[&str], &[&str]); 19] = [
    (Facility::Office, &["月海商事", "潮見設計", "星舟出版", "帆船保険", "青凪不動産", "法律事務所", "会計事務所", "LUNATEC"], &["事"]),
    (Facility::Bank, &["月海銀行", "潮見銀行", "信用金庫", "両替所", "BANK"], &["銀"]),
    (Facility::Grocery, &["食料品", "スーパー", "青果店", "精肉店", "鮮魚店", "24H", "FOODS"], &["肉", "魚"]),
    (Facility::Boutique, &["洋服店", "仕立屋", "古着", "靴と鞄", "呉服", "DRESS", "STYLE"], &["服"]),
    (Facility::Restaurant, &["ラーメン", "寿司", "食堂", "焼鳥", "中華料理", "そば処", "うどん", "カレー", "焼肉", "洋食屋", "天ぷら", "GRILL", "PIZZA"], &["食", "麺"]),
    (Facility::Cafe, &["喫茶店", "珈琲", "甘味処", "パン工房", "CAFE", "COFFEE"], &["茶"]),
    (Facility::Books, &["古書店", "書房", "文房具", "BOOKS"], &["本"]),
    (Facility::Salon, &["美容室", "理容室", "髪結い", "SALON", "HAIR"], &["美"]),
    (Facility::Bar, &["居酒屋", "酒場", "地酒", "ビール", "立ち飲み", "BAR", "PUB"], &["酒"]),
    (Facility::Arcade, &["ゲーム", "カラオケ", "麻雀荘", "電脳遊戯", "GAME", "KARAOKE"], &["遊"]),
    (Facility::Gym, &["ジム", "道場", "体操教室", "GYM", "YOGA"], &["武"]),
    (Facility::Clinic, &["薬局", "歯科", "内科", "眼科", "診療所", "整骨院", "CLINIC"], &["薬", "＋"]),
    (Facility::School, &["学習塾", "英会話", "図書館", "音楽教室", "SCHOOL"], &["学"]),
    (Facility::Hotel, &["ホテル月海", "旅館", "温泉", "HOTEL", "INN"], &["宿", "湯"]),
    (Facility::Gallery, &["画廊", "美術館", "写真館", "骨董", "MUSEUM"], &["画"]),
    (Facility::Market, &["市場", "百貨店", "夜市", "土産物", "雑貨", "MARKET"], &["市"]),
    (Facility::Lobby, &["月見荘", "青凪荘", "潮風マンション", "星見台"], &["荘"]),
    (Facility::Factory, &["製作所", "鉄工所", "機械工業", "精密部品", "自動車整備", "WORKS"], &["工"]),
    (Facility::Warehouse, &["物流倉庫", "運送", "冷蔵倉庫", "CARGO"], &["庫"]),
];

/// For the video walls and the space stations.
const ADVERTS: [&str; 7] = ["シームーン", "月面旅行", "軌道ホテル", "量子通信", "義体修理", "サイバー", "電脳街"];

/// On the boards of railway stations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Board {
    PlatformOne,
    PlatformTwo,
    Central,
    Entrance,
    Exit,
}
const BOARDS: [&str; 5] = ["1番のりば", "2番のりば", "中央駅", "駅入口", "出口"];

/// Every word in the order of the atlas. Vertical setting stands the long-vowel bar upright, so words with one come
/// a second time for horizontal signs, marked by the flag.
pub fn atlas_words() -> Vec<(&'static str, bool)> {
    let all = || TRADES.iter().flat_map(|t| t.1.iter().chain(t.2)).chain(&ADVERTS).chain(&BOARDS).copied();
    all().map(|w| (w, false)).chain(all().filter(|w| w.contains('ー')).map(|w| (w, true))).collect()
}

struct Atlas {
    len: Vec<u8>,
    /// The copy for horizontal signs.
    flat: Vec<u16>,
}

fn atlas() -> &'static Atlas {
    static ATLAS: std::sync::OnceLock<Atlas> = std::sync::OnceLock::new();
    ATLAS.get_or_init(|| {
        let words = atlas_words();
        let flat = words.iter().enumerate().map(|(i, w)| words.iter().position(|v| v.0 == w.0 && v.1).unwrap_or(i) as u16);
        Atlas { len: words.iter().map(|w| w.0.chars().count() as u8).collect(), flat: flat.collect() }
    })
}

/// Where the words of a trade begin, how many there are, and how many single characters follow.
fn range(of: Facility) -> (usize, usize, usize) {
    let of = if of == Facility::Home { Facility::Lobby } else { of };
    let mut at = 0;
    for t in &TRADES {
        if t.0 == of {
            return (at, t.1.len(), t.2.len());
        }
        at += t.1.len() + t.2.len();
    }
    unreachable!("a trade without words")
}

fn adverts() -> usize {
    TRADES.iter().map(|t| t.1.len() + t.2.len()).sum()
}

impl Sign {
    /// `r`: three random numbers in `0..1`.
    pub fn new(of: Facility, place: Place, culture: u8, neon: bool, r: [f64; 3]) -> Sign {
        let pick = |n: usize, r: f64| ((r * n as f64) as usize).min(n - 1);
        let (first, words, marks) = range(of);
        let list = atlas_words_of(first, words);
        // Outside the east half of the owners write in Latin letters
        let latin = culture != 0 && r[0] < 0.5;
        let word = match place {
            Place::Mark => first + words + pick(marks, r[0]),
            Place::Screen if r[0] < 0.6 => adverts() + pick(ADVERTS.len(), r[0] / 0.6),
            _ => {
                let fits: Vec<usize> = (0..words)
                    .filter(|&i| latin == list[i].is_ascii() || !latin && culture == 0)
                    .filter(|&i| place != Place::Door || (2..=4).contains(&list[i].chars().count()))
                    .collect();
                first + if fits.is_empty() { pick(words, (r[0] * 7.3).fract()) } else { fits[pick(fits.len(), (r[0] * 7.3).fract())] }
            }
        };
        let (colours, forms) = manner(of);
        let form = match place {
            Place::Mark => if r[1] < 0.6 { Form::Disc } else if r[1] < 0.8 { Form::Box } else { Form::White },
            Place::Door => Form::Cloth,
            Place::Screen => Form::Screen,
            Place::Roof if r[1] < 0.55 => Form::Letters,
            // Big cities glow
            _ if neon && r[1] < 0.42 => if r[1] < 0.24 { Form::Tube } else { Form::Box },
            _ => forms[pick(forms.len(), (r[1] * 5.7).fract())],
        };
        let lit = neon && matches!(form, Form::Tube | Form::Screen);
        let pal = if lit { [MAGENTA, CYAN, VIOLET, AMBER, JADE, RED][pick(6, r[2])] } else { colours[pick(colours.len(), r[2])] };
        Sign { word, pal, form }
    }

    pub fn board(b: Board) -> Sign {
        Sign { word: adverts() + ADVERTS.len() + b as usize, pal: NAVY, form: Form::Box }
    }

    pub fn chars(&self) -> f64 {
        atlas().len[self.word] as f64
    }

    /// The last two numbers of a vertex: `word + 512 * horizontal`, and `16 + form + 16 * (length - 1) + 128 * colour`.
    /// Both stay below 2048, where half floats still hold every whole number.
    pub fn code(&self, horizontal: bool) -> (f32, f32) {
        let a = atlas();
        let word = if horizontal { a.flat[self.word] as usize } else { self.word };
        ((word + if horizontal { 512 } else { 0 }) as f32, (16 + self.form as usize + 16 * (a.len[self.word] as usize - 1) + 128 * self.pal as usize) as f32)
    }

    /// Colour of the light it throws on the street, as in `collect_nearest_city_lights`.
    pub fn glow(&self) -> f32 {
        3.0 + match self.pal {
            MAGENTA | VIOLET | PINK => 4.0,
            CYAN | SKY | NAVY => 1.0,
            JADE | GREEN => 3.0,
            RED | WINE => 0.0,
            _ => 2.0,
        }
    }

    /// Does it shine at night?
    pub fn shines(&self) -> bool {
        !matches!(self.form, Form::Board | Form::Plate | Form::Cloth)
    }
}

fn atlas_words_of(first: usize, n: usize) -> &'static [&'static str] {
    let mut at = 0;
    for t in &TRADES {
        if at == first {
            return &t.1[..n];
        }
        at += t.1.len() + t.2.len();
    }
    &[]
}

/// Colours and kinds of sign usual in a trade.
fn manner(of: Facility) -> (&'static [u8], &'static [Form]) {
    use Form::*;
    match of {
        Facility::Office => (&[NAVY, SKY, CYAN, WINE], &[Plate, Letters, Band, White]),
        Facility::Bank => (&[NAVY, GREEN, GOLD, WINE], &[Plate, Letters, Box, Dots]),
        Facility::Grocery => (&[GREEN, AMBER, RED, JADE], &[Box, Stripes, White, Band]),
        Facility::Boutique => (&[PINK, NAVY, WINE, GOLD], &[Letters, White, Plate, Board]),
        Facility::Restaurant => (&[RED, AMBER, WINE, BROWN, CREAM], &[Box, Board, White, Bulbs, Stripes]),
        Facility::Cafe => (&[BROWN, GREEN, CREAM, WINE], &[Board, White, Letters, Stripes]),
        Facility::Books => (&[NAVY, WINE, BROWN, GREEN], &[Board, White, Band]),
        Facility::Salon => (&[PINK, SKY, VIOLET, JADE], &[White, Letters, Stripes, Tube]),
        Facility::Bar => (&[MAGENTA, VIOLET, RED, AMBER], &[Tube, Board, Bulbs, Box]),
        Facility::Arcade => (&[MAGENTA, CYAN, YELLOW, VIOLET, JADE], &[Bulbs, Tube, Dots, Box]),
        Facility::Gym => (&[AMBER, RED, SKY, YELLOW], &[Box, Letters, Band]),
        Facility::Clinic => (&[SKY, JADE, GREEN, NAVY], &[Band, White, Dots]),
        Facility::School => (&[NAVY, GREEN, YELLOW, RED], &[Band, White, Box]),
        Facility::Hotel => (&[GOLD, NAVY, VIOLET, CREAM], &[Letters, Tube, Plate, Box]),
        Facility::Gallery => (&[WINE, GOLD, NAVY], &[Plate, Letters, White]),
        Facility::Market => (&[AMBER, YELLOW, RED, GREEN], &[Stripes, Bulbs, Box, Board]),
        Facility::Home | Facility::Lobby => (&[GOLD, BROWN, GREEN], &[Plate, Letters]),
        Facility::Factory => (&[NAVY, GREEN, AMBER], &[White, Letters, Board]),
        Facility::Warehouse => (&[SKY, AMBER, YELLOW, NAVY], &[White, Box, Letters]),
    }
}

/// What a building is for, also where one cannot go in.
pub fn purpose(zone: u8, arch: u8, seed: f32) -> Facility {
    if (arch as usize) < NUM_ENTERABLE_ARCHETYPES {
        return facility(zone, arch, seed);
    }
    let p = (seed as f64 * 71.31).fract();
    match zone {
        2 => Facility::Lobby,
        3 => if p < 0.6 { Facility::Factory } else { Facility::Warehouse },
        _ => {
            let of = [(0.36, Facility::Office), (0.52, Facility::Hotel), (0.62, Facility::Bank), (0.74, Facility::Market), (0.86, Facility::Arcade), (0.94, Facility::Restaurant)];
            of.iter().find(|o| p < o.0).map_or(Facility::Gallery, |o| o.1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Signs name the trade of the building; words, colours and kinds vary; everything survives the half floats of
    /// the vertices.
    #[test]
    fn signs_match_the_trade() {
        let words = atlas_words();
        assert_eq!(words[Sign::board(Board::Exit).word].0, "出口");
        assert!(words.len() <= ATLAS_COLS * ATLAS_ROWS && words.len() < 512, "{} words", words.len());
        assert!(words.iter().all(|w| (1..=MAX_LEN).contains(&w.0.chars().count())));
        let (mut seen, mut forms, mut n) = (HashSet::new(), HashSet::new(), 0);
        for (of, names, marks) in &TRADES {
            let mut looks = HashSet::new();
            for i in 0..400 {
                let r = [0.0, 1.0, 2.0].map(|k| ((i as f64 * 0.618 + k * 0.37) * 12.9898).sin().abs() * 437.58 % 1.0);
                let place = [Place::Fascia, Place::Blade, Place::Roof, Place::Mark, Place::Door][i % 5];
                for (culture, neon) in [(0, true), (3, false)] {
                    let s = Sign::new(*of, place, culture, neon, r);
                    let w = words[s.word].0;
                    assert!(names.contains(&w) || marks.contains(&w), "{of:?} says {w}");
                    assert_eq!(place == Place::Mark, marks.contains(&w));
                    for h in [false, true] {
                        let (a, b) = s.code(h);
                        assert!(a < 2048.0 && b < 2048.0);
                        let (b, a) = (b as usize - 16, a as usize);
                        assert_eq!((b % 16, b / 16 % 8 + 1, b / 128), (s.form as usize, w.chars().count(), s.pal as usize));
                        assert_eq!((words[a % 512].0, a / 512), (w, h as usize));
                        assert!(!w.contains('ー') || words[a % 512].1 == h);
                    }
                    seen.insert(s.word);
                    forms.insert(s.form as usize);
                    looks.insert((s.word, s.pal, s.form as usize));
                    n += 1;
                }
            }
            assert!(looks.len() > 25, "{of:?}: only {} different signs", looks.len());
        }
        println!("SIGNS {} words, {} of them seen on {n} signs of {} kinds", words.len(), seen.len(), forms.len());
        assert!(seen.len() + ADVERTS.len() + BOARDS.len() + 4 >= words.iter().filter(|w| !w.1).count() && forms.len() >= 11);
    }
}
