//! What the signs of the towns say and how they are made: each trade has its own words, colours and kinds of sign.

use crate::interior::Facility;
use crate::languages::{print, spell, vocabulary, Glyph, NARROW};
use crate::regional::CULTURES;

/// Characters per word at most.
pub const MAX_LEN: usize = 8;
/// Letters side by side in the atlas.
pub const ATLAS_COLS: usize = 32;
/// The number of a word and the flag for horizontal signs fit into a half float.
pub const MAX_WORDS: usize = 1024;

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

/// Words for a trade in the east, and its single characters.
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

/// The words of one culture, as numbers in the atlas.
struct Pool {
    /// Words and single characters of each trade, in the order of `TRADES`.
    trades: Vec<(Vec<u16>, Vec<u16>)>,
    names: Vec<u16>,
    brands: Vec<u16>,
    boards: Vec<u16>,
}

struct Entry {
    text: String,
    letters: Vec<u16>,
    narrow: bool,
    /// The copy for horizontal signs: vertical setting stands the long-vowel bar upright.
    flat: u16,
}

/// All that is written on signs. The texture holds each letter once and the words as rows of letters.
pub struct Atlas {
    pub glyphs: Vec<Glyph>,
    words: Vec<Entry>,
    pools: Vec<Pool>,
}

impl Atlas {
    fn add(&mut self, text: &str, letters: Vec<Glyph>) -> u16 {
        assert!((1..=MAX_LEN).contains(&letters.len()), "{text} does not fit");
        let narrow = letters[0].narrow;
        let letters = letters.into_iter().map(|g| match self.glyphs.iter().position(|o| *o == g) {
            Some(i) => i as u16,
            None => {
                self.glyphs.push(g);
                self.glyphs.len() as u16 - 1
            }
        });
        let letters: Vec<u16> = letters.collect();
        if let Some(i) = self.words.iter().position(|w| w.letters == letters) {
            return i as u16;
        }
        let at = self.words.len() as u16;
        self.words.push(Entry { text: text.to_string(), letters, narrow, flat: at });
        at
    }

    fn east(&mut self, text: &str) -> u16 {
        let at = self.add(text, print(text, true));
        if text.contains('ー') {
            self.words[at as usize].flat = self.add(text, print(text, false));
        }
        at
    }

    /// For each word its letters, two bytes each: the low byte, then the high one with 128 for a running script.
    pub fn table(&self) -> Vec<u8> {
        let mut t = vec![0; MAX_WORDS * MAX_LEN * 2];
        for (w, row) in self.words.iter().zip(t.chunks_exact_mut(MAX_LEN * 2)) {
            for (g, c) in w.letters.iter().zip(row.chunks_exact_mut(2)) {
                c[0] = *g as u8;
                c[1] = (g >> 8) as u8 | if w.narrow { 128 } else { 0 };
            }
        }
        t
    }
}

pub fn atlas() -> &'static Atlas {
    static ATLAS: std::sync::OnceLock<Atlas> = std::sync::OnceLock::new();
    ATLAS.get_or_init(|| {
        let mut a = Atlas { glyphs: Vec::new(), words: Vec::new(), pools: Vec::new() };
        for c in CULTURES {
            let pool = if c as u8 == 0 {
                let mut all = |l: &[&str]| l.iter().map(|w| a.east(w)).collect::<Vec<_>>();
                Pool { trades: TRADES.iter().map(|t| (all(t.1), all(t.2))).collect(), names: Vec::new(), brands: all(&ADVERTS), boards: all(&BOARDS) }
            } else {
                let v = vocabulary(c);
                let mut all = |l: &[String]| l.iter().map(|w| a.add(w, spell(c, w))).collect::<Vec<_>>();
                Pool { trades: v.trades.iter().map(|t| (all(&t.0), all(&t.1))).collect(), names: all(&v.names), brands: all(&v.brands), boards: all(&v.station) }
            };
            a.pools.push(pool);
        }
        assert!(a.words.len() <= MAX_WORDS, "{} words", a.words.len());
        a
    })
}

impl Sign {
    /// `culture` decides the language; `r`: three random numbers in `0..1`.
    pub fn new(of: Facility, place: Place, culture: u8, neon: bool, r: [f64; 3]) -> Sign {
        let pick = |n: usize, r: f64| ((r * n as f64) as usize).min(n - 1);
        let from = |l: &[u16], r: f64| l[pick(l.len(), r)] as usize;
        let trade = if of == Facility::Home { Facility::Lobby } else { of };
        let a = atlas();
        let pool = &a.pools[culture as usize % a.pools.len()];
        let (words, marks) = &pool.trades[TRADES.iter().position(|t| t.0 == trade).expect("a trade without words")];
        let r0 = (r[0] * 7.3).fract();
        let word = match place {
            Place::Mark => from(marks, r[0]),
            Place::Screen if r[0] < 0.6 => from(&pool.brands, r[0] / 0.6),
            Place::Fascia | Place::Blade | Place::Roof if !pool.names.is_empty() && r[0] < 0.22 => from(&pool.names, r[0] / 0.22),
            Place::Door => {
                let short = |w: &u16| (2..=if culture == 0 { 4 } else { 6 }).contains(&a.words[*w as usize].letters.len());
                let fits: Vec<u16> = words.iter().copied().filter(short).collect();
                from(if fits.is_empty() { words } else { &fits }, r0)
            }
            _ => from(words, r0),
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

    pub fn board(b: Board, culture: u8) -> Sign {
        let a = atlas();
        Sign { word: a.pools[culture as usize % a.pools.len()].boards[b as usize] as usize, pal: NAVY, form: Form::Box }
    }

    /// Length of the word for a height of one.
    pub fn chars(&self) -> f64 {
        let w = &atlas().words[self.word];
        w.letters.len() as f64 * if w.narrow { NARROW } else { 1.0 }
    }

    /// The last two numbers of a vertex: `word + 1024 * horizontal`, and `16 + form + 16 * (length - 1) + 128 * colour`.
    /// Both stay below 2048, where half floats still hold every whole number.
    pub fn code(&self, horizontal: bool) -> (f32, f32) {
        let w = &atlas().words[self.word];
        let word = if horizontal { w.flat as usize + MAX_WORDS } else { self.word };
        (word as f32, (16 + self.form as usize + 16 * (w.letters.len() - 1) + 128 * self.pal as usize) as f32)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::languages::Shape;
    use std::collections::HashSet;

    /// Signs name the trade of the building in the language of the place; words, colours and kinds vary; everything
    /// survives the half floats of the vertices.
    #[test]
    fn signs_match_the_trade() {
        let a = atlas();
        assert_eq!(a.words[Sign::board(Board::Exit, 0).word].text, "出口");
        assert_eq!(a.words[Sign::board(Board::Exit, 5).word].text, "EXIT");
        let table = a.table();
        let (mut seen, mut forms, mut n) = (HashSet::new(), HashSet::new(), 0);
        for (k, (of, ..)) in TRADES.iter().enumerate() {
            for culture in 0..8u8 {
                let pool = &a.pools[culture as usize];
                let (names, marks) = &pool.trades[k];
                let mut looks = HashSet::new();
                for i in 0..400 {
                    let r = [0.0, 1.0, 2.0].map(|k| ((i as f64 * 0.618 + k * 0.37) * 12.9898).sin().abs() * 437.58 % 1.0);
                    let place = [Place::Fascia, Place::Blade, Place::Roof, Place::Mark, Place::Door][i % 5];
                    let s = Sign::new(*of, place, culture, i % 2 == 0, r);
                    let (w, id) = (&a.words[s.word], s.word as u16);
                    assert!(names.contains(&id) || marks.contains(&id) || pool.names.contains(&id), "{of:?} says {}", w.text);
                    assert_eq!(place == Place::Mark, marks.contains(&id));
                    for h in [false, true] {
                        let (x, y) = s.code(h);
                        assert!(x < 2048.0 && y < 2048.0);
                        let (y, x) = (y as usize - 16, x as usize);
                        assert_eq!((y % 16, y / 16 % 8 + 1, y / 128), (s.form as usize, w.letters.len(), s.pal as usize));
                        assert_eq!((&a.words[x % 1024].text, x / 1024), (&w.text, h as usize));
                        // The table spells the word, with the long-vowel bar the right way up
                        let row = &table[x % 1024 * 16..][..w.letters.len() * 2];
                        let text: Vec<Glyph> = row.chunks(2).map(|c| a.glyphs[c[0] as usize + (c[1] as usize % 128) * 256]).collect();
                        assert!(text.iter().all(|g| !matches!(g.shape, Shape::Font { ch: 'ー', upright } if upright == h)));
                        assert!(row.chunks(2).all(|c| (c[1] > 127) == w.narrow) && text.iter().all(|g| g.narrow == w.narrow));
                        // Japanese in the east only, letters of the system font there and in the west only
                        let font = text.iter().any(|g| matches!(g.shape, Shape::Font { .. }));
                        assert_eq!(font, culture == 0 || culture == 5 && place != Place::Mark);
                        assert!(culture == 0 || w.text.is_ascii());
                    }
                    seen.insert(s.word);
                    forms.insert(s.form as usize);
                    looks.insert((s.word, s.pal, s.form as usize));
                    n += 1;
                }
                assert!(looks.len() > 20, "{of:?} of {culture}: only {} different signs", looks.len());
            }
        }
        // No two cultures share a word, but for the Latin ones in Japan
        let own = |c: usize| a.pools[c].trades.iter().flat_map(|t| t.0.iter().copied()).collect::<HashSet<u16>>();
        assert!((0..8).all(|i| (0..i).all(|j| (i, j) == (5, 0) || own(i).is_disjoint(&own(j)))));
        println!("SIGNS {} words of {} letters, {} of them seen on {n} signs of {} kinds", a.words.len(), a.glyphs.len(), seen.len(), forms.len());
        assert!(forms.len() >= 11);
    }
}
