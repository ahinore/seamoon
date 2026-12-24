//! Languages of the eight cultures: the words their signs carry and the letters they are written with.
//!
//! The east writes Japanese and the west English. The other six have a language and a script made up for this world:
//! sixteen letters each, one per sound, drawn as strokes. A trade is called the same all over a culture.

use crate::regional::Culture;
use crate::signs::MAX_LEN;

/// Trades in the order of `signs::TRADES`.
pub const TRADES: usize = 19;
/// Sounds of the made-up languages, in the order their letters are listed.
const SOUNDS: &str = "aeioukmnrstlbdgh";
/// Width of a letter of a running script for one of height; blocks and Japanese are square.
pub const NARROW: f64 = 0.66;

/// One cell of the atlas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// From the system font; `upright` turns the long-vowel bar for vertical setting.
    Font { ch: char, upright: bool },
    /// SVG path of strokes in a box 100 high and 100 or, if narrow, 66 wide.
    Strokes(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Glyph {
    pub shape: Shape,
    /// Runs along the sign, and lies on its side where the sign is vertical.
    pub narrow: bool,
}

/// A language made up for this world.
struct Tongue {
    narrow: bool,
    letters: [&'static str; 16],
    /// Word for each trade.
    trades: &'static str,
    /// Put before and after a trade: "the good", "house of".
    before: &'static str,
    after: &'static str,
    names: &'static str,
    brands: &'static str,
    /// Platform, central station, way in, way out.
    station: &'static str,
}

/// Letters hang together on a line at their foot, with dots above and below.
const DESERT: Tongue = Tongue {
    narrow: true,
    letters: [
        "M0,66H66M40,66V10",
        "M0,66H20Q36,66 36,46Q36,34 26,40Q18,50 36,66H66",
        "M0,66H66M33,66V42M25,86h.1M43,86h.1",
        "M0,66H14A17,17 0 1 1 48,66H66M31,22h.1",
        "M0,66H66M52,66V48Q44,32 36,46Q36,58 52,56M52,66Q50,86 20,90",
        "M0,66H46L20,38L52,12M46,66H66",
        "M0,66H18A14,14 0 1 1 46,66A14,14 0 1 1 18,66M46,66H66",
        "M0,66Q8,66 8,50Q8,86 33,86Q58,86 58,50Q58,66 66,66M33,50h.1",
        "M0,66H66M44,46V62Q44,84 16,92",
        "M0,66H66M12,66V46M31,66V46M50,66V38",
        "M0,66Q8,66 8,44Q8,66 33,66Q58,66 58,44Q58,66 66,66M24,28h.1M42,28h.1",
        "M0,66H66M18,66V8M48,66V32",
        "M0,66Q8,66 8,44Q8,66 33,66Q58,66 58,44Q58,66 66,66M33,87h.1",
        "M0,66H48Q52,44 26,26M48,66H66",
        "M0,66H66M10,40Q30,28 52,42Q22,48 22,66M38,87h.1",
        "M0,66H66M10,40Q30,28 52,42Q22,48 22,66M32,14h.1",
    ],
    trades: "dahar sirem bakul lubas taham kahur ketab halak sharab lugab riadah shiham madras munsil rasum sugal baitun masnak haggan",
    before: "al",
    after: "at",
    names: "samirad naburim tareshk hadigal ilmarut basharn",
    brands: "kamarun nurtek shabakat sahra",
    station: "rasid mahatta duhul hurug",
};

/// Rounded blocks with a sign inside, set one below the other.
const STEPPED: Tongue = Tongue {
    narrow: false,
    letters: [
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM34,40h.1M66,40h.1M32,68H68",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM30,72V52H50V32H72",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM50,30V72M30,50h.1M70,50h.1",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM50,33A17,17 0 1 0 50.1,33",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM30,30V52A20,20 0 0 0 70,52V30",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM31,31L69,69M69,31L31,69",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM27,68L39,36L50,62L61,36L73,68",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM30,38H70M30,63H70",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM69,69H32V31H69V51H52",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM68,31H34V50H67V69H32",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM29,33H71M50,33V71",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM34,29V69H70",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM35,30V71M63,31h.1M63,51h.1M63,70h.1",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM50,28L72,50L50,72L28,50Z",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM26,50Q50,20 74,50Q50,80 26,50M50,50h.1",
        "M26,8H74Q92,8 92,26V74Q92,92 74,92H26Q8,92 8,74V26Q8,8 26,8ZM34,29V71M66,29V71M34,50H66",
    ],
    trades: "kaltek tlamin tonkal tlahuk molkat kakau amatl tsontl oktli ulamal tekit tikli kalmek kotsal ilkuil tiankis kalli toltek koskom",
    before: "ue",
    after: "ko",
    names: "metstli kuautl shokoatl tonatiu nahuil",
    brands: "metstek ilhuika tletl amoshtli",
    station: "otli kalnetan kalaki kisa",
};

/// Staves with twigs, cut like runes.
const NORTHERN: Tongue = Tongue {
    narrow: true,
    letters: [
        "M20,8V92M20,12L52,32M20,38L52,58",
        "M14,92V8L33,34L52,8V92",
        "M33,8V92",
        "M33,8L54,31L12,92M33,8L12,31L54,92",
        "M14,92V8L52,36V92",
        "M48,12L16,50L48,88",
        "M14,92V8L52,44M52,92V8L14,44",
        "M33,8V92M14,38L52,60",
        "M16,92V8L50,28L16,50L50,92",
        "M48,8L18,38L48,60L18,92",
        "M33,92V8M10,32L33,8L56,32",
        "M24,92V8L52,36",
        "M16,8V92L50,71L16,50L50,29Z",
        "M12,12V88L54,12V88Z",
        "M12,10L54,90M54,10L12,90",
        "M14,8V92M52,8V92M14,38L52,62",
    ],
    trades: "stolk gulde mathus klader eldhus kalda boksal harsku olstug leikur sturka laknir skoli gistin malar torget heimar smidur lagerd",
    before: "nu",
    after: "en",
    names: "ulrikson bergmar haldorsk sigrun nordlund",
    brands: "maanlid nordtek lunagard stierne",
    station: "skor hobedgar inngang utgang",
};

/// Letters hang from a line at their head.
const SOUTHERN: Tongue = Tongue {
    narrow: true,
    letters: [
        "M0,14H66M50,14V90M16,34Q38,28 33,46Q28,56 20,54Q40,58 34,76Q24,90 10,74M36,54H50",
        "M0,14H66M33,14V32Q10,38 16,60Q28,84 54,68",
        "M0,14H66M33,14V40Q12,40 14,56Q22,68 44,60Q56,78 32,92",
        "M0,14H66M50,14V90M18,14V90",
        "M0,14H66M18,14V38Q48,34 48,58Q44,86 12,78",
        "M0,14H66M33,14V90M33,50Q8,32 9,54Q14,70 33,56Q57,32 57,54Q56,72 46,76",
        "M0,14H66M16,14V68H50M50,14V90",
        "M0,14H66M50,14V90M50,52H24A8,8 0 1 0 24,53",
        "M0,14H66M20,14Q52,24 42,44Q30,60 14,50L48,90",
        "M0,14H66M52,14V90M14,28Q38,28 28,46L12,54L38,86M26,54H52",
        "M0,14H66M50,14V90M50,42Q16,38 16,60Q16,76 30,86",
        "M0,14H66M52,14V90M52,50Q36,32 31,54Q22,32 11,50Q8,74 24,80",
        "M0,14H66M50,14V90M50,40Q14,32 14,54Q16,76 50,66M20,40L46,68",
        "M0,14H66M33,14V32Q12,34 14,52Q20,64 38,56Q56,60 40,90",
        "M0,14H66M52,14V90M16,14V56Q18,66 30,58V14",
        "M0,14H66M33,14V30H14Q52,38 46,54Q20,48 18,68Q26,86 50,80",
    ],
    trades: "karmal nidhi dhanal bastra bhogan kahbi granth keshal madira khelna balag ausadi bidhal nibas kalash hattam grihal silbak gudam",
    before: "su",
    after: "am",
    names: "lakshman gorakhin mehrash surendra dhabali",
    brands: "kandra antarik bidhut sagaram",
    station: "mansh kendral brabesh nikas",
};

/// Plain figures: circles, bars, crosses.
const SAVANNA: Tongue = Tongue {
    narrow: false,
    letters: [
        "M50,12L86,84H14Z",
        "M50,14A36,36 0 1 0 50.1,14M50,14V86",
        "M50,12V88M24,50h.1M76,50h.1",
        "M50,16A34,34 0 1 0 50.1,16M50,50h.1",
        "M16,16V56A34,30 0 0 0 84,56V16",
        "M18,18L82,82M82,18L18,82M50,14h.1M50,86h.1",
        "M14,84V18L50,56L86,18V84",
        "M20,14V86M50,14V86M80,14V86",
        "M50,12A20,20 0 1 0 50.1,12M50,52V88M28,72H72",
        "M20,16H80L20,84H80",
        "M14,50H86M50,14V86",
        "M30,14V86M70,14V86",
        "M18,18H82V82H18ZM18,50H82",
        "M50,10L88,50L50,90L12,50Z",
        "M80,24A38,38 0 1 0 80,76M56,50h.1",
        "M18,16L50,48L82,16M18,52L50,84L82,52",
    ],
    trades: "kasig benga dukal nguol shiba buna tabul nuele tembu mikes nguma dalil skule lalak sanga soko numba kindal ghala",
    before: "m",
    after: "ni",
    names: "makoandi babatun sundiat adesola okonko",
    brands: "nguesi umeme angani tamtam",
    station: "reli stesheni ingia toka",
};

/// Waves, hooks and spirals.
const OCEANIC: Tongue = Tongue {
    narrow: false,
    letters: [
        "M54,50A9,9 0 0 1 36,50A19,19 0 0 1 74,50A29,29 0 0 1 16,50A37,37 0 0 1 90,50",
        "M8,38Q29,10 50,34T92,30M8,74Q29,46 50,70T92,66",
        "M50,8Q16,50 50,92Q84,50 50,8Z",
        "M50,14A36,36 0 1 0 50.1,14M28,54Q50,28 72,54",
        "M16,18Q14,86 50,86T84,18",
        "M28,10V90M28,50Q64,48 78,14M28,50Q64,52 78,86",
        "M12,86Q12,18 32,18Q50,18 50,70Q50,18 68,18Q88,18 88,86",
        "M16,86Q18,14 50,14T84,86",
        "M28,90V40A23,23 0 1 1 52,64",
        "M80,24Q50,2 30,24Q20,46 50,50T70,76Q50,98 20,76",
        "M10,34Q50,4 90,34M50,20V90",
        "M30,10Q22,86 56,86Q84,84 78,56",
        "M24,10V88Q86,92 80,62Q70,42 24,50",
        "M20,88Q14,20 50,14Q90,30 76,64Q56,90 20,88Z",
        "M82,30Q60,4 30,26Q6,60 34,84Q72,96 80,60H52",
        "M22,10V90M22,58Q50,28 74,54V90M74,20h.1",
    ],
    trades: "taria monia kaihu kahu umukai kahe buka makae inua takaro koriko rongoa kura hotera toia makete kainga mahia taonga",
    before: "te",
    after: "nui",
    names: "tanemoa hinerau maukoro rangiata kealoha",
    brands: "marama moanalu uira tairoa",
    station: "ara teihana urunga butanga",
};

/// English, trade by trade.
const ENGLISH: [&str; TRADES] = [
    "OFFICES LAW&TAX NOTARY REALTY DESIGN AGENCY",
    "BANK SAVINGS EXCHANGE CREDIT TRUST",
    "GROCER DELI FOODS BUTCHER FISH 24H",
    "TAILOR FASHION SHOES DRESS HATS VINTAGE",
    "DINER GRILL BURGERS PIZZA BISTRO STEAKS NOODLES",
    "CAFE COFFEE BAKERY TEAROOM DONUTS",
    "BOOKS PAPERS COMICS PRINTS",
    "SALON BARBER HAIR NAILS BEAUTY",
    "BAR PUB SALOON TAVERN COCKTAIL ALES",
    "ARCADE GAMES BOWLING CASINO KARAOKE",
    "GYM FITNESS BOXING YOGA DANCE",
    "CLINIC PHARMACY DENTIST OPTICIAN",
    "SCHOOL LIBRARY COLLEGE MUSIC",
    "HOTEL INN MOTEL ROOMS SUITES",
    "GALLERY MUSEUM ANTIQUES PHOTO ART",
    "MARKET BAZAAR GIFTS OUTLET MALL",
    "MANOR THE*ELMS TERRACE HEIGHTS",
    "WORKS FOUNDRY GARAGE MOTORS TOOLS",
    "CARGO STORAGE FREIGHT DEPOT",
];

/// Marks everybody understands, one per trade, in a square of 100.
const PICTURES: [&str; TRADES] = [
    "M16,34H84V82H16ZM36,34V20H64V34M16,56H84",
    "M12,38L50,14L88,38ZM24,46V72M50,46V72M76,46V72M12,84H88",
    "M50,30Q20,16 18,50Q22,86 50,82Q78,86 82,50Q80,16 50,30Q50,16 62,10",
    "M34,16L10,34L22,50L30,44V86H70V44L78,50L90,34L66,16Q50,32 34,16Z",
    "M30,12V88M18,12V34Q30,48 42,34V12M70,88V12Q52,30 58,54H70",
    "M16,34H70V62Q68,84 43,84Q18,84 16,62ZM70,42Q90,40 86,54Q82,66 70,64M34,12V22M52,12V22",
    "M50,28Q30,14 10,22V80Q30,72 50,86Q70,72 90,80V22Q70,14 50,28V86",
    "M26,64A12,12 0 1 0 26.1,64M74,64A12,12 0 1 0 74.1,64M34,66L70,12M66,66L30,12",
    "M14,16H86L50,54ZM50,54V86M30,86H70",
    "M28,32H72Q92,34 90,66Q82,84 68,66H32Q18,84 10,66Q8,34 28,32ZM34,42V56M27,49H41M66,49h.1",
    "M30,50H70M28,26V74M14,36V64M72,26V74M86,36V64",
    "M38,14H62V38H86V62H62V86H38V62H14V38H38Z",
    "M50,20L92,40L50,60L8,40ZM26,50V72Q50,88 74,72V50M92,40V66",
    "M12,22V82M12,66H88V82M88,66V52Q86,44 74,44H42V66M27,48h.1",
    "M14,18H86V82H14ZM22,72L42,46L56,62L66,52L78,72M66,34h.1",
    "M12,42H88L78,84H22ZM30,42L42,16M70,42L58,16M40,54V72M60,54V72",
    "M10,50L50,14L90,50M22,42V86H78V42M42,86V62H58V86",
    "M12,86V46L36,60V46L60,60V14H76V60H88V86Z",
    "M50,12L86,30V70L50,88L14,70V30ZM14,30L50,48L86,30M50,48V88",
];

fn tongue(c: Culture) -> Option<&'static Tongue> {
    Some(match c {
        Culture::Eastern | Culture::Western => return None,
        Culture::Desert => &DESERT,
        Culture::Stepped => &STEPPED,
        Culture::Northern => &NORTHERN,
        Culture::Southern => &SOUTHERN,
        Culture::Savanna => &SAVANNA,
        Culture::Oceanic => &OCEANIC,
    })
}

/// What one culture has to put on its signs.
pub struct Vocabulary {
    /// Words and marks of each trade.
    pub trades: Vec<(Vec<String>, Vec<String>)>,
    /// Owners, fit for any trade.
    pub names: Vec<String>,
    pub brands: Vec<String>,
    /// Platforms one and two, central station, way in, way out.
    pub station: Vec<String>,
}

fn list(s: &str) -> Vec<String> {
    s.split(' ').map(|w| w.replace('*', " ")).collect()
}

/// The words of a culture other than the eastern one. A picture is written `#` and a letter for its trade.
pub fn vocabulary(c: Culture) -> Vocabulary {
    let picture = |k: usize| vec![format!("#{}", (b'a' + k as u8) as char)];
    let Some(t) = tongue(c) else {
        return Vocabulary {
            trades: ENGLISH.iter().enumerate().map(|(k, w)| (list(w), picture(k))).collect(),
            names: list("MILLER'S HUDSON BAXTER FINCH&CO O'NEILL PARKER"),
            brands: list("SEAMOON MOONTRIP ORBITAL QUANTUM CYBER"),
            station: list("TRACK*1 TRACK*2 CENTRAL ENTRANCE EXIT"),
        };
    };
    let trades = t.trades.split(' ').enumerate().map(|(k, w)| {
        let all = [w.to_string(), format!("{}{w}", t.before), format!("{w}{}", t.after)];
        (all.into_iter().filter(|w| w.len() <= MAX_LEN).collect(), picture(k))
    });
    let st = list(t.station);
    let station = vec![format!("{}1", st[0]), format!("{}2", st[0]), st[1].clone(), st[2].clone(), st[3].clone()];
    Vocabulary { trades: trades.collect(), names: list(t.names), brands: list(t.brands), station }
}

/// Spells a word of `vocabulary`.
pub fn spell(c: Culture, word: &str) -> Vec<Glyph> {
    if let Some(k) = word.strip_prefix('#') {
        return vec![Glyph { shape: Shape::Strokes(PICTURES[(k.as_bytes()[0] - b'a') as usize]), narrow: false }];
    }
    let Some(t) = tongue(c) else { return print(word, false) };
    let letter = |ch: char| match (SOUNDS.find(ch), ch, t.narrow) {
        (Some(i), ..) => t.letters[i],
        // Numbers are told by strokes
        (_, '1', true) => "M33,26V74",
        (_, '2', true) => "M22,26V74M44,26V74",
        (_, '1', false) => "M50,26V74",
        (_, '2', false) => "M36,26V74M64,26V74",
        _ => panic!("no letter for {ch} in {word}"),
    };
    word.chars().map(|ch| Glyph { shape: Shape::Strokes(letter(ch)), narrow: t.narrow }).collect()
}

/// Spells a Japanese or Latin word with the system font.
pub fn print(word: &str, upright: bool) -> Vec<Glyph> {
    let narrow = word.is_ascii();
    word.chars().map(|ch| Glyph { shape: Shape::Font { ch, upright: upright && ch == 'ー' }, narrow }).collect()
}
