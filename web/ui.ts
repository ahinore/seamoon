import type { SeamoonEngine } from './pkg/seamoon_web.js';
import type { NavMapOverlay } from './navMap';
import type { Sound } from './sound';

/** `FlightMode` in the engine. */
export const MODE = { fly: 0, plane: 1, buggy: 2, voyage: 3, walk: 4, hop: 5, ship: 6, sub: 7, space: 8 } as const;
const TIERS = ['村', '小都市', '中都市', '大都市'];
/** Numbers per place in `places`. */
const PLACE_ROW = 4;
type World = 'earth' | 'nature' | 'ruins' | 'moon' | 'space';
const RUINS_KEY = 'seamoon.ruins';
const FOUND = '発見済み';
/** Around the Earth, on the way to the Moon, around the Moon. */
const REGIONS: Record<number, string> = { 1: '地球の軌道', 2: '月への途中', 3: '月の軌道', 4: '地球の宇宙港', 5: '小惑星帯', 6: '彗星', 7: '人工衛星' };

interface Row { about: HTMLElement; title: HTMLElement; row: HTMLButtonElement; far: HTMLElement; name: string; group: string; pop: number; km: number }
/** Numbers per town in `atlas_towns`. */
const ROW = 4;

export interface UiHost {
  engine: SeamoonEngine;
  navMap: NavMapOverlay;
  sound: Sound;
  touch: boolean;
  quality(): number;
  setQuality(q: number): void;
  details(): boolean;
  setDetails(on: boolean): void;
}

interface Choice {
  label: string;
  on?: () => boolean;
  run: () => void;
}
interface Item {
  label: string;
  key?: string;
  /** Key code, when it does something else than running the only choice. */
  code?: string;
  cycle?: () => void;
  choices: Choice[];
}

/** Camera distances offered in the menu, relative to the usual one. */
const ZOOMS: [string, number][] = [['近い', 0.7], ['標準', 1], ['遠い', 1.7], ['とても遠い', 3]];
const ZOOM_KEY = 'seamoon.camera';
const MARKERS_KEY = 'seamoon-markers';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls = '', text = ''): HTMLElementTagNameMap[K] => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  return e;
};
const people = (n: number) => (n >= 10_000 ? `${(n / 10_000).toFixed(1)}万人` : `${Math.round(n).toLocaleString()}人`);
const distance = (km: number) => (km >= 100_000 ? `${(km / 10_000).toFixed(1)}万 km` : `${km < 100 ? km.toFixed(1) : Math.round(km).toLocaleString()} km`);

const HELP: Record<number, [string, string][]> = {
  [MODE.fly]: [['W A S D', '前後左右に移動'], ['E / Q', '上昇・下降'], ['Shift', '加速'], ['ホイール', '速さの倍率'], ['Z / X', '傾ける'], ['クリック', 'マウスで見回す(Escで解除)']],
  [MODE.walk]: [['W A S D', '歩く'], ['Shift', '走る'], ['Space', 'ジャンプ・段差を登る'], ['O', '近くの乗り物に乗る・座る・降りる'], ['E / Q', '左右を向く'], ['クリック', 'マウスで見回す(Escで解除)'], ['ホイール , .', 'カメラの距離']],
  [MODE.buggy]: [['W / S', 'アクセル・ブレーキと後退'], ['A / D', 'ハンドル'], ['Space', 'ドリフト'], ['Shift', 'ターボ'], ['ホイール , .', 'カメラの距離']],
  [MODE.plane]: [['W / S', '機首を下げる・上げる'], ['A / D', '傾けて旋回'], ['E / Q', '推力を増やす・減らす'], ['Z / X', 'ラダー'], ['Shift', 'アフターバーナー'], ['ホイール , .', 'カメラの距離']],
  [MODE.ship]: [['W / S', '前進・後退'], ['A / D', '舵'], ['Shift', 'ターボ'], ['Space', '止まる'], ['マウス', 'まわりを見る'], ['ホイール , .', 'カメラの距離']],
  [MODE.sub]: [['W / S', '前進・後退'], ['A / D', '舵'], ['E / Q', '浮上・潜航'], ['Shift', '全速'], ['Space', '止まる'], ['マウス', 'まわりを見る'], ['ホイール , .', 'カメラの距離']],
  [MODE.space]: [['W / S', '推力を増やす・減らす'], ['A / D', '左右に旋回'], ['マウス', '機首の向き'], ['E / Q', '上昇・下降と着陸'], ['Z / X', '傾ける'], ['Shift', 'ブースト'], ['Space', '止まる'], ['ホイール , .', 'カメラの距離']],
};
const TOUCH_HELP: Record<number, [string, string][]> = {
  [MODE.fly]: [['左の円', '前後左右に移動'], ['画面をなぞる', '見回す'], ['右のボタン', '上昇・下降・加速']],
  [MODE.walk]: [['左の円', '歩く'], ['画面をなぞる', '見回す'], ['右のボタン', 'ジャンプ・走る'], ['下に出るボタン', '乗る・座る・降りる'], ['2本指でつまむ', 'カメラの距離']],
  [MODE.buggy]: [['左の円', 'アクセルとハンドル'], ['右のボタン', 'ドリフト・ブレーキ・ターボ'], ['2本指でつまむ', 'カメラの距離']],
  [MODE.plane]: [['左の円', '機首の上下と旋回'], ['右のボタン', '推力・アフターバーナー'], ['2本指でつまむ', 'カメラの距離']],
  [MODE.ship]: [['左の円', '前進・後退と舵'], ['右のボタン', '止まる・ターボ'], ['画面をなぞる', 'まわりを見る'], ['2本指でつまむ', 'カメラの距離']],
  [MODE.sub]: [['左の円', '前進・後退と舵'], ['右のボタン', '浮上・潜航・全速'], ['画面をなぞる', 'まわりを見る'], ['2本指でつまむ', 'カメラの距離']],
  [MODE.space]: [['左の円', '推力と旋回'], ['画面をなぞる', '機首の向き'], ['右のボタン', '上昇・下降・傾き・ブースト'], ['2本指でつまむ', 'カメラの距離']],
};
const HINT: Record<number, string> = {
  [MODE.fly]: 'WASD 移動 ・ E/Q 上昇下降 ・ Shift 加速 ・ クリックで見回す',
  [MODE.walk]: 'WASD 歩く ・ Shift 走る ・ Space ジャンプ ・ 電車は開いたドアから乗れます',
  [MODE.buggy]: 'W アクセル ・ S ブレーキ ・ A/D ハンドル ・ Space ドリフト ・ Shift ターボ',
  [MODE.plane]: 'W/S 機首 ・ A/D 旋回 ・ E/Q 推力 ・ Shift アフターバーナー',
  [MODE.ship]: 'W/S 前進・後退 ・ A/D 舵 ・ Shift ターボ ・ Space 止まる',
  [MODE.sub]: 'W/S 前進・後退 ・ A/D 舵 ・ E 浮上 ・ Q 潜航 ・ Space 止まる',
  [MODE.space]: 'W/S 推力 ・ A/D 旋回 ・ マウス 機首 ・ E/Q 上昇下降 ・ Shift ブースト ・ Space 止まる',
};

/** Menu, mode buttons, list of destinations and the banner shown on the way to one. */
export class Ui {
  private readonly items: Item[] = [];
  private readonly refresh: (() => void)[] = [];
  private readonly rows = new Map<number, Row>();
  /** Cities on the Moon and stations, by their numbers. */
  private readonly places = new Map<number, Row & { world: World }>();
  private readonly ruins = new Map<number, Row & { found: boolean }>();
  private world: World = 'earth';
  /** Whether stations, lunar cities and ruins are pointed out in the view. */
  markers = new URLSearchParams(location.search).get('markers') === '1';
  private open: 'menu' | 'towns' | 'lift' | null = null;
  /** Kind of town or place to show, or all. */
  private group = '';
  private byPeople = false;
  private exploring = true;
  private listedAt = 0;
  private pressed = false;
  private travelling = false;
  private moon = false;
  private bannerUntil = 0;
  private lastMode = '';
  /** Something found not long ago, and until when to speak of it. */
  private find = '';
  private findUntil = 0;
  private pad: boolean;

  constructor(private readonly host: UiHost) {
    this.pad = host.touch;
    try {
      const k = Number(localStorage.getItem(ZOOM_KEY));
      if (k > 0) host.engine.set_cam_zoom(k);
    } catch { /* no storage: start at the usual distance */ }
    try {
      host.engine.restore_ruins(localStorage.getItem(RUINS_KEY) ?? '');
    } catch { /* nothing found yet */ }
    try {
      if (localStorage.getItem(MARKERS_KEY) === '1') this.markers = true;
    } catch { /* they stay hidden */ }
    document.body.classList.toggle('show-pad', this.pad);
    this.buildMenu();
    for (const b of document.querySelectorAll<HTMLButtonElement>('#modes button')) {
      const m = Number(b.dataset.mode);
      this.onClick(b, () => this.setMode(m));
      this.refresh.push(() => {
        const now = host.engine.mode_id();
        b.setAttribute('aria-pressed', String(m === now));
        b.disabled = this.travelling;
      });
    }
    this.onClick($('btn-menu'), () => this.show(this.open === 'menu' ? null : 'menu'));
    this.onClick($('btn-towns'), () => this.show(this.open === 'towns' ? null : 'towns'));
    for (const b of document.querySelectorAll<HTMLButtonElement>('.panel .close')) this.onClick(b, () => this.show(null));
    this.onClick($('banner-stop'), () => { host.engine.stop_travel(); this.sync(); });
    $('town-search').addEventListener('input', () => this.arrange());
    for (const b of document.querySelectorAll<HTMLButtonElement>('#worlds button')) {
      this.onClick(b, () => this.showWorld(b.dataset.world as World));
    }
    for (const b of document.querySelectorAll<HTMLButtonElement>('#town-order button')) {
      this.onClick(b, () => {
        this.byPeople = b.dataset.order === 'people';
        this.arrange();
      });
    }
    // Never move a row away from under a finger
    $('town-list').addEventListener('pointerdown', () => { this.pressed = true; });
    for (const e of ['pointerup', 'pointercancel']) window.addEventListener(e, () => { this.pressed = false; });
    this.onClick($('ride'), () => this.ride());
    this.showWorld('earth');
    this.sync();
  }

  /** Buttons give the keyboard back to the game after a click, but stay reachable by Tab inside the panels. */
  private onClick(b: HTMLElement, run: () => void) {
    b.addEventListener('click', (e) => {
      this.host.sound.cue('tick');
      run();
      if (e.detail > 0) b.blur();
      this.sync();
    });
  }

  /** Get on or off; in front of a lift, ask for the floor. */
  private ride() {
    const { engine } = this.host;
    const floors = engine.lift_floors();
    if (!floors) {
      engine.ride_button();
      return;
    }
    if (this.open === 'lift') return this.show(null);
    // Top floor first, as on the panel in a cabin
    $('lift-list').replaceChildren(...floors.split('\n').map((f, i) => {
      const here = f.startsWith('*');
      const b = el('button', '', here ? f.slice(1) : f) as HTMLButtonElement;
      b.type = 'button';
      if (here) b.setAttribute('aria-current', 'true');
      this.onClick(b, () => { engine.lift_to(i); this.show(null); });
      return b;
    }).reverse());
    this.show('lift');
    $('lift-list').querySelector('[aria-current]')?.scrollIntoView({ block: 'center' });
  }

  /** Move the camera behind the craft nearer (below 1) or farther away. */
  zoomBy(f: number) { this.zoomTo(this.host.engine.cam_zoom() * f); }

  private zoomTo(k: number) {
    this.host.engine.set_cam_zoom(k);
    try {
      localStorage.setItem(ZOOM_KEY, this.host.engine.cam_zoom().toFixed(3));
    } catch { /* only for this visit then */ }
  }

  private setMode(m: number) {
    const { engine } = this.host;
    if (m !== engine.mode_id() && !this.travelling) engine.go(m);
  }

  /** The craft that shares most with the one in use: land and air, on and under water. */
  private transform() {
    const other: Record<number, number> = {
      [MODE.buggy]: MODE.plane, [MODE.plane]: MODE.buggy, [MODE.ship]: MODE.sub, [MODE.sub]: MODE.ship, [MODE.space]: MODE.plane,
    };
    const to = other[this.host.engine.mode_id()];
    if (to !== undefined) this.setMode(to);
  }

  private buildMenu() {
    const h = this.host;
    const e = h.engine;
    const swap = (m: number) => () => (e.mode_id() === m ? this.setMode(MODE.fly) : this.setMode(m));
    const away = (run: () => void) => () => { run(); this.show(null); };
    const onOff = (get: () => boolean, flip: () => void): Choice[] => [
      { label: 'オン', on: get, run: () => { if (!get()) flip(); } },
      { label: 'オフ', on: () => !get(), run: () => { if (get()) flip(); } },
    ];
    const groups: [string, Item[]][] = [
      ['行き先', [
        { label: '行き先を選ぶ', key: 'J', code: 'KeyJ', choices: [
          { label: '都市', run: () => { this.showWorld('earth'); this.show('towns'); } },
          { label: '自然', run: () => { this.showWorld('nature'); this.show('towns'); } },
          { label: '遺跡', run: () => { this.showWorld('ruins'); this.show('towns'); } },
          { label: '月面', run: () => { this.showWorld('moon'); this.show('towns'); } },
          { label: '宇宙', run: () => { this.showWorld('space'); this.show('towns'); } },
        ] },
        { label: 'まだ見ていない都市', key: 'U', code: 'KeyU', choices: [{ label: '飛んでいく', run: away(() => e.fly_to_next_city()) }] },
        { label: 'まだ見ていない遺跡', key: 'I', code: 'KeyI', choices: [{ label: '飛んでいく', run: away(() => e.fly_to_next_ruin()) }] },
        { label: '月と地球の間', key: 'P', code: 'KeyP', choices: [{ label: '自動で飛ぶ', on: () => e.mode_id() === MODE.voyage, run: away(() => e.toggle_voyage()) }] },
        { label: '宇宙ステーション', key: 'N', code: 'KeyN', choices: [{ label: '次へ飛ぶ', run: away(() => e.fly_to_next_structure(false)) }] },
        { label: '月面都市', key: 'K', code: 'KeyK', choices: [{ label: '次へ飛ぶ', run: away(() => e.fly_to_next_structure(true)) }] },
      ]],
      ['乗り物', [
        { label: '歩く・降りる', key: 'R', code: 'KeyR', choices: [{ label: '歩く', on: () => e.mode_id() === MODE.walk, run: swap(MODE.walk) }] },
        { label: '近くの乗り物に乗る・降りる', key: 'O', code: 'KeyO', choices: [{ label: '乗る・座る・降りる', run: () => this.ride() }] },
        { label: '車(月面では探査車)', key: 'B', code: 'KeyB', choices: [{ label: '運転する', on: () => e.mode_id() === MODE.buggy, run: swap(MODE.buggy) }] },
        { label: '飛行機', key: 'C', code: 'KeyC', choices: [{ label: '操縦する', on: () => e.mode_id() === MODE.plane, run: swap(MODE.plane) }] },
        { label: '船', key: '5', choices: [{ label: '操縦する', on: () => e.mode_id() === MODE.ship, run: swap(MODE.ship) }] },
        { label: '潜水艦', key: '6', choices: [{ label: '操縦する', on: () => e.mode_id() === MODE.sub, run: swap(MODE.sub) }] },
        { label: '宇宙船', key: '7', choices: [{ label: '操縦する', on: () => e.mode_id() === MODE.space, run: swap(MODE.space) }] },
        { label: '対になる乗り物へ変形', key: 'G', code: 'KeyG', choices: [{ label: '変形', run: () => this.transform() }] },
        { label: '自由飛行の速さ', key: 'ホイール', choices: [
          { label: '半分', run: () => e.adjust_speed_mult(0.5) },
          { label: '2倍', run: () => e.adjust_speed_mult(2) },
        ] },
      ]],
      ['見え方', [
        { label: '視点', key: 'F', code: 'KeyF', cycle: () => e.toggle_third_person(), choices: [
          { label: '後ろから', on: () => e.third_person(), run: () => { if (!e.third_person()) e.toggle_third_person(); } },
          { label: '本人の目', on: () => !e.third_person(), run: () => { if (e.third_person()) e.toggle_third_person(); } },
        ] },
        { label: '後ろからの距離', key: ', .', choices: ZOOMS.map(([label, k]) => ({
          label,
          // The nearest one on offer
          on: () => ZOOMS.reduce((a, b) => (Math.abs(Math.log(b[1] / e.cam_zoom())) < Math.abs(Math.log(a[1] / e.cam_zoom())) ? b : a))[1] === k,
          run: () => { if (!e.third_person()) e.toggle_third_person(); this.zoomTo(k); },
        })) },
        { label: '地図', key: 'M', code: 'KeyM', cycle: () => h.navMap.toggle(), choices: ['なし', '小', '大'].map((label, i) => ({
          label, on: () => h.navMap.mapSize() === i, run: () => h.navMap.setSize(i),
        })) },
        { label: '時刻', key: 'T', code: 'KeyT', cycle: () => e.cycle_sun_time(), choices: ['朝', '昼', '夕方', '夜'].map((label, i) => ({
          label, run: () => e.set_day_part(i),
        })) },
        { label: '雲', choices: onOff(() => e.clouds_enabled(), () => e.toggle_clouds()) },
        { label: '天気', choices: ['おまかせ', '晴れ', '雨', '雪', '砂嵐', '霧'].map((label, i) => ({
          label, on: () => e.weather() === i, run: () => e.set_weather(i),
        })) },
        { label: '自動で水平に戻す', key: 'L', code: 'KeyL', cycle: () => e.toggle_auto_level(), choices: onOff(() => e.auto_level_enabled(), () => e.toggle_auto_level()) },
        { label: '画質', key: 'V', code: 'KeyV', cycle: () => h.setQuality((h.quality() + 1) % 3), choices: ['軽い', '標準', '高い'].map((label, i) => ({
          label, on: () => h.quality() === i, run: () => h.setQuality(i),
        })) },
        { label: '施設・遺跡のマーカー', choices: onOff(() => this.markers, () => {
          this.markers = !this.markers;
          try {
            localStorage.setItem(MARKERS_KEY, this.markers ? '1' : '0');
          } catch { /* for this visit only */ }
        }) },
        { label: '画面の操作ボタン', choices: onOff(() => this.pad, () => {
          this.pad = !this.pad;
          document.body.classList.toggle('show-pad', this.pad);
        }) },
        { label: '詳しい数値', key: 'H', code: 'KeyH', cycle: () => h.setDetails(!h.details()), choices: onOff(() => h.details(), () => h.setDetails(!h.details())) },
      ]],
    ];
    const { sound } = h, steps = ['なし', '小', '中', '大'];
    groups.splice(2, 0, ['音', [
      { label: '音', key: 'Y', code: 'KeyY', cycle: () => sound.toggle(), choices: onOff(() => !sound.muted, () => sound.toggle()) },
      { label: '効果音', choices: steps.map((label, i) => ({ label, on: () => sound.effects === i, run: () => sound.setEffects(i) })) },
      { label: 'BGM', choices: steps.map((label, i) => ({ label, on: () => sound.tunes === i, run: () => sound.setTunes(i) })) },
    ]]);
    const body = $('menu-body');
    for (const [title, items] of groups) {
      body.append(el('h3', '', title));
      for (const it of items) {
        this.items.push(it);
        const row = el('div', 'item');
        const name = el('span', 'name', it.label);
        if (it.key && !h.touch) name.append(el('kbd', '', it.key));
        const set = el('div', 'set');
        for (const c of it.choices) {
          const b = el('button', '', c.label);
          b.type = 'button';
          this.onClick(b, c.run);
          if (c.on) this.refresh.push(() => b.setAttribute('aria-pressed', String(c.on!())));
          set.append(b);
        }
        row.append(name, set);
        body.append(row);
      }
    }
    body.append(el('h3', '', '操作のしかた'));
    const help = el('dl');
    help.id = 'help';
    body.append(help);
  }

  /** Runs what a key stands for; false if it stands for nothing here. */
  key(code: string): boolean {
    if (code === 'Escape' || code === 'Tab') {
      if (code === 'Escape' && !this.open) return false;
      this.show(this.open ? null : 'menu');
      return true;
    }
    if (code === 'Comma' || code === 'Period') {
      this.zoomBy(code === 'Comma' ? 0.8 : 1.25);
      this.sync();
      return true;
    }
    // Digits stand for the buttons at the top, from the left
    const n = /^(?:Digit|Numpad)([1-7])$/.exec(code);
    if (n) {
      this.setMode([MODE.fly, MODE.walk, MODE.buggy, MODE.plane, MODE.ship, MODE.sub, MODE.space][Number(n[1]) - 1]);
      this.sync();
      return true;
    }
    const it = this.items.find((i) => i.code === code);
    if (!it) return false;
    if (code === 'KeyJ' && this.open === 'towns') this.show(null);
    else (it.cycle ?? it.choices[0].run)();
    this.sync();
    return true;
  }

  show(what: 'menu' | 'towns' | 'lift' | null) {
    if (what && what !== this.open) this.host.sound.cue('open');
    this.open = what;
    $('menu').hidden = what !== 'menu';
    $('towns').hidden = what !== 'towns';
    $('lift').hidden = what !== 'lift';
    $('btn-menu').setAttribute('aria-expanded', String(what === 'menu'));
    $('btn-towns').setAttribute('aria-expanded', String(what === 'towns'));
    document.body.classList.toggle('panel-open', what !== null);
    if (what) document.exitPointerLock?.();
    if (what === 'towns') {
      this.listedAt = 0;
      this.update(performance.now());
      if (!this.host.touch) $('town-search').focus();
    } else if (document.activeElement instanceof HTMLElement) {
      document.activeElement.blur();
    }
  }

  /** Called every frame. */
  update(now: number) {
    const moon = this.host.engine.on_moon();
    if (moon !== this.moon) {
      this.moon = moon;
      document.querySelector<HTMLButtonElement>('#modes [data-mode="2"]')!.textContent = moon ? '探査車' : '車';
    }
    if (this.open === 'towns') {
      if (this.exploring && this.world === 'earth') this.exploring = this.host.engine.explore_atlas(this.host.touch ? 1 : 2) < 1;
      if (this.world === 'ruins') this.host.engine.explore_ruins();
      if (now - this.listedAt > (this.exploring && !this.host.touch ? 600 : 1500) && !this.pressed) {
        this.listedAt = now;
        this.list();
      }
    }
  }

  /** Turn to the list of one of the three worlds. */
  private showWorld(w: World) {
    this.world = w;
    this.group = '';
    this.listedAt = 0;
    $('town-list').scrollTop = 0;
    const groups = w === 'earth' ? [...TIERS].reverse() : w === 'space' ? Object.values(REGIONS) : w === 'ruins' ? ['地球', '月', FOUND] : [...new Set([...this.eachPlace()].filter((p) => p.world === w).map((p) => p.group))];
    $('town-tiers').replaceChildren(...['', ...groups].map((g) => {
      const b = el('button', '', g || 'すべて');
      b.type = 'button';
      b.dataset.group = g;
      this.onClick(b, () => {
        this.group = g;
        this.arrange();
      });
      return b;
    }));
    this.list();
  }

  private eachPlace() {
    const { engine } = this.host;
    const t = engine.places();
    for (let i = 0; i < t.length; i += PLACE_ROW) {
      const [id, region, pop, km] = t.subarray(i, i + PLACE_ROW);
      let r = this.places.get(id);
      if (!r) {
        const [name, kind] = engine.place_name(id).split('|');
        const world: World = region === 0 ? 'moon' : 'space';
        r = { ...this.makeRow(name, pop ? `${kind} ・ 人口${people(pop)}` : kind, () => engine.fly_to_place(id)), world, group: REGIONS[region] ?? kind, pop, km };
        this.places.set(id, r);
      }
      r.km = km;
      r.far.textContent = distance(km);
    }
    const s = engine.sights();
    for (let i = 0; i < s.length; i += 3) {
      const [n, , km] = s.subarray(i, i + 3);
      // Numbered after everything else
      const id = 1e6 + n;
      let r = this.places.get(id);
      if (!r) {
        const [name, kind, group] = engine.sight_name(n).split('|');
        r = { ...this.makeRow(name, kind, () => engine.fly_to_sight(n)), world: 'nature', group, pop: 0, km };
        this.places.set(id, r);
      }
      r.km = km;
      r.far.textContent = distance(km);
    }
    return this.places.values();
  }

  /** Only those one has been to go by their names. */
  private eachRuin() {
    const { engine } = this.host;
    const t = engine.ruins();
    for (let i = 0; i < t.length; i += 4) {
      const [id, moon, found, km] = t.subarray(i, i + 4);
      let r = this.ruins.get(id);
      if (!r || r.found !== found > 0) {
        const [name, kind, story] = engine.ruin_name(id).split('|');
        const where = moon ? '月' : '地球';
        const [title, about] = found ? [name, `${where} ・ ${story}`] : [`？ ${kind}`, `${where} ・ まだ誰も訪れていません`];
        if (!r) {
          r = { ...this.makeRow(title, about, () => engine.fly_to_ruin(id)), group: where, pop: 0, km, found: false };
          this.ruins.set(id, r);
        }
        r.title.textContent = r.name = title;
        r.about.textContent = about;
        r.found = found > 0;
      }
      r.km = km;
      r.far.textContent = distance(km);
    }
  }

  private makeRow(name: string, about: string, go: () => boolean) {
    const row = el('button', 'town');
    row.type = 'button';
    const left = el('span', 'who');
    const [title, small] = [el('b', '', name), el('small', '', about)];
    left.append(title, small);
    const far = el('span', 'far');
    row.append(left, far);
    this.onClick(row, () => { if (go()) this.show(null); });
    return { row, far, name, title, about: small };
  }

  private list() {
    const { engine } = this.host;
    if (this.world !== 'earth') {
      if (this.world === 'ruins') this.eachRuin();
      else this.eachPlace();
      this.arrange();
      return;
    }
    const t = engine.atlas_towns();
    const seen = new Set<number>();
    for (let i = 0; i < t.length; i += ROW) {
      const [id, tier, pop, km] = t.subarray(i, i + ROW);
      seen.add(id);
      let r = this.rows.get(id);
      if (!r) {
        r = { ...this.makeRow(engine.town_name_of(id), `${TIERS[tier]} ・ 人口${people(pop)}`, () => engine.fly_to_town(id)), group: TIERS[tier], pop, km };
        r.row.dataset.tier = String(tier);
        this.rows.set(id, r);
      }
      r.km = km;
      r.far.textContent = distance(km);
    }
    for (const [id, r] of this.rows) {
      if (!seen.has(id)) {
        r.row.remove();
        this.rows.delete(id);
      }
    }
    this.arrange();
  }

  private arrange() {
    const q = $<HTMLInputElement>('town-search').value.trim();
    for (const b of document.querySelectorAll<HTMLButtonElement>('#worlds button')) b.setAttribute('aria-pressed', String(b.dataset.world === this.world));
    for (const b of document.querySelectorAll<HTMLButtonElement>('#town-tiers button')) b.setAttribute('aria-pressed', String(b.dataset.group === this.group));
    for (const b of document.querySelectorAll<HTMLButtonElement>('#town-order button')) b.setAttribute('aria-pressed', String((b.dataset.order === 'people') === this.byPeople));
    const all: Row[] = this.world === 'earth' ? [...this.rows.values()] : this.world === 'ruins' ? [...this.ruins.values()] : [...this.places.values()].filter((p) => p.world === this.world);
    const show = all
      .filter((r) => (!this.group || r.group === this.group || (this.group === FOUND && (r as { found?: boolean }).found)) && (!q || r.name.includes(q)))
      .sort((a, b) => (this.byPeople && this.world !== 'nature' && this.world !== 'ruins' ? b.pop - a.pop : a.km - b.km));
    const box = $('town-list');
    const want = show.map((r) => r.row);
    if (want.length !== box.children.length || want.some((r, i) => box.children[i] !== r)) {
      const top = box.scrollTop;
      const held = document.activeElement;
      // Only what is new or has moved is touched: laying out hundreds of rows anew held phones up for 0.1 s
      let at = box.firstElementChild;
      const keep = new Set<Element>(want);
      for (const r of want) {
        while (at && !keep.has(at)) {
          const gone = at;
          at = at.nextElementSibling;
          gone.remove();
        }
        if (at === r) at = at.nextElementSibling;
        else box.insertBefore(r, at);
      }
      while (at) {
        const gone = at;
        at = at.nextElementSibling;
        gone.remove();
      }
      if (top) box.scrollTop = top;
      if (held instanceof HTMLElement && box.contains(held)) held.focus({ preventScroll: true });
    }
    $('town-order').hidden = this.world === 'nature' || this.world === 'ruins';
    $('town-note').textContent = this.exploring && this.world === 'earth'
      ? `${show.length}か所 ・ 世界の都市を調べています…`
      : this.world === 'ruins' ? `${show.length}か所 ・ 発見 ${this.host.engine.found_count()}`
      : show.length ? `${show.length}か所` : '条件に合う場所がありません';
  }

  /** Bring buttons, hints and the banner in line with the engine. */
  sync() {
    const { engine } = this.host;
    const mode = engine.mode_id();
    const was = this.travelling;
    this.travelling = mode === MODE.voyage || mode === MODE.hop;
    for (const f of this.refresh) f();
    const label = engine.travel_label();
    const now = performance.now();
    if (this.travelling) {
      $('banner-text').textContent = label;
      this.bannerUntil = Infinity;
    } else if (was) {
      const done = $('banner-text').textContent!.match(/^(.*)へ/);
      const arrived = engine.travel_arrived();
      $('banner-text').textContent = arrived && done ? `${done[1]}に着きました` : '移動を止めました';
      if (arrived) this.host.sound.cue('arrive');
      this.bannerUntil = now + 4000;
    }
    const news = engine.take_find();
    if (news) {
      const [name, story] = news.split('|');
      this.find = `遺跡を発見(${engine.found_count()}か所目) ${name} — ${story}`;
      this.findUntil = now + 9000;
      this.host.sound.cue('arrive');
      try {
        localStorage.setItem(RUINS_KEY, engine.found_ruins());
      } catch { /* only for this visit then */ }
    }
    const notice = this.travelling ? '' : engine.notice() || (now < this.findUntil ? this.find : '');
    if (notice) {
      $('banner-text').textContent = notice;
      this.bannerUntil = now + 300;
    }
    $('banner').hidden = now > this.bannerUntil;
    $('banner-stop').hidden = !this.travelling;
    const ride = mode === MODE.walk ? engine.ride_label() : '';
    $('ride').hidden = !ride;
    if (ride) $('ride-text').textContent = ride;
    if (this.open === 'lift' && !engine.lift_floors()) this.show(null);
    const rover = mode === MODE.buggy && engine.on_moon();
    const key = `${mode}${engine.on_moon()}`;
    if (key === this.lastMode) return;
    this.lastMode = key;
    document.body.dataset.mode = String(mode);
    const known = HINT[mode] ? mode : MODE.fly;
    $('hint').textContent = this.travelling ? '' : rover ? '月面探査車  W 走る ・ S ブレーキと後退 ・ A/D ハンドル ・ Shift ターボ ・ Space ドリフト'
      : mode === MODE.walk && engine.on_moon() ? 'WASD 歩く ・ Shift 走る ・ Space ジャンプ(月では高く跳べます)' : HINT[known];
    $('help').replaceChildren(...(this.host.touch ? TOUCH_HELP : HELP)[known].flatMap(([k, v]) => [el('dt', '', k), el('dd', '', v)]));
    const names: Record<string, string[]> = {
      [MODE.fly]: ['上昇', '下降', '加速'], [MODE.plane]: ['推力 +', '推力 −', '全開'],
      [MODE.buggy]: ['ドリフト', 'ブレーキ', 'ターボ'], [MODE.walk]: ['ジャンプ', '', '走る'],
      [MODE.ship]: ['止まる', '', 'ターボ'], [MODE.sub]: ['浮上', '潜航', '全速'], [MODE.space]: ['上昇', '下降', 'ブースト'],
    };
    const [up, down, boost] = names[known];
    $('act-up').textContent = up;
    $('act-down').textContent = down;
    $('act-boost').textContent = boost;
    $('act-speed').textContent = known === MODE.fly ? '速さ 2倍' : '止まる';
  }
}
