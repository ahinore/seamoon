// All the sound of the page: effects and music, both computed on the spot. Starts with the first click or key press.
import { Ambience } from './ambience';
import { LiveBank, Mixer } from './mixer';
import { Music } from './music';
import { readScene } from './state';
import type { Scene } from './state';

interface Source { listen(): ArrayLike<number>; gait(): ArrayLike<number> }

const KEY = 'seamoon.sound';
/** Steps of the menu: none, quiet, normal, loud. */
const STEPS = [0, 0.4, 0.75, 1.25];

export class Sound {
  private mixer: Mixer | null = null;
  private ctx: AudioContext | null = null;
  private ambience!: Ambience;
  private music!: Music;
  private scene: Scene | null = null;
  private heard = 0;
  private tidied = 0;
  private duck = 1;
  effects = 2;
  tunes = 2;
  muted = false;

  constructor(private readonly source: Source, private readonly small: boolean) {
    try {
      const [e, m, off] = JSON.parse(localStorage.getItem(KEY) ?? '[]');
      if (e in STEPS) this.effects = e;
      if (m in STEPS) this.tunes = m;
      this.muted = off === 1;
    } catch { /* as it comes */ }
    // Browsers let nothing sound before the visitor has done something
    const wake = () => {
      if (!this.muted) this.start();
      if (this.ctx?.state === 'running') for (const e of WAKE) window.removeEventListener(e, wake, true);
    };
    for (const e of WAKE) window.addEventListener(e, wake, true);
    document.addEventListener('visibilitychange', () => { void (document.hidden || this.muted ? this.ctx?.suspend() : this.ctx?.resume()); });
  }

  private start() {
    if (!this.ctx) {
      try {
        this.ctx = new AudioContext({ latencyHint: 'balanced' });
        this.mixer = new Mixer(this.ctx, new LiveBank(this.ctx, this.small ? 24000 : 32000), this.small);
        this.ambience = new Ambience(this.mixer);
        this.music = new Music(this.mixer);
        this.mixer.bank.keep(['tick', 'open', 'thud', 'servo', 'hiss', 'slide', 'splash', 'bell72', 'bell80', 'chime', 'clack', 'gong', ...['stone', 'grass', 'floor'].flatMap((k) => [0, 1, 2, 3].map((i) => `step_${k}${i}`))]);
        this.apply();
      } catch (err) {
        console.warn('No sound:', err);
        this.mixer = null;
      }
    }
    if (this.ctx && this.ctx.state !== 'running') void this.ctx.resume();
  }

  /** Every frame. Whatever goes wrong in here, the flight goes on. */
  update(now: number) {
    try {
      this.play(now);
    } catch (err) {
      console.warn('No sound:', err);
      void this.ctx?.suspend();
      this.mixer = null;
    }
  }

  private play(now: number) {
    const m = this.mixer;
    if (!m || this.ctx!.state !== 'running') return;
    if (now - this.heard > 100) {
      this.heard = now;
      m.prepare();
      this.scene = readScene(this.source.listen());
      this.ambience.update(this.scene);
      // The music makes room for engines
      const d = 1 - 0.40 * this.ambience.busy;
      if (Math.abs(d - this.duck) > 0.03) { this.duck = d; m.music.gain.setTargetAtTime(d, m.ctx.currentTime, 1.2); }
      if (now - this.tidied > 20_000) { this.tidied = now; m.bank.tidy(m.ctx.currentTime); }
    }
    this.ambience.frame(this.source.gait());
    this.music.update(this.scene, STEPS[this.tunes] > 0);
  }

  private apply() {
    this.mixer?.levels(STEPS[this.effects], STEPS[this.tunes] * 0.8);
    try {
      localStorage.setItem(KEY, JSON.stringify([this.effects, this.tunes, this.muted ? 1 : 0]));
    } catch { /* only for this visit then */ }
  }

  setEffects(i: number) { this.effects = i; this.unmute(); }
  setTunes(i: number) { this.tunes = i; this.unmute(); }
  private unmute() { this.muted = false; this.start(); this.apply(); }

  toggle() {
    this.muted = !this.muted;
    if (this.muted) void this.ctx?.suspend();
    else this.start();
    this.apply();
  }

  /** Something on the page was touched, opened or reached. */
  cue(what: 'tick' | 'open' | 'arrive') {
    const m = this.mixer;
    if (!m || this.muted) return;
    if (what === 'arrive') [72, 80, 80].forEach((r, i) => m.hit('bell' + r, { at: m.ctx.currentTime + i * 0.16, rate: 2 ** (([72, 79, 84][i] - r) / 12), gain: 0.10, send: 0.4, to: m.page }));
    else m.hit(what, { gain: what === 'tick' ? 0.10 : 0.09, to: m.page });
  }
}

const WAKE = ['pointerup', 'touchend', 'keydown', 'click'];
