// Where samples become sound: a bank that computes them when first wanted, buses, endless loops and single hits.

export interface Bank { get(name: string): AudioBuffer | null; tidy(now: number): void; keep(names: string[]): void }

/** Sounds made by the worker on demand, and forgotten again when long unused. */
export class LiveBank implements Bank {
  private readonly have = new Map<string, { buf: AudioBuffer; used: number }>();
  private readonly asked = new Set<string>();
  private readonly kept = new Set<string>();
  private readonly ask: (name: string) => void;

  constructor(private readonly ctx: BaseAudioContext, rate: number) {
    const take = (m: { name: string; rate: number; ch: Float32Array<ArrayBuffer>[] }) => {
      if (!m.ch.length) return;
      const buf = ctx.createBuffer(m.ch.length, m.ch[0].length, m.rate);
      m.ch.forEach((c, i) => buf.copyToChannel(c, i));
      this.have.set(m.name, { buf, used: ctx.currentTime });
      this.asked.delete(m.name);
    };
    const w = new Worker(new URL('./bankWorker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (e) => take(e.data);
    w.onerror = (e) => console.warn('No sound:', e.message);
    w.postMessage(rate);
    this.ask = (n) => w.postMessage(n);
  }

  get(name: string) {
    const h = this.have.get(name);
    if (h) {
      h.used = this.ctx.currentTime;
      return h.buf;
    }
    if (!this.asked.has(name)) {
      this.asked.add(name);
      this.ask(name);
    }
    return null;
  }

  /** Sounds that have to be there the moment they are called for. */
  keep(names: string[]) {
    for (const n of names) {
      this.kept.add(n);
      this.get(n);
    }
  }

  tidy(now: number) {
    for (const [k, h] of this.have) if (!this.kept.has(k) && now - h.used > 150) this.have.delete(k);
  }
}

export interface Hit { gain?: number; rate?: number; pan?: number; at?: number; cut?: number; send?: number; to?: AudioNode; len?: number; attack?: number; release?: number }

export class Mixer {
  readonly music: GainNode;
  /** Outdoors: dulled by walls and water, gone where there is no air. */
  readonly outside: GainNode;
  /** In here with the player: engines, steps, rooms. */
  readonly inside: GainNode;
  readonly page: GainNode;
  readonly echo: GainNode;
  readonly out: AudioNode;
  private readonly wall: BiquadFilterNode;
  private readonly air: GainNode;
  private readonly musicLevel: GainNode;
  private readonly effects: GainNode;
  private readonly hall: ConvolverNode;
  private readonly musicHall: GainNode;
  private hallAt = false;

  constructor(readonly ctx: BaseAudioContext, readonly bank: Bank, readonly small: boolean) {
    const g = (v: number, to?: AudioNode) => { const n = ctx.createGain(); n.gain.value = v; if (to) n.connect(to); return n; };
    const stop = ctx.createDynamicsCompressor();
    stop.threshold.value = -7; stop.knee.value = 8; stop.ratio.value = 8; stop.attack.value = 0.004; stop.release.value = 0.22;
    stop.connect(ctx.destination);
    this.out = stop;
    const all = g(2, stop);
    this.effects = g(1, all);
    this.musicLevel = g(1, all);
    this.music = g(1, this.musicLevel);
    this.page = g(1, all);
    this.inside = g(1, this.effects);
    this.air = g(1, this.effects);
    this.wall = ctx.createBiquadFilter();
    this.wall.type = 'lowpass';
    this.wall.frequency.value = 18000;
    this.wall.Q.value = 0.4;
    this.wall.connect(this.air);
    this.outside = g(1, this.wall);
    this.hall = ctx.createConvolver();
    this.hall.normalize = false;
    this.echo = g(1, this.hall);
    this.musicHall = g(1, this.hall);
    this.hall.connect(this.musicLevel);
  }

  /** Reverberation goes with the music, or with the effects while there is none. */
  prepare() {
    if (this.hallAt) return;
    const b = this.bank.get('hall');
    if (!b) return;
    // The convolver takes nothing but the rate of the device
    const { ctx } = this, k = ctx.sampleRate / b.sampleRate, own = ctx.createBuffer(b.numberOfChannels, Math.floor(b.length * k), ctx.sampleRate);
    for (let c = 0; c < b.numberOfChannels; c++) {
      const from = b.getChannelData(c), to = own.getChannelData(c);
      for (let i = 0; i < to.length; i++) {
        const x = i / k, j = Math.floor(x);
        to[i] = (from[j] + ((from[j + 1] ?? 0) - from[j]) * (x - j)) / k;
      }
    }
    this.hall.buffer = own;
    this.hallAt = true;
  }

  levels(effects: number, music: number) {
    const t = this.ctx.currentTime;
    this.effects.gain.setTargetAtTime(effects, t, 0.15);
    this.page.gain.setTargetAtTime(effects, t, 0.15);
    this.musicLevel.gain.setTargetAtTime(music, t, 0.4);
  }

  /** `cut`: what gets through walls and water (Hz); `air`: how much air there is, 0..1. */
  surround(cut: number, air: number) {
    const t = this.ctx.currentTime;
    this.wall.frequency.setTargetAtTime(cut, t, 0.18);
    this.air.gain.setTargetAtTime(air, t, 0.25);
  }

  get musicEcho(): AudioNode { return this.musicHall; }

  hit(name: string, h: Hit = {}): boolean {
    const buf = this.bank.get(name), gain = h.gain ?? 1;
    if (!buf || gain < 0.0005) return false;
    const { ctx } = this, at = Math.max(ctx.currentTime, h.at ?? 0);
    const src = ctx.createBufferSource(), amp = ctx.createGain();
    src.buffer = buf;
    src.playbackRate.value = h.rate ?? 1;
    let end: AudioNode = src;
    if (h.cut && h.cut < 15000) {
      const f = ctx.createBiquadFilter();
      f.type = 'lowpass'; f.frequency.value = h.cut; f.Q.value = 0.3;
      end = end.connect(f);
    }
    if (h.attack) { amp.gain.setValueAtTime(0, at); amp.gain.linearRampToValueAtTime(gain, at + h.attack); } else amp.gain.setValueAtTime(gain, at);
    end = end.connect(amp);
    if (h.pan) {
      const p = ctx.createStereoPanner();
      p.pan.value = Math.max(-0.9, Math.min(0.9, h.pan));
      end = end.connect(p);
    }
    end.connect(h.to ?? this.outside);
    if (h.send) {
      const s = ctx.createGain();
      s.gain.value = h.send;
      end.connect(s).connect(h.to === this.music ? this.musicHall : this.echo);
    }
    if (h.len) {
      // Sustained notes go round and round until let go
      const rel = h.release ?? 0.3;
      if (h.len > buf.duration / (h.rate ?? 1) - rel) { src.loop = true; }
      amp.gain.setValueAtTime(gain, at + Math.max(h.len, h.attack ?? 0));
      amp.gain.setTargetAtTime(0, at + Math.max(h.len, h.attack ?? 0), rel / 3);
      src.start(at, src.loop ? Math.random() * buf.duration : 0);
      src.stop(at + h.len + rel * 2.2);
    } else src.start(at);
    src.onended = () => { end.disconnect(); amp.disconnect(); };
    return true;
  }
}

/** An endless sound that takes nothing while it is silent. */
export class Loop {
  private src: AudioBufferSourceNode | null = null;
  private amp!: GainNode;
  private tone!: BiquadFilterNode;
  private side!: StereoPannerNode;
  private quietSince = 0;
  private last = [-1, -1, -1, -9];

  constructor(private readonly m: Mixer, private readonly name: string, private readonly to: AudioNode, private readonly send = 0) {}

  set(gain: number, o: { rate?: number; cut?: number; pan?: number; ease?: number } = {}) {
    const { ctx } = this.m, t = ctx.currentTime, on = gain > 0.0012;
    if (!this.src) {
      if (!on) return;
      const buf = this.m.bank.get(this.name);
      if (!buf) return;
      this.src = ctx.createBufferSource();
      this.src.buffer = buf;
      this.src.loop = true;
      this.amp = ctx.createGain();
      this.amp.gain.value = 0;
      this.tone = ctx.createBiquadFilter();
      this.tone.type = 'lowpass';
      this.tone.Q.value = 0.3;
      this.tone.frequency.value = o.cut ?? 16000;
      this.side = ctx.createStereoPanner();
      this.src.playbackRate.value = o.rate ?? 1;
      this.src.connect(this.tone).connect(this.amp).connect(this.side).connect(this.to);
      if (this.send) { const s = ctx.createGain(); s.gain.value = this.send; this.side.connect(s).connect(this.m.echo); }
      this.src.start(t, Math.random() * buf.duration);
      this.last = [0, o.rate ?? 1, o.cut ?? 16000, 0];
      this.quietSince = 0;
    }
    this.m.bank.get(this.name);
    const e = o.ease ?? 0.25;
    const put = (i: number, p: AudioParam, v: number | undefined, tau: number) => {
      if (v === undefined || Math.abs(v - this.last[i]) <= Math.abs(this.last[i]) * 0.004) return;
      this.last[i] = v;
      p.setTargetAtTime(v, t, tau);
    };
    put(0, this.amp.gain, on ? gain : 0, e);
    put(1, this.src.playbackRate, o.rate, Math.min(e, 0.08));
    put(2, this.tone.frequency, o.cut, 0.1);
    put(3, this.side.pan, o.pan === undefined ? undefined : Math.max(-0.85, Math.min(0.85, o.pan)), 0.15);
    if (on) this.quietSince = 0;
    else if (!this.quietSince) this.quietSince = t;
    else if (t - this.quietSince > 2) this.stop();
  }

  stop() {
    this.src?.stop();
    this.src?.disconnect();
    this.side?.disconnect();
    this.src = null;
  }
}
