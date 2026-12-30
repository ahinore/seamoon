// The calls of WebGL2 that the simulator's renderer makes, carried out with WebGPU.
// The renderer in Rust stays as it is and does not know which of the two it talks to. Only what it uses is here.
// Pictures are kept as WebGL keeps them, first row at the bottom: drawing into a texture turns y over (FLIP in the shaders).

import { BUFFERS, FEATURE, Forest, ForestTools, SOFT } from './forest';
import { EARLY, type Recipe } from './early';
import { translate, type Program as Shaders, type Uniform } from './translate';

/* eslint-disable @typescript-eslint/no-explicit-any */
type Any = any;

const FORMATS: Record<number, [string, number]> = {
  0x8058: ['rgba8unorm', 4], 0x881a: ['rgba16float', 8], 0x8814: ['rgba32float', 16], 0x8c3a: ['rg11b10ufloat', 4], 0x8229: ['r8unorm', 1], 0x822b: ['rg8unorm', 2], 0x822e: ['r32float', 4],
  0x8cac: ['depth32float', 4], 0x81a5: ['depth16unorm', 2], 0x81a6: ['depth24plus', 4],
};
const COMPARE: Record<number, string> = { 0x200: 'never', 0x201: 'less', 0x202: 'equal', 0x203: 'less-equal', 0x204: 'greater', 0x205: 'not-equal', 0x206: 'greater-equal', 0x207: 'always' };
const FACTOR: Record<number, string> = { 0: 'zero', 1: 'one', 0x302: 'src-alpha', 0x303: 'one-minus-src-alpha', 0x304: 'dst-alpha', 0x305: 'one-minus-dst-alpha', 0x300: 'src', 0x301: 'one-minus-src', 0x306: 'dst', 0x307: 'one-minus-dst' };
const DIM: Record<string, string> = { sampler2D: '2d', sampler3D: '3d', sampler2DArray: '2d-array', sampler2DArrayShadow: '2d-array' };
const ARRAY = 0x8892, ELEMENTS = 0x8893, UNIFORMS = 0x8a11;
const USAGE: Record<number, number> = { [ARRAY]: 0x20, [ELEMENTS]: 0x10, [UNIFORMS]: 0x40 };
const RING = 1 << 21;

let ids = 1;

class Buf { id = ids++; gpu: Any = null; room = 0; size = 0; target = 0; used = -1 }
class Tex {
  id = ids++; gpu: Any = null; format = ''; bytes = 0; w = 0; h = 0; d = 1; levels = 1; target = 0x0de1;
  min = 0x2702; mag = 0x2601; s = 0x2901; t = 0x2901; r = 0x2901; compare = 0; aniso = 1;
  used = -1; whole: Any = null; parts = new Map<number, Any>(); sampler: Any = null;
  part(level: number, layer: number) {
    const k = level * 4096 + layer;
    let v = this.parts.get(k);
    if (!v) this.parts.set(k, (v = this.gpu.createView({ dimension: '2d', baseMipLevel: level, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 })));
    return v;
  }
}
interface Face { tex: Tex; level: number; layer: number }
class Frame { id = ids++; colors: (Face | null)[] = []; depth: Face | null = null; draw: number[] = [0x8ce0]; key = '' }
interface Attribute { on: boolean; buf: Buf | null; size: number; type: number; norm: boolean; stride: number; at: number; every: number }
interface Feed { key: string; layouts: Any[]; from: { buf: Buf | null; at: number; value: number }[] }
class Vao { id = ids++; list: Attribute[] = []; index: Buf | null = null; feeds = new Map<number, Feed>() }
class Prog {
  id = ids++; src: string[] = []; made!: Made; sh!: Shaders; data!: ArrayBuffer; f!: Float32Array; i!: Int32Array; bytes!: Uint8Array; units: Int32Array = new Int32Array(0);
  dirty = true; at = 0; slots: number[] = [];
  group0: Any = null; group0Key = -1; group1: Any = null; seen = -1; kinds = ''; groups = new Map<string, Any>();
}
/** What comes of a pair of shaders: kept for the next context on the same card. `null` in `pipes` is still being compiled. */
/** `?pipes=tell` lists what was compiled late, for `early.ts`. */
const TELL = new URLSearchParams(location.search).get('pipes') === 'tell';
/** What a program is called there: its textures, what it takes from every corner and its uniforms. */
const names = new WeakMap<Shaders, string>();
function nameOf(sh: Shaders): string {
  let n = names.get(sh);
  if (n === undefined) {
    const all = [sh.samplers.map((s) => s.name).join(), ...sh.vs.matchAll(/\ba_\w+(?=:)/g), ...[...(sh.vs + sh.fs).matchAll(/\bu[A-Z]\w*_(?=\s*:)/g)].map(String)].map(String);
    // Shortened to a number (FNV-1a)
    let h = 0x811c9dc5;
    for (const c of [...new Set(all)].join(' ')) h = Math.imul(h ^ c.charCodeAt(0), 0x01000193) >>> 0;
    names.set(sh, (n = h.toString(36)));
  }
  return n;
}
interface Made { sh: Shaders; vs: Any; fs: Any; blockLayout: Any; texLayouts: Map<string, Any>; pipes: Map<string, Any> }
class Store { made = new Map<string, Made>(); waiting = new Set<Promise<unknown>>(); forest: ForestTools | null = null }
interface Loc { p: Prog; u: Uniform | null; sampler: number; at: number }

const half = (() => {
  const f = new Float32Array(1), u = new Uint32Array(f.buffer);
  return (v: number) => {
    f[0] = v;
    const x = u[0], s = (x >>> 16) & 0x8000, e = ((x >>> 23) & 255) - 112, m = x & 0x7fffff;
    if (e >= 31) return s | 0x7bff;
    if (e <= 0) return e < -10 ? s : s | (((m | 0x800000) >> (14 - e)) + (((m | 0x800000) >> (13 - e)) & 1));
    return Math.min(s | 0x7bff, (s | (e << 10) | (m >> 13)) + ((m >> 12) & 1));
  };
})();

const ZERO = [0, 0, 0, 1];
const NOTHING: Any = { size: 0, destroy() {}, createView: () => NOTHING };

export class GpuGl {
  readonly isGpu = true;
  canvas: HTMLCanvasElement; device: Any; ctx: Any; screenFormat: string;
  private enc: Any = null; private pass: Any = null; private serial = 0;
  private units: (Tex | null)[][] = Array.from({ length: 36 }, () => [null, null, null]);
  private unit = 0; private epoch = 0;
  private frame: Frame | null = null; private vao: Vao = new Vao(); private prog: Prog | null = null;
  private arrayBuf: Buf | null = null; private uniformBuf: Buf | null = null; private blocks: (Buf | null)[] = [null, null, null, null];
  private renderbuffer: Tex | null = null;
  private view = [0, 0, 1, 1];
  private caps = { cull: false, depth: false, blend: false, offset: false };
  private depthWrite = true; private depthFunc_ = 0x201; private cull = 0x405; private bias = [0, 0]; private mask = 15; private blend = [1, 0];
  private clearTo = { color: [0, 0, 0, 0], depth: 1 }; private toClear = 0;
  private state = ''; private stateDirty = true; private align = 4;
  private ring: Any; private ringData = new ArrayBuffer(RING); private ringBytes = new Uint8Array(this.ringData); private ringAt = 0;
  private constants = new Map<number, number[]>(); private constantAt = new Map<number[], number>();
  private pool = new Map<string, Any[]>(); private retired: [string, Any][] = []; private trash: Any[] = [];
  private samplers = new Map<string, Any>(); private dummies = new Map<string, Any>(); private shapes: Record<string, Any> = {};
  private last: { pipe: Any; g0: Any; g0At: number; g1: Any; index: Any; type: string; vbs: Any[]; ats: number[]; view: number[] } = { pipe: null, g0: null, g0At: -1, g1: null, index: null, type: '', vbs: [], ats: [], view: [0, 0, 0, 0] };
  private screen: Any = null;
  /** Bytes of textures and buffers, and counts for the last submission. */
  stats = { textures: 0, buffers: 0, pipelines: 0, draws: 0, passes: 0, submits: 0 };
  clock: Any = null;
  private compiler: Any;

  /** Takes over the canvas. */
  open(ctx: Any) { this.ctx = ctx; ctx.configure({ device: this.device, format: this.screenFormat, alphaMode: 'opaque' }); }


  /** A rehearsal draws nothing and takes no memory on the card: it only finds out which pipelines will be wanted. */
  constructor(canvas: HTMLCanvasElement, device: Any, readonly store: Store, readonly rehearsal: boolean) {
    this.canvas = canvas;
    this.device = rehearsal ? { createTexture: () => NOTHING, createBuffer: () => NOTHING } : device;
    this.compiler = device;
    this.screenFormat = (navigator as Any).gpu.getPreferredCanvasFormat();
    this.ring = this.device.createBuffer({ size: RING, usage: 0x8 | 0x40 | 0x20 });
    for (const [k, format, sampleType] of [['f', 'rgba8unorm', 'float'], ['u', 'rgba8unorm', 'unfilterable-float'], ['d', 'depth32float', 'depth']]) this.shapes[k] = { format, sampleType };
  }

  // ---- Frames ----

  private encoder() {
    if (this.rehearsal) return null;
    if (!this.enc) { this.enc = this.device.createCommandEncoder(); queueMicrotask(() => this.submit()); }
    return this.enc;
  }

  /** Hands everything so far to the card. Comes by itself at the end of the running task. */
  submit() {
    if (this.rehearsal) { this.serial++; this.ringAt = 0; this.toClear = 0; return; }
    this.settle();
    this.endPass();
    if (!this.enc) return;
    if (this.ringAt) this.device.queue.writeBuffer(this.ring, 0, this.ringData, 0, (this.ringAt + 3) & ~3);
    this.clock?.close(this.enc);
    this.device.queue.submit([this.enc.finish()]);
    this.clock?.read();
    this.enc = null; this.serial++; this.ringAt = 0; this.constantAt.clear(); this.screen = null; this.stats.submits++;
    for (const [k, b] of this.retired) { let l = this.pool.get(k); if (!l) this.pool.set(k, (l = [])); if (l.length < 24) l.push(b); else { this.stats.buffers -= b.size; b.destroy(); } }
    this.retired = [];
    for (const x of this.trash) x.destroy();
    this.trash = [];
  }

  private endPass() {
    if (!this.pass) return;
    this.pass.end();
    this.pass = null;
  }

  /** A `clear` nobody has drawn after still has to happen. */
  private settle() { if (this.toClear) { this.begin(); this.endPass(); } }

  private begin() {
    if (this.pass || this.rehearsal) return;
    const enc = this.encoder(), f = this.frame, clear = this.toClear;
    this.toClear = 0;
    const [r, g, b, a] = this.clearTo.color;
    const color = (view: Any) => ({ view, loadOp: clear & 1 ? 'clear' : 'load', storeOp: 'store', clearValue: { r, g, b, a } });
    const d: Any = { colorAttachments: [] };
    if (!f) {
      this.screen ??= this.ctx.getCurrentTexture().createView();
      d.colorAttachments.push(color(this.screen));
    } else {
      f.draw.forEach((n, i) => { const c = n ? f.colors[i] : null; if (c) { c.tex.used = this.serial; d.colorAttachments.push(color(c.tex.part(c.level, c.layer))); } else if (n) d.colorAttachments.push(null); });
      if (f.depth) {
        f.depth.tex.used = this.serial;
        d.depthStencilAttachment = { view: f.depth.tex.part(f.depth.level, f.depth.layer), depthLoadOp: clear & 2 ? 'clear' : 'load', depthStoreOp: 'store', depthClearValue: this.clearTo.depth };
      }
    }
    if (this.clock) d.timestampWrites = this.clock.stamp(this.prog);
    this.pass = enc.beginRenderPass(d);
    this.stats.passes++;
    this.last = { pipe: null, g0: null, g0At: -1, g1: null, index: null, type: '', vbs: [], ats: [], view: [0, 0, 0, 0] };
  }

  // ---- Things that are made and thrown away ----

  createBuffer() { return new Buf(); }
  createTexture() { return new Tex(); }
  createRenderbuffer() { return new Tex(); }
  createFramebuffer() { return new Frame(); }
  createVertexArray() { return new Vao(); }
  createProgram() { return new Prog(); }
  createShader() { return { src: '' }; }
  shaderSource(s: Any, src: string) { s.src = src; }
  compileShader() {}
  getShaderParameter() { return true; }
  getProgramParameter() { return true; }
  getShaderInfoLog() { return ''; }
  getProgramInfoLog() { return ''; }
  /** Starts timing the passes on the card; `split` gives every program a pass of its own. */
  measure(split: boolean) { this.clock = new Clock(this.device); this.clock.split = split; return this.clock; }
  deleteShader() {}
  deleteProgram() {}
  deleteVertexArray() {}
  deleteFramebuffer() {}
  attachShader(p: Prog, s: Any) { p.src.push(s.src); }
  getError() { return 0; }
  checkFramebufferStatus() { return 0x8cd5; }
  readBuffer() {}
  pixelStorei(what: number, v: number) { if (what === 0x0cf5) this.align = v; }

  deleteBuffer(b: Buf | null) { if (b?.gpu) { this.stats.buffers -= b.gpu.size; this.trash.push(b.gpu); b.gpu = null; this.encoder(); } }
  deleteTexture(t: Tex | null) { if (t?.gpu) { this.stats.textures -= this.weigh(t); this.trash.push(t.gpu); t.gpu = null; this.epoch++; this.encoder(); } }
  deleteRenderbuffer(t: Tex | null) { this.deleteTexture(t); }

  getExtension(name: string) {
    if (name === 'EXT_clip_control') return { LOWER_LEFT_EXT: 0x8ca1, ZERO_TO_ONE_EXT: 0x935f, clipControlEXT() {} };
    return /color_buffer|float_linear|anisotropic/.test(name) ? {} : null;
  }

  // ---- Buffers ----

  bindBuffer(target: number, b: Buf | null) {
    if (target === ARRAY) this.arrayBuf = b;
    else if (target === ELEMENTS) this.vao.index = b;
    else this.uniformBuf = b;
    if (b && !b.target) b.target = target;
  }
  bindBufferBase(_: number, at: number, b: Buf) { this.blocks[at] = b; b.target = UNIFORMS; this.uniformBuf = b; }
  private bound(target: number) { return target === ARRAY ? this.arrayBuf : target === ELEMENTS ? this.vao.index : this.uniformBuf; }

  private write(b: Buf, at: number, data: ArrayBufferView) {
    const n = data.byteLength;
    if (!n || this.rehearsal) return;
    if (n > 65536) this.hand((n + 3) & ~3, (m) => m.set(new Uint8Array(data.buffer, data.byteOffset, n)), (enc, from) => enc.copyBufferToBuffer(from, 0, b.gpu, at, (n + 3) & ~3));
    else if (n % 4 === 0) this.device.queue.writeBuffer(b.gpu, at, data.buffer, data.byteOffset, n);
    else { const c = new Uint8Array((n + 3) & ~3); c.set(new Uint8Array(data.buffer, data.byteOffset, n)); this.device.queue.writeBuffer(b.gpu, at, c); }
  }

  /** Uploads through a buffer of its own: `writeBuffer` and `writeTexture` wait for room when frames pile up. */
  private hand(size: number, fill: (m: Uint8Array) => void, copy: (enc: Any, from: Any) => void) {
    const from = this.device.createBuffer({ size, usage: 0x4, mappedAtCreation: true }), enc = this.device.createCommandEncoder();
    fill(new Uint8Array(from.getMappedRange()));
    from.unmap();
    copy(enc, from);
    this.device.queue.submit([enc.finish()]);
    from.destroy();
  }
  bufferData(target: number, data: ArrayBufferView | number, usage: number) {
    const b = this.bound(target)!, need = Math.max(16, ((typeof data === 'number' ? data : data.byteLength) + 3) & ~3);
    // What is refilled again and again gets round sizes, so that it can be handed on
    const fixed = usage === 0x88e4, room = fixed ? need : 2 ** Math.ceil(Math.log2(need));
    if (!b.gpu || b.room !== room || b.used === this.serial) {
      if (b.gpu) { if (b.used === this.serial || !fixed) this.retired.push([b.target + ':' + b.room, b.gpu]); else { this.stats.buffers -= b.gpu.size; this.trash.push(b.gpu); } this.encoder(); }
      b.gpu = this.pool.get(b.target + ':' + room)?.pop();
      if (!b.gpu) { b.gpu = this.device.createBuffer({ size: room, usage: 0x8 | USAGE[b.target] }); this.stats.buffers += room; }
      b.room = room; b.id = ids++; b.used = -1;
    }
    b.size = typeof data === 'number' ? data : data.byteLength;
    if (typeof data !== 'number') this.write(b, 0, data);
  }
  bufferSubData(target: number, at: number, data: ArrayBufferView) {
    const b = this.bound(target)!;
    if (b.used === this.serial) {
      if (at === 0 && data.byteLength + 3 >= b.size) { this.bufferData(target, data, 0x88e8); return; }
      this.submit();
    }
    this.write(b, at, data);
  }

  // ---- Textures ----

  private slot(target: number) { return target === 0x0de1 ? 0 : target === 0x806f ? 1 : 2; }
  private tex(target: number) { return this.units[this.unit][this.slot(target)]!; }
  activeTexture(u: number) { this.unit = u - 0x84c0; }
  bindTexture(target: number, t: Tex | null) {
    const u = this.units[this.unit], s = this.slot(target);
    if (t) t.target = target;
    if (u[s] !== t) { u[s] = t; this.epoch++; }
  }
  texParameteri(target: number, what: number, v: number) { this.param(this.tex(target), what, v); }
  texParameterf(target: number, what: number, v: number) { this.param(this.tex(target), what, v); }
  private param(t: Tex, what: number, v: number) {
    if (what === 0x2801) t.min = v; else if (what === 0x2800) t.mag = v; else if (what === 0x2802) t.s = v; else if (what === 0x2803) t.t = v; else if (what === 0x8072) t.r = v;
    else if (what === 0x884c) t.compare ||= 0x203; else if (what === 0x884d) t.compare = v; else if (what === 0x84fe) t.aniso = v;
    t.sampler = null; this.epoch++;
  }

  private weigh(t: Tex) { return t.w * t.h * t.d * t.bytes * (t.levels > 1 ? 4 / 3 : 1); }
  private make(t: Tex, internal: number, w: number, h: number, d: number, levels: number) {
    const f = FORMATS[internal];
    if (!f) throw new Error('texture format 0x' + internal.toString(16));
    if (t.gpu) { this.stats.textures -= this.weigh(t); this.trash.push(t.gpu); this.encoder(); }
    [t.format, t.bytes] = f;
    t.w = w; t.h = h; t.d = d; t.levels = levels;
    this.alloc(t);
  }
  private alloc(t: Tex) {
    t.gpu = this.device.createTexture({ size: [t.w, t.h, t.d], mipLevelCount: t.levels, dimension: t.target === 0x806f ? '3d' : '2d', format: t.format, usage: 0x1 | 0x2 | 0x4 | 0x10 });
    this.stats.textures += this.weigh(t);
    t.whole = null; t.parts.clear(); t.id = ids++; t.used = -1; this.epoch++;
  }

  texStorage2D(target: number, levels: number, internal: number, w: number, h: number) { this.make(this.tex(target), internal, w, h, 1, levels); }
  texStorage3D(target: number, levels: number, internal: number, w: number, h: number, d: number) { this.make(this.tex(target), internal, w, h, d, levels); }
  texImage2D(target: number, _level: number, internal: number, a: number, b: number, c: Any, _format?: number, type?: number, data?: ArrayBufferView | null) {
    const t = this.tex(target);
    if (typeof c === 'object') {
      this.make(t, internal, c.width, c.height, 1, 1);
      if (this.rehearsal) return;
      this.device.queue.copyExternalImageToTexture({ source: c }, { texture: t.gpu }, [c.width, c.height]);
      return;
    }
    this.make(t, internal, a, b, 1, 1);
    if (data) this.put(t, 0, 0, 0, 0, a, b, 1, data, type!);
  }
  texSubImage2D(target: number, level: number, x: number, y: number, w: number, h: number, _format: number, type: number, data: ArrayBufferView) { this.put(this.tex(target), level, x, y, 0, w, h, 1, data, type); }
  texSubImage3D(target: number, level: number, x: number, y: number, z: number, w: number, h: number, d: number, _format: number, type: number, data: ArrayBufferView) { this.put(this.tex(target), level, x, y, z, w, h, d, data, type); }
  private put(t: Tex, level: number, x: number, y: number, z: number, w: number, h: number, d: number, data: ArrayBufferView, type: number) {
    if (this.rehearsal) return;
    if (t.used === this.serial) this.submit();
    let row = Math.ceil((w * t.bytes) / this.align) * this.align;
    if (t.format === 'rgba16float' && type === 0x1406) { data = Uint16Array.from(data as Float32Array, half); row = w * 8; }
    if (row * h * d > 65536) {
      const wide = Math.ceil(row / 256) * 256, bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
      this.hand(wide * h * d, (m) => { if (wide === row) m.set(bytes.subarray(0, m.length)); else for (let k = 0; k < h * d; k++) m.set(bytes.subarray(k * row, k * row + row), k * wide); },
        (enc, from) => enc.copyBufferToTexture({ buffer: from, bytesPerRow: wide, rowsPerImage: h }, { texture: t.gpu, mipLevel: level, origin: [x, y, z] }, [w, h, d]));
      return;
    }
    this.device.queue.writeTexture({ texture: t.gpu, mipLevel: level, origin: [x, y, z] }, data.buffer, { offset: data.byteOffset, bytesPerRow: row, rowsPerImage: h }, [w, h, d]);
  }

  private mipTools = new Map<string, Any>();
  generateMipmap(target: number) {
    const t = this.tex(target);
    if (this.rehearsal) return;
    this.settle(); this.endPass();
    const enc = this.encoder();
    if (t.levels === 1 && t.target === 0x0de1) {
      // Room for the smaller ones is only made now
      const old = t.gpu;
      t.levels = Math.floor(Math.log2(Math.max(t.w, t.h))) + 1;
      this.alloc(t);
      enc.copyTextureToTexture({ texture: old }, { texture: t.gpu }, [t.w, t.h]);
      this.trash.push(old);
    }
    const deep = t.target === 0x806f, key = t.format + deep;
    let tool = this.mipTools.get(key);
    if (!tool) {
      const module = this.device.createShaderModule({ code: `
@group(0) @binding(0) var t: texture_${deep ? '3d' : '2d'}<f32>; @group(0) @binding(1) var s: sampler;
override Z: f32 = 0.5;
struct V { @builtin(position) p: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat, either) z: f32 };
@vertex fn v(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> V { let c = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); return V(vec4f(c.x * 2.0 - 1.0, 1.0 - c.y * 2.0, 0.0, 1.0), c, f32(n)); }
@fragment fn f(i: V) -> @location(0) vec4f { return textureSampleLevel(t, s, ${deep ? 'vec3f(i.uv, (i.z * 2.0 + 1.0) / f32(textureDimensions(t).z))' : 'i.uv'}, 0.0); }` });
      tool = {
        pipe: this.device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'v' }, fragment: { module, entryPoint: 'f', targets: [{ format: t.format }] } }),
        smp: this.device.createSampler({ minFilter: 'linear', magFilter: 'linear' }),
      };
      this.mipTools.set(key, tool);
    }
    const steps = ((t as Any).steps?.of === t.gpu ? (t as Any).steps : ((t as Any).steps = { of: t.gpu, list: this.mipSteps(t, tool, deep) })).list;
    const stamps = this.clock?.stamp({ label: 'mips' });
    steps.forEach((s: Any, i: number) => {
      const p = enc.beginRenderPass({ colorAttachments: [s.to], ...(stamps && (i === 0 || i === steps.length - 1) ? { timestampWrites: { querySet: stamps.querySet, ...(i === 0 ? { beginningOfPassWriteIndex: stamps.beginningOfPassWriteIndex } : {}), ...(i === steps.length - 1 ? { endOfPassWriteIndex: stamps.endOfPassWriteIndex } : {}) } } : {}) });
      p.setPipeline(tool.pipe); p.setBindGroup(0, s.group); p.draw(3, 1, 0, s.z); p.end();
    });
    t.used = this.serial;
  }
  private mipSteps(t: Tex, tool: Any, deep: boolean) {
    const out: Any[] = [];
    for (let l = 1; l < t.levels; l++) for (let z = 0; z < (deep ? Math.max(1, t.d >> l) : t.d); z++) {
      const from = deep ? t.gpu.createView({ baseMipLevel: l - 1, mipLevelCount: 1 }) : t.part(l - 1, z);
      out.push({
        z, group: this.device.createBindGroup({ layout: tool.pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: from }, { binding: 1, resource: tool.smp }] }),
        to: { view: deep ? t.gpu.createView({ baseMipLevel: l, mipLevelCount: 1 }) : t.part(l, z), ...(deep ? { depthSlice: z } : {}), loadOp: 'clear', storeOp: 'store' },
      });
    }
    return out;
  }

  private samplerOf(t: Tex, plain: boolean) {
    if (plain) return this.sampler('plain', {});
    if (t.sampler) return t.sampler;
    const wrap = (v: number) => (v === 0x2901 ? 'repeat' : v === 0x8370 ? 'mirror-repeat' : 'clamp-to-edge');
    const linear = (v: number) => (v === 0x2601 || v === 0x2701 || v === 0x2703 ? 'linear' : 'nearest'), mips = t.min > 0x2601;
    const d: Any = {
      addressModeU: wrap(t.s), addressModeV: wrap(t.t), addressModeW: wrap(t.r), magFilter: linear(t.mag), minFilter: linear(t.min),
      mipmapFilter: t.min >= 0x2702 ? 'linear' : 'nearest', lodMaxClamp: mips ? 32 : 0,
    };
    if (t.compare) d.compare = COMPARE[t.compare];
    if (t.aniso > 1 && d.magFilter === 'linear' && d.minFilter === 'linear' && d.mipmapFilter === 'linear') d.maxAnisotropy = t.aniso;
    return (t.sampler = this.sampler(JSON.stringify(d), d));
  }
  private sampler(key: string, d: Any) {
    let s = this.samplers.get(key);
    if (!s) this.samplers.set(key, (s = this.device.createSampler(d)));
    return s;
  }

  // ---- Where drawing goes ----

  bindFramebuffer(_: number, f: Frame | null) {
    if (f === this.frame) return;
    this.settle(); this.endPass();
    this.frame = f; this.epoch++; this.stateDirty = true;
  }
  private attach(point: number, face: Face | null) {
    const f = this.frame!;
    this.settle(); this.endPass();
    if (point === 0x8d00) f.depth = face; else f.colors[point - 0x8ce0] = face;
    f.key = ''; this.epoch++; this.stateDirty = true;
  }
  framebufferTexture2D(_: number, point: number, _t: number, tex: Tex | null, level: number) { this.attach(point, tex && { tex, level, layer: 0 }); }
  framebufferTextureLayer(_: number, point: number, tex: Tex | null, level: number, layer: number) { this.attach(point, tex && { tex, level, layer }); }
  bindRenderbuffer(_: number, t: Tex | null) { this.renderbuffer = t; }
  renderbufferStorage(_: number, internal: number, w: number, h: number) { this.make(this.renderbuffer!, internal, w, h, 1, 1); }
  framebufferRenderbuffer(_: number, point: number, _t: number, tex: Tex | null) { this.attach(point, tex && { tex, level: 0, layer: 0 }); }
  drawBuffers(list: number[]) { const f = this.frame!; this.settle(); this.endPass(); f.draw = [...list]; f.key = ''; this.stateDirty = true; }

  clearColor(r: number, g: number, b: number, a: number) { this.clearTo.color = [r, g, b, a]; }
  clearDepth(d: number) { this.clearTo.depth = d; }
  clear(bits: number) {
    const what = (bits & 0x4000 && this.mask ? 1 : 0) | (bits & 0x100 && this.depthWrite ? 2 : 0);
    if (!what) return;
    this.endPass();
    this.toClear |= what;
    // Its values may change before the next drawing
    this.begin();
  }
  viewport(x: number, y: number, w: number, h: number) { this.view = [x, y, w, h]; }

  // ---- State ----

  private cap(c: number, v: boolean) {
    const k = c === 0x0b44 ? 'cull' : c === 0x0b71 ? 'depth' : c === 0x0be2 ? 'blend' : c === 0x8037 ? 'offset' : null;
    if (k && this.caps[k] !== v) { this.caps[k] = v; this.stateDirty = true; }
  }
  enable(c: number) { this.cap(c, true); }
  disable(c: number) { this.cap(c, false); }
  depthMask(v: boolean) { if (this.depthWrite !== v) { this.depthWrite = v; this.stateDirty = true; } }
  depthFunc(v: number) { if (this.depthFunc_ !== v) { this.depthFunc_ = v; this.stateDirty = true; } }
  cullFace(v: number) { if (this.cull !== v) { this.cull = v; this.stateDirty = true; } }
  polygonOffset(slope: number, units: number) { this.bias = [slope, units]; this.stateDirty = true; }
  colorMask(r: boolean, g: boolean, b: boolean, a: boolean) { this.mask = +r | (+g << 1) | (+b << 2) | (+a << 3); this.stateDirty = true; }
  blendFunc(s: number, d: number) { if (this.blend[0] !== s || this.blend[1] !== d) { this.blend = [s, d]; this.stateDirty = true; } }

  // ---- Programs ----

  linkProgram(p: Prog) {
    const key = p.src.map((s) => (this.store.forest ? s.replace('#version 300 es\n', '#version 300 es\n#define SPLATS\n') : s)).join('\n//\n'), dev = this.compiler;
    p.src = [];
    let m = this.store.made.get(key);
    if (!m) {
      const sh = translate(...(key.split('\n//\n') as [string, string]));
      m = {
        sh, vs: dev.createShaderModule({ code: sh.vs }), fs: dev.createShaderModule({ code: sh.fs }), texLayouts: new Map(), pipes: new Map(),
        blockLayout: dev.createBindGroupLayout({
          entries: [{ binding: 0, visibility: 3, buffer: { hasDynamicOffset: true, minBindingSize: sh.size } }, ...sh.blocks.map((_, i) => ({ binding: i + 1, visibility: 3, buffer: {} }))],
        }),
      };
      this.store.made.set(key, m);
    }
    const sh = m.sh;
    p.made = m; p.sh = sh;
    p.data = new ArrayBuffer(sh.size); p.f = new Float32Array(p.data); p.i = new Int32Array(p.data); p.bytes = new Uint8Array(p.data);
    p.units = new Int32Array(sh.samplers.length); p.slots = sh.blocks.map(() => 0);
  }
  useProgram(p: Prog | null) { if (p !== this.prog) { this.prog = p; this.stateDirty = true; if (this.clock?.split) this.endPass(); } }
  getUniformBlockIndex(p: Prog, name: string) { const i = p.sh.blocks.indexOf(name); return i < 0 ? 0xffffffff : i; }
  uniformBlockBinding(p: Prog, i: number, slot: number) { p.slots[i] = slot; }

  getUniformLocation(p: Prog, name: string): Loc | null {
    const [, base, n] = name.match(/^(\w+)(?:\[(\d+)\])?$/) ?? [], sampler = p.sh.samplers.findIndex((s) => s.name === base), u = p.sh.uniforms.get(base ?? '');
    if (sampler < 0 && !u) return null;
    const step = u ? (u.type === 'mat4' ? 16 : u.type === 'mat3' ? 12 : 4) : 0;
    return { p, u: u ?? null, sampler, at: u ? u.at / 4 + step * +(n ?? 0) : 0 };
  }
  uniform1i(l: Loc | null, v: number) {
    if (!l) return;
    if (l.sampler >= 0) { if (l.p.units[l.sampler] !== v) { l.p.units[l.sampler] = v; l.p.seen = -1; } } else { l.p.i[l.at] = v; l.p.dirty = true; }
  }
  uniform1f(l: Loc | null, x: number) { if (l) { l.p.f[l.at] = x; l.p.dirty = true; } }
  uniform2f(l: Loc | null, x: number, y: number) { if (l) { const f = l.p.f; f[l.at] = x; f[l.at + 1] = y; l.p.dirty = true; } }
  uniform3f(l: Loc | null, x: number, y: number, z: number) { if (l) { const f = l.p.f; f[l.at] = x; f[l.at + 1] = y; f[l.at + 2] = z; l.p.dirty = true; } }
  uniform4f(l: Loc | null, x: number, y: number, z: number, w: number) { if (l) { const f = l.p.f; f[l.at] = x; f[l.at + 1] = y; f[l.at + 2] = z; f[l.at + 3] = w; l.p.dirty = true; } }
  private many(l: Loc | null, v: ArrayLike<number>, n: number) { if (l) { for (let i = 0; i < v.length; i++) l.p.f[l.at + Math.floor(i / n) * 4 + (i % n)] = v[i]; l.p.dirty = true; } }
  uniform1fv(l: Loc | null, v: ArrayLike<number>) { this.many(l, v, 1); }
  uniform2fv(l: Loc | null, v: ArrayLike<number>) { this.many(l, v, 2); }
  uniform3fv(l: Loc | null, v: ArrayLike<number>) { this.many(l, v, 3); }
  uniform4fv(l: Loc | null, v: ArrayLike<number>) { this.many(l, v, 4); }
  uniformMatrix3fv(l: Loc | null, _: boolean, v: ArrayLike<number>) { this.many(l, v, 3); }
  uniformMatrix4fv(l: Loc | null, _: boolean, v: ArrayLike<number>) { this.many(l, v, 4); }

  // ---- Splats: calls that WebGL2 does not have ----

  private forest: Forest | null = null;
  /** Whether trees can be drawn as splats here. */
  softSplats() { return SOFT; }
  canSplat() { return !!this.store.forest && (this.rehearsal || this.store.forest.ready); }
  private woods() { return (this.forest ??= new Forest(this.device, this.store.forest!.pipes, (n) => { this.stats.buffers += n; })); }
  splatSway(data: Float32Array) { if (!this.rehearsal) this.woods().setSway(data); }
  splatModel(i: number, words: Uint32Array, grain: number, reach: number) { if (!this.rehearsal) this.woods().addModel(i, words, grain, reach); }
  splatPlants(data: Float32Array, count: number, low: boolean) { if (!this.rehearsal) this.woods().setPlants(data, count, low); }
  /** Fills four textures with what the nearest splats are; false if there are none. */
  splatDraw(frame: Float32Array, a: Tex, b: Tex, c: Tex, d: Tex, shade: Tex, fresh: boolean) {
    if (this.rehearsal) return true;
    this.settle(); this.endPass();
    const out = [a, b, c, d];
    for (const t of out) t.used = this.serial;
    return this.woods().run(this.encoder(), frame, a.w, a.h, out.map((t) => t.part(0, 0)), fresh ? shade.gpu : null, (label) => this.clock?.stamp({ label }));
  }
  splatsDrawn() { return this.forest?.drawn ?? 0; }
  splatEnd() { this.forest?.destroy(); this.forest = null; }

  // ---- Vertices ----

  bindVertexArray(v: Vao | null) { this.vao = v ?? (this.plain ??= new Vao()); }
  private plain: Vao | null = null;
  private attribute(i: number) { return (this.vao.list[i] ??= { on: false, buf: null, size: 4, type: 0x1406, norm: false, stride: 0, at: 0, every: 0 }); }
  enableVertexAttribArray(i: number) { const a = this.attribute(i); if (!a.on) { a.on = true; this.vao.feeds.clear(); } }
  disableVertexAttribArray(i: number) { const a = this.attribute(i); if (a.on) { a.on = false; this.vao.feeds.clear(); } }
  vertexAttribDivisor(i: number, every: number) { this.attribute(i).every = every; this.vao.feeds.clear(); }
  vertexAttribPointer(i: number, size: number, type: number, norm: boolean, stride: number, at: number) {
    const a = this.attribute(i);
    if (a.buf === this.arrayBuf && a.at === at && a.stride === stride && a.size === size && a.type === type) return;
    a.buf = this.arrayBuf; a.size = size; a.type = type; a.norm = norm; a.stride = stride; a.at = at;
    this.vao.feeds.clear();
  }
  vertexAttrib3f(i: number, x: number, y: number, z: number) { this.constants.set(i, [x, y, z, 1]); }

  private static format(a: Attribute) {
    const n = a.size, t = a.type;
    if (t === 0x1406) return n === 1 ? 'float32' : 'float32x' + n;
    const base = ({ 0x1400: 'int8', 0x1401: 'uint8', 0x1402: 'int16', 0x1403: 'uint16', 0x140b: 'float16' } as Any)[t];
    if (!base || (!a.norm && t !== 0x140b)) throw new Error(`vertex format ${t.toString(16)} x ${n}`);
    return (t === 0x140b ? base : (t === 0x1400 || t === 0x1402 ? 'snorm' : 'unorm') + base.replace(/\D+/, '')) + (n === 1 ? '' : 'x' + (n === 3 ? 4 : n));
  }

  private feed(p: Prog): Feed {
    let f = this.vao.feeds.get(p.id);
    if (f) return f;
    const slots: { buf: Buf | null; at: number; value: number; every: number; stride: number; list: [number, Attribute][] }[] = [];
    for (const loc of p.sh.attributes.keys()) {
      const a = this.vao.list[loc];
      if (!a?.on || !a.buf) { slots.push({ buf: null, at: 0, value: loc, every: 0, stride: 0, list: [] }); continue; }
      const stride = a.stride || a.size * (a.type === 0x1406 ? 4 : a.type === 0x1400 || a.type === 0x1401 ? 1 : 2);
      const s = slots.find((x) => x.buf === a.buf && x.stride === stride && x.every === a.every && Math.floor(x.at / stride) === Math.floor(a.at / stride));
      if (s) s.list.push([loc, a]); else slots.push({ buf: a.buf, at: a.at, value: 0, every: a.every, stride, list: [[loc, a]] });
    }
    const layouts = slots.map((s) => {
      if (!s.buf) return { arrayStride: 0, stepMode: 'vertex', attributes: [{ shaderLocation: s.value, offset: 0, format: 'float32x4' }] };
      s.at = Math.floor(s.at / s.stride) * s.stride;
      return { arrayStride: s.stride, stepMode: s.every || p.sh.points ? 'instance' : 'vertex', attributes: s.list.map(([loc, a]) => ({ shaderLocation: loc, offset: a.at - s.at, format: GpuGl.format(a) })) };
    });
    f = { key: layouts.map((l) => `${l.arrayStride}${l.stepMode[0]}${l.attributes.map((a) => `${a.shaderLocation}.${a.offset}.${a.format}`).join()}`).join(';'), layouts, from: slots };
    this.vao.feeds.set(p.id, f);
    return f;
  }

  // ---- Drawing ----

  private room(n: number, align: number) {
    let at = Math.ceil(this.ringAt / align) * align;
    if (at + n > RING) { this.submit(); at = 0; }
    this.ringAt = at + n;
    return at;
  }

  private dummy(kind: string, dim: string) {
    const key = kind + dim;
    let v = this.dummies.get(key);
    if (!v) this.dummies.set(key, (v = this.device.createTexture({ size: [1, 1, 1], dimension: dim === '3d' ? '3d' : '2d', format: this.shapes[kind].format, usage: 0x4 | (kind === 'd' ? 0x10 : 0) }).createView({ dimension: dim })));
    return v;
  }

  /** The textures the program reads, as one group; made anew only if something about them has changed. */
  private textures(p: Prog) {
    if (p.seen === this.epoch) {
      for (const t of p.held) t.used = this.serial;
      return;
    }
    const f = this.frame, list = p.sh.samplers;
    let kinds = '', key = '';
    const held: Tex[] = [], found: (Tex | null)[] = [];
    list.forEach((s, i) => {
      let t = this.units[p.units[i]]?.[s.type === 'sampler2D' ? 0 : s.type === 'sampler3D' ? 1 : 2] ?? null;
      if (t && !t.gpu) t = null;
      // What is being drawn into cannot be read as well
      if (t && f && (f.depth?.tex === t || f.colors.some((c, n) => c && c.tex === t && f.draw[n]))) t = null;
      const kind = s.type.endsWith('Shadow') ? 'd' : t?.format.startsWith('depth') ? 'u' : 'f';
      kinds += kind;
      if (t) held.push(t);
      key += t ? `${t.id}.${kind === 'u' ? '' : t.min + '.' + t.s + '.' + t.compare}|` : '-|';
      found.push(t);
    });
    let g = p.groups.get(key);
    if (!g && !this.rehearsal) {
      if (p.groups.size > 64) p.groups.clear();
      g = this.device.createBindGroup({
        layout: this.textureLayout(p, kinds),
        entries: list.flatMap((s, i) => {
          const t = found[i], kind = kinds[i], dim = DIM[s.type];
          if (t && !t.whole) t.whole = t.gpu.createView({ dimension: dim });
          return [
            { binding: i * 2, resource: t ? t.whole : this.dummy(kind, dim) },
            { binding: i * 2 + 1, resource: t ? this.samplerOf(t, kind === 'u') : kind === 'd' ? this.sampler('cmp', { compare: 'less-equal' }) : this.sampler('plain', {}) },
          ];
        }),
      });
      p.groups.set(key, g);
    }
    for (const t of held) t.used = this.serial;
    p.held = held; p.group1 = g; p.seen = this.epoch;
    if (p.kinds !== kinds) { p.kinds = kinds; this.stateDirty = true; }
  }
  private textureLayout(p: Prog, kinds: string) {
    let l = p.made.texLayouts.get(kinds);
    if (!l) p.made.texLayouts.set(kinds, (l = this.compiler.createBindGroupLayout({
      entries: p.sh.samplers.flatMap((s, i) => {
        const visibility = +s.vertex | (+s.fragment << 1), k = kinds[i];
        return [
          { binding: i * 2, visibility, texture: { sampleType: this.shapes[k].sampleType, viewDimension: DIM[s.type] } },
          { binding: i * 2 + 1, visibility, sampler: { type: k === 'd' ? 'comparison' : k === 'u' ? 'non-filtering' : 'filtering' } },
        ];
      }),
    })));
    return l;
  }

  /** Starts compiling what no rehearsal asks for, as it shows up only in towns or among animals. Nobody waits for it: whatever is not
   *  in the list, or no longer fits, is compiled when it is first wanted. */
  early() {
    for (const made of this.store.made.values()) for (const e of EARLY) {
      if (e.of !== nameOf(made.sh) || made.pipes.has(e.key)) continue;
      const pipes = made.pipes, waiting = this.store.waiting;
      const job: Promise<unknown> = this.compiler.createRenderPipelineAsync(this.whole({ sh: made.sh, made }, e.recipe)).then((x: Any) => { if (!pipes.get(e.key)) pipes.set(e.key, x); }, (x: Any) => { if (pipes.get(e.key) === null) pipes.delete(e.key); console.warn('WebGPU: early:', x.message); }).then(() => waiting.delete(job));
      pipes.set(e.key, null);
      waiting.add(job);
    }
  }
  private whole(p: Pick<Prog, 'sh' | 'made'>, r: Recipe): Any {
    const constants = { FLIP: r.flip };
    return {
      layout: this.compiler.createPipelineLayout({ bindGroupLayouts: [p.made.blockLayout, ...(p.sh.samplers.length ? [this.textureLayout(p as Prog, r.kinds)] : [])] }),
      vertex: { module: p.made.vs, entryPoint: 'vmain', buffers: r.buffers, constants },
      fragment: { module: p.made.fs, entryPoint: 'fmain', targets: r.targets, constants },
      primitive: r.primitive,
      depthStencil: r.depthStencil,
    };
  }

  private pipeline(p: Prog, feed: Feed, strip: boolean) {
    if (this.stateDirty) {
      const f = this.frame, c = this.caps;
      if (f && !f.key) f.key = f.draw.map((n, i) => (n ? (f.colors[i]?.tex.format ?? '-') : '')).join() + '/' + (f.depth?.tex.format ?? '');
      const d = c.depth && (!f || f.depth);
      this.state = `${f ? f.key : 'screen'} ${c.cull ? this.cull : 0} ${d ? this.depthFunc_ : 0}${d && this.depthWrite} ${c.blend ? this.blend : ''} ${c.offset ? this.bias : ''} ${this.mask} ${p.kinds} `;
      this.stateDirty = false;
    }
    const key = this.state + strip + feed.key;
    let pipe = p.made.pipes.get(key);
    if (pipe !== undefined) return pipe;
    const f = this.frame, c = this.caps;
    const blend = c.blend ? { color: { srcFactor: FACTOR[this.blend[0]], dstFactor: FACTOR[this.blend[1]] }, alpha: { srcFactor: FACTOR[this.blend[0]].replace('src', 'src'), dstFactor: FACTOR[this.blend[1]] } } : undefined;
    const target = (format: string, i: number) => ({ format, blend: /32float/.test(format) ? undefined : blend, writeMask: i < p.sh.outs ? this.mask : 0 });
    const targets: Any[] = !f ? [target(this.screenFormat, 0)] : f.draw.flatMap((n, i) => (!n ? [] : [f.colors[i] ? target(f.colors[i]!.tex.format, i) : null]));
    const depth = f?.depth?.tex.format, on = c.depth;
    const recipe: Recipe = {
      flip: f ? 1 : -1, kinds: p.kinds, buffers: feed.layouts, targets,
      primitive: { topology: strip || p.sh.points ? 'triangle-strip' : 'triangle-list', cullMode: c.cull ? (this.cull === 0x404 ? 'front' : 'back') : 'none', frontFace: f ? 'cw' : 'ccw' },
      depthStencil: depth ? {
        format: depth, depthCompare: on ? COMPARE[this.depthFunc_] : 'always', depthWriteEnabled: on && this.depthWrite,
        ...(c.offset ? { depthBias: Math.round(this.bias[1]), depthBiasSlopeScale: this.bias[0] } : {}),
      } : undefined,
    };
    const wanted = this.whole(p, recipe);
    this.stats.pipelines++;
    if (!this.rehearsal && depth && TELL) console.info('LATE' + JSON.stringify({ of: nameOf(p.sh), key, recipe }));
    // What is drawn anew in every frame may be missing for a moment while it is compiled; what is drawn once may not
    if (this.rehearsal || (depth && depth !== 'depth16unorm')) {
      const pipes = p.made.pipes, waiting = this.store.waiting;
      pipes.set(key, null);
      const job: Promise<unknown> = this.compiler.createRenderPipelineAsync(wanted).then((x: Any) => pipes.set(key, x), (e: Any) => console.error('WebGPU:', e.message)).then(() => waiting.delete(job));
      waiting.add(job);
      return null;
    }
    pipe = this.compiler.createRenderPipeline(wanted);
    p.made.pipes.set(key, pipe);
    return pipe;
  }

  /** Everything a draw call needs; false if it cannot be drawn. */
  private ready(strip: boolean): boolean {
    const p = this.prog!;
    if (this.ringAt + p.data.byteLength + 1024 > RING) this.submit();
    if (p.sh.samplers.length) this.textures(p);
    const feed = this.feed(p), pipe = this.pipeline(p, feed, strip);
    if (!pipe || this.rehearsal) return false;
    const h = this.frame ? this.targetHeight() : this.canvas.height;
    const [vx, vy, vw, vh] = this.view, f = p.f;
    if (f[0] !== vw || f[1] !== vh || f[3] !== h) { f[0] = vw; f[1] = vh; f[3] = h; p.dirty = true; }
    if (p.dirty || p.ring !== this.serial) {
      p.at = this.room(p.data.byteLength, 256);
      this.ringBytes.set(p.bytes, p.at);
      p.dirty = false; p.ring = this.serial;
    }
    this.begin();
    const pass = this.pass, l = this.last;
    if (l.pipe !== pipe) { pass.setPipeline(pipe); l.pipe = pipe; }
    const y = this.frame ? vy : h - vy - vh, s = l.view;
    if (s[2] !== vw || s[3] !== vh || s[0] !== vx || s[1] !== y) { pass.setViewport(vx, y, vw, vh, 0, 1); l.view = [vx, y, vw, vh]; }

    let key = 0;
    for (const s of p.slots) { const b = this.blocks[s]!; b.used = this.serial; key = key * 65536 + (b.id & 65535); }
    if (key !== p.group0Key || !p.group0) {
      p.group0 = this.device.createBindGroup({
        layout: p.made.blockLayout,
        entries: [{ binding: 0, resource: { buffer: this.ring, size: p.data.byteLength } }, ...p.slots.map((s, i) => ({ binding: i + 1, resource: { buffer: this.blocks[s]!.gpu } }))],
      });
      p.group0Key = key;
    }
    if (l.g0 !== p.group0 || l.g0At !== p.at) { pass.setBindGroup(0, p.group0, [p.at]); l.g0 = p.group0; l.g0At = p.at; }
    if (p.sh.samplers.length && l.g1 !== p.group1) { pass.setBindGroup(1, p.group1); l.g1 = p.group1; }

    for (let i = 0; i < feed.from.length; i++) {
      const s = feed.from[i];
      let gpu = this.ring, at = 0;
      if (s.buf) { gpu = s.buf.gpu; at = s.at; s.buf.used = this.serial; if (!gpu) return false; } else {
        const v = this.constants.get(s.value) ?? ZERO;
        let where = this.constantAt.get(v);
        if (where === undefined) { where = this.room(16, 16); new Float32Array(this.ringData, where, 4).set(v); this.constantAt.set(v, where); }
        at = where;
      }
      if (l.vbs[i] !== gpu || l.ats[i] !== at) { pass.setVertexBuffer(i, gpu, at); l.vbs[i] = gpu; l.ats[i] = at; }
    }
    this.stats.draws++;
    return true;
  }
  private targetHeight() { const f = this.frame!, c = f.colors.find(Boolean) ?? f.depth!; return Math.max(1, c.tex.h >> c.level); }

  drawArrays(mode: number, first: number, count: number) { this.drawArraysInstanced(mode, first, count, 1); }
  drawArraysInstanced(mode: number, first: number, count: number, times: number) {
    if (!count || !times || !this.ready(mode === 5)) return;
    if (mode === 0) this.pass.draw(4, count, 0, first); else this.pass.draw(count, times, first);
  }
  drawElements(mode: number, count: number, type: number, at: number) { this.drawElementsInstanced(mode, count, type, at, 1); }
  drawElementsInstanced(mode: number, count: number, type: number, at: number, times: number) {
    const index = this.vao.index;
    if (!count || !times || !index?.gpu || !this.ready(mode === 5)) return;
    const kind = type === 0x1405 ? 'uint32' : 'uint16', l = this.last;
    index.used = this.serial;
    if (l.index !== index.gpu || l.type !== kind) { this.pass.setIndexBuffer(index.gpu, kind); l.index = index.gpu; l.type = kind; }
    this.pass.drawIndexed(count, times, at / (kind === 'uint32' ? 4 : 2));
  }
}
interface Prog { held: Tex[]; ring: number }

/** Times of the passes on the card, added up under the name of the first program in each. */
export class Clock {
  split = true; sum: Record<string, number> = {}; frames = 0;
  private set: Any; private at = 0; private names: string[] = []; private out: Any; private free: Any[] = []; private device: Any;
  constructor(device: Any) {
    this.device = device;
    this.set = device.createQuerySet({ type: 'timestamp', count: 1024 });
    this.out = device.createBuffer({ size: 8192, usage: 0x200 | 0x4 });
  }
  stamp(p: Any) {
    if (this.at > 1020) return undefined;
    this.names.push(p?.label ?? (p ? (p.label = [...[...p.sh.vs.matchAll(/@location\(\d+\) a_(\w+)/g)].map((m: Any) => m[1]), '|', ...p.sh.samplers.map((s: Any) => s.name), ...p.sh.uniforms.keys()].join(' ')) : 'clear'));
    const i = this.at;
    this.at += 2;
    return { querySet: this.set, beginningOfPassWriteIndex: i, endOfPassWriteIndex: i + 1 };
  }
  private back: Any = null; private told: string[] = [];
  close(enc: Any) {
    this.back = null;
    if (!this.at) return;
    this.back = this.free.pop() ?? this.device.createBuffer({ size: 8192, usage: 0x1 | 0x8 });
    enc.resolveQuerySet(this.set, 0, this.at, this.out, 0);
    enc.copyBufferToBuffer(this.out, 0, this.back, 0, 8192);
    this.told = this.names; this.names = []; this.at = 0;
  }
  read() {
    const b = this.back, names = this.told;
    if (!b) return;
    b.mapAsync(1).then(() => {
      const t = new BigUint64Array(b.getMappedRange());
      names.forEach((n, i) => { const v = Number(t[i * 2 + 1] - t[i * 2]) / 1e6; if (v >= 0 && v < 100) this.sum[n] = (this.sum[n] ?? 0) + v; });
      b.unmap(); this.free.push(b); this.frames++;
    }).catch(() => {});
  }
}

/** Makes `canvas` answer the renderer with WebGPU, or says why that cannot be. `rehearse` starts the simulator once without a picture:
 *  the pipelines it wants are then compiled side by side, which takes a third of the time or less. */
export async function useGpu(canvas: HTMLCanvasElement, rehearse: () => void, tell: (done: number, all: number) => void = () => {}): Promise<string | null> {
  const adapter = await (navigator as Any).gpu?.requestAdapter();
  if (!adapter) return 'no WebGPU';
  for (const f of ['rg11b10ufloat-renderable', 'float32-filterable']) if (!adapter.features.has(f)) return 'no ' + f;
  const woods = ForestTools.fits(adapter);
  const device = await adapter.requestDevice({
    requiredFeatures: ['rg11b10ufloat-renderable', 'float32-filterable', 'timestamp-query', ...(woods ? [FEATURE] : [])].filter((f) => adapter.features.has(f)),
    requiredLimits: { ...(woods ? { maxStorageBuffersPerShaderStage: BUFFERS } : {}), maxSampledTexturesPerShaderStage: Math.min(32, adapter.limits.maxSampledTexturesPerShaderStage), maxSamplersPerShaderStage: Math.min(32, adapter.limits.maxSamplersPerShaderStage), maxTextureDimension2D: adapter.limits.maxTextureDimension2D },
  });
  device.addEventListener('uncapturederror', (e: Any) => console.error('WebGPU:', e.error.message));
  // A card that drops out takes everything on it along: begin again with WebGL2
  device.lost.then((e: Any) => {
    if (e.reason === 'destroyed') return;
    console.error('WebGPU: card lost', e.message);
    const u = new URL(location.href);
    u.searchParams.set('gpu', '0');
    location.replace(u);
  });
  const store = new Store(), dry = new GpuGl(canvas, device, store, true);
  if (woods) {
    const tools = (store.forest = new ForestTools());
    store.waiting.add(tools.make(device).catch((e) => { store.forest = null; console.error('WebGPU: no splats:', e.message); }));
  }
  let now = dry;
  const real = canvas.getContext.bind(canvas) as Any;
  (canvas as Any).getContext = (kind: string) => (kind === 'webgl2' ? now : null);
  const t0 = performance.now();
  try {
    rehearse();
  } catch (e) {
    delete (canvas as Any).getContext;
    return String(e);
  }
  const t1 = performance.now(), n = store.waiting.size;
  // Each takes itself off the list
  const count = setInterval(() => tell(n - store.waiting.size, n), 60);
  await Promise.all(store.waiting);
  clearInterval(count);
  now = new GpuGl(canvas, device, store, false);
  now.open(real('webgpu'));
  now.early();
  console.info(`WebGPU: rehearsal ${Math.round(t1 - t0)} ms, ${n} pipelines in ${Math.round(performance.now() - t1)} ms`);
  return null;
}
