// The passes that draw splats inside the simulator's frame; what they mean is told in forest.wgsl.
import code from './forest.wgsl?raw';

/* eslint-disable @typescript-eslint/no-explicit-any */
type Any = any;

const U = { storage: 0x80, copyDst: 0x8, copySrc: 0x4, uniform: 0x40, indirect: 0x100 };
const MODELS = 128, FRAME = 68, MAP = 1024;
/** Leaves and grass are Gaussians; `?splat=hard` goes back to ellipses with an edge. */
export const SOFT = new URLSearchParams(globalThis.location?.search ?? '').get('splat') !== 'hard';
export const FEATURE = 'atomic-vec2u-min-max', BUFFERS = 10;

/** Pipelines: made once for a card, while the simulator rehearses. */
export class ForestTools {
  pipes: Record<string, Any> = {}; ready = false;
  static fits(adapter: Any) { return adapter.features.has(FEATURE) && adapter.limits.maxStorageBuffersPerShaderStage >= BUFFERS; }
  async make(device: Any) {
    const module = device.createShaderModule({ code });
    const line = async (entryPoint: string) => { this.pipes[entryPoint] = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint } }); };
    const draw = async (name: string, d: Any) => { this.pipes[name] = await device.createRenderPipelineAsync({ layout: 'auto', ...d }); };
    await Promise.all([
      ...['cull', 'cap', 'raster', 'capLarge', 'coarse', 'cullSun', 'rasterSun'].map(line),
      draw('fill', {
        vertex: { module, entryPoint: 'cornerOf' }, fragment: { module, entryPoint: 'fill', targets: [{ format: 'r32uint' }] },
        primitive: { topology: 'triangle-strip' }, depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
      }),
      draw('tell', {
        vertex: { module, entryPoint: 'whole' },
        fragment: { module, entryPoint: 'tell', targets: ['rgba8unorm', 'rgba8unorm', 'rgba8unorm', 'r32float'].map((format) => ({ format })) },
      }),
    ]);
    this.ready = true;
  }
}

export class Forest {
  splats: Any; private room = 1 << 20; private used = 0;
  private models: Any; private table = new ArrayBuffer(MODELS * 16);
  private sway: Any = null; private plants: Any = null; private frame: Any; private args: Any; private items: Any; private largeArgs: Any; private large: Any;
  private sunArgs: Any; private sunItems: Any; private map: Any;
  private big: Any = null; private groups: Any = null; private counts = [0, 0]; private gap = 2048; private fresh = true; private frames = 0;
  /** Splats drawn in the frame before the last. */
  drawn = 0; private back: Any;

  constructor(private device: Any, private pipes: Record<string, Any>, private weigh: (bytes: number) => void) {
    this.splats = this.buffer(this.room * 16, U.storage | U.copySrc);
    this.models = this.buffer(MODELS * 16, U.storage);
    this.frame = this.buffer(FRAME * 4, U.uniform);
    this.args = this.buffer(16, U.storage | U.indirect | U.copySrc);
    this.items = this.buffer(60000 * 16, U.storage);
    this.sunArgs = this.buffer(16, U.storage | U.indirect);
    this.sunItems = this.buffer(60000 * 16, U.storage);
    this.map = this.buffer(MAP * MAP * 4, U.storage | U.copySrc);
    this.largeArgs = this.buffer(16, U.storage | U.indirect);
    this.large = this.buffer(200000 * 4, U.storage);
    this.back = this.device.createBuffer({ size: 16, usage: 0x1 | U.copyDst });
  }
  private buffer(size: number, usage: number) { this.weigh(size); return this.device.createBuffer({ size, usage: usage | U.copyDst }); }
  private drop(b: Any) { if (b) { this.weigh(-b.size); b.destroy(); } }

  setSway(data: Float32Array) { this.sway = this.buffer(data.byteLength, U.storage); this.device.queue.writeBuffer(this.sway, 0, data); }

  addModel(i: number, words: Uint32Array, grain: number, reach: number) {
    const n = words.length / 4;
    if (this.used + n > this.room) {
      let room = this.room;
      while (this.used + n > room) room += 1 << 19;
      const next = this.buffer(room * 16, U.storage | U.copySrc), enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(this.splats, 0, next, 0, this.used * 16);
      this.device.queue.submit([enc.finish()]);
      this.drop(this.splats);
      this.splats = next; this.room = room;
    }
    this.hand(words, this.splats, this.used * 16);
    new Uint32Array(this.table).set([this.used, n], i * 4);
    new Float32Array(this.table).set([grain, reach], i * 4 + 2);
    this.device.queue.writeBuffer(this.models, 0, this.table);
    this.used += n; this.groups = null;
  }

  /** `low`: undergrowth, which lies behind the `gap` places kept for all else. */
  setPlants(data: Float32Array, count: number, low: boolean) {
    const had = this.gap;
    if (!low) while (count > this.gap) this.gap *= 2;
    this.counts[+low] = count;
    const need = (this.gap + Math.max(this.counts[1], 8192)) * 64;
    if (!this.plants || this.plants.size < need) {
      const next = this.buffer(need, U.storage | U.copySrc);
      if (this.plants && this.counts[1] && !low) this.copy(this.plants, had * 64, next, this.gap * 64, this.counts[1] * 64);
      if (this.plants && this.counts[0] && low) this.copy(this.plants, 0, next, 0, this.counts[0] * 64);
      this.drop(this.plants);
      this.plants = next;
      this.groups = null;
    }
    if (!count) return;
    this.hand(data, this.plants, low ? this.gap * 64 : 0);
  }
  /** In a buffer of its own: `writeBuffer` waits for room when frames pile up. */
  private hand(data: Float32Array | Uint32Array, to: Any, at: number) {
    const send = this.device.createBuffer({ size: data.byteLength, usage: U.copySrc, mappedAtCreation: true });
    new Uint8Array(send.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    send.unmap();
    this.copy(send, 0, to, at, data.byteLength);
    send.destroy();
  }
  private copy(a: Any, at: number, b: Any, to: number, n: number) {
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(a, at, b, to, n);
    this.device.queue.submit([enc.finish()]);
  }

  private size(w: number, h: number) {
    if (this.big?.w === w && this.big.h === h) return;
    this.big?.all.forEach((x: Any) => x.destroy());
    if (this.big) this.weigh(-this.big.bytes);
    const pixels = this.device.createBuffer({ size: w * h * 8, usage: U.storage | U.copyDst });
    const backs = this.device.createBuffer({ size: Math.ceil(w / 4) * Math.ceil(h / 4) * 4, usage: U.storage });
    const ids = this.device.createTexture({ size: [w, h], format: 'r32uint', usage: 0x14 });
    const depth = this.device.createTexture({ size: [w, h], format: 'depth32float', usage: 0x14 });
    const bytes = w * h * 16;
    this.weigh(bytes);
    this.big = { w, h, pixels, backs, ids: ids.createView(), depth: depth.createView(), all: [pixels, backs, ids, depth], bytes };
    this.groups = null; this.fresh = true;
  }

  private bind() {
    const g = (p: string, i: number, res: Record<number, Any>) => this.device.createBindGroup({
      layout: this.pipes[p].getBindGroupLayout(i), entries: Object.entries(res).map(([k, r]) => ({ binding: +k, resource: r.mapState !== undefined ? { buffer: r } : r })),
    });
    const world: Record<number, Any> = { 0: this.frame, 1: this.plants, 2: this.models, 3: this.splats, 4: this.sway };
    const pick = (...k: number[]) => Object.fromEntries(k.map((i) => [i, world[i]]));
    const { args, items, largeArgs, large, big: b } = this;
    return (this.groups = {
      cull: [g('cull', 0, pick(0, 1, 2)), g('cull', 1, { 0: args, 1: items })],
      cullSun: [g('cullSun', 0, pick(0, 1, 2)), g('cullSun', 1, { 0: this.sunArgs, 1: this.sunItems })],
      capSun: g('cap', 1, { 0: this.sunArgs }),
      rasterSun: [g('rasterSun', 0, pick(0, 1, 3, 4)), g('rasterSun', 1, { 0: this.sunItems, 2: this.map })],
      cap: g('cap', 1, { 0: args }), capLarge: g('capLarge', 1, { 6: largeArgs }),
      raster: [g('raster', 0, pick(0, 1, 3, 4)), g('raster', 1, { 0: items, 1: b.pixels, 6: largeArgs, 7: large, 9: b.backs })],
      fill: [g('fill', 0, pick(0, 1, 3, 4)), g('fill', 1, { 0: items, 1: large })],
      coarse: [g('coarse', 0, pick(0)), g('coarse', 1, { 3: b.pixels, 10: b.backs, 12: b.depth })],
      tell: [g('tell', 0, pick(0, 1, 3, 4)), g('tell', 1, { 0: items, 3: b.pixels, 11: b.ids, 12: b.depth })],
    });
  }

  /** `f`: the block `Frame` up to its sizes. `shade`: where the map of leaves goes, if it is wanted anew. `stamp` times a pass. */
  run(enc: Any, f: Float32Array, w: number, h: number, out: Any[], shade: Any, stamp: (label: string) => Any) {
    const [tall, low] = this.counts;
    if (!(tall + low) || !this.sway) { this.fresh = true; return false; }
    this.size(w, h);
    const g = this.groups ?? this.bind(), q = this.device.queue, b = this.big;
    const data = new Float32Array(FRAME);
    data.set(f);
    if (this.fresh) data[23] = 0;
    new Uint32Array(data.buffer).set([w, h, tall, low], 64);
    data[47] = this.gap;
    this.frames = (this.frames + 1) % 1024;
    data[31] = SOFT ? this.frames + 1 : 0;
    q.writeBuffer(this.frame, 0, data);
    q.writeBuffer(this.args, 0, new Uint32Array([0, 1, 1, 0]));
    q.writeBuffer(this.largeArgs, 0, new Uint32Array([4, 0, 0, 0]));
    enc.clearBuffer(b.pixels);
    const pass = (label: string, go: (p: Any) => void) => { const p = enc.beginComputePass({ timestampWrites: stamp(label) }); go(p); p.end(); };
    const use = (p: Any, name: string, set?: Any[]) => { p.setPipeline(this.pipes[name]); set?.forEach((x, i) => p.setBindGroup(i, x)); };
    if (shade) {
      q.writeBuffer(this.sunArgs, 0, new Uint32Array([0, 1, 1, 0]));
      enc.clearBuffer(this.map);
      pass('splats: shade', (p) => {
        use(p, 'cullSun', g.cullSun); p.dispatchWorkgroups(Math.ceil(tall / 64));
        use(p, 'cap'); p.setBindGroup(1, g.capSun); p.dispatchWorkgroups(1);
        use(p, 'rasterSun', g.rasterSun); p.dispatchWorkgroupsIndirect(this.sunArgs, 0);
      });
      enc.copyBufferToTexture({ buffer: this.map, bytesPerRow: MAP * 4 }, { texture: shade }, [MAP, MAP]);
    }
    pass('splats: choose', (p) => {
      use(p, 'cull', g.cull); p.dispatchWorkgroups(Math.ceil((tall + low) / 64));
      use(p, 'cap'); p.setBindGroup(1, g.cap); p.dispatchWorkgroups(1);
    });
    pass('splats: small', (p) => {
      use(p, 'raster', g.raster); p.dispatchWorkgroupsIndirect(this.args, 0);
      use(p, 'capLarge'); p.setBindGroup(1, g.capLarge); p.dispatchWorkgroups(1);
    });
    const draw = (label: string, name: string, colors: Any[], depth: Any, go: (p: Any) => void) => {
      const p = enc.beginRenderPass({
        colorAttachments: colors.map((view) => ({ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] })),
        depthStencilAttachment: depth && { view: depth, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 0 }, timestampWrites: stamp(label),
      });
      use(p, name, g[name]); go(p); p.end();
    };
    draw('splats: large', 'fill', [b.ids], b.depth, (p) => p.drawIndirect(this.largeArgs, 0));
    pass('splats: what hides', (p) => { use(p, 'coarse', g.coarse); p.dispatchWorkgroups(Math.ceil(w / 32), Math.ceil(h / 32)); });
    draw('splats: surface', 'tell', out, undefined, (p) => p.draw(3));
    if (this.back.mapState === 'unmapped') {
      enc.copyBufferToBuffer(this.args, 0, this.back, 0, 16);
      const back = this.back;
      queueMicrotask(() => queueMicrotask(() => back.mapAsync(1).then(() => { this.drawn = new Uint32Array(back.getMappedRange())[3]; back.unmap(); }).catch(() => {})));
    }
    this.fresh = false;
    return true;
  }

  destroy() {
    for (const b of [this.splats, this.models, this.sway, this.plants, this.frame, this.args, this.items, this.largeArgs, this.large, this.sunArgs, this.sunItems, this.map]) this.drop(b);
    this.big?.all.forEach((x: Any) => x.destroy());
    if (this.big) this.weigh(-this.big.bytes);
  }
}
