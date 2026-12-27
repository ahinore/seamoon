// Trial: a plot of forest made of splats, drawn with WebGPU. Stands apart from the simulator (docs/graphics-plan.md, stage 5).
import init, { splat_model, sway_table } from './pkg/seamoon_web.js';
import code from './splat.wgsl?raw';

type V3 = [number, number, number];
const $ = (id: string) => document.getElementById(id)!;
const q = new URLSearchParams(location.search);
const num = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);

function sorry(text: string): never {
  $('sorry').textContent = text;
  $('sorry').hidden = false;
  throw new Error(text);
}

const norm = (a: V3): V3 => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

async function main() {
  const gpu = (navigator as any).gpu;
  if (!gpu) sorry('このブラウザーでは WebGPU が使えません。https か localhost のページを、PC版の Chrome か Edge で開いてください。');
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) sorry('WebGPU に対応したGPUが見つかりません。');
  if (!adapter.features.has('atomic-vec2u-min-max')) sorry('このGPUかブラウザーは、64ビットの原子操作（atomic-vec2u-min-max）に対応していません。');
  if (adapter.limits.maxStorageBuffersPerShaderStage < 10) sorry('このGPUでは、一度に使えるバッファの数が足りません。');
  const timed = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: 10 }, requiredFeatures: ['atomic-vec2u-min-max', ...(timed ? ['timestamp-query'] : [])] });
  const faults: string[] = ((window as any).faults = []);
  device.addEventListener('uncapturederror', (e: any) => { faults.push(e.error.message); console.error(e.error.message); });
  await init();
  const t0 = performance.now();

  let bytes = 0;
  const U = { storage: 0x80, copyDst: 0x8, copySrc: 0x4, uniform: 0x40, indirect: 0x100, map: 0x1, resolve: 0x200 };
  const buffer = (size: number, usage: number, data?: ArrayBufferView) => {
    bytes += size;
    const b = device.createBuffer({ size, usage: usage | U.copyDst });
    if (data) device.queue.writeBuffer(b, 0, data);
    return b;
  };

  // Models: three broadleaves, three conifers, two meadows
  const parts: Uint32Array[] = [];
  const table = new ArrayBuffer(8 * 16);
  const [tu, tf] = [new Uint32Array(table), new Float32Array(table)];
  let first = 0;
  for (const [i, [kind, variant]] of [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2], [2, 0], [2, 1]].entries()) {
    const m = splat_model(kind, variant);
    const count = (m.length - 1) / 4;
    tu[i * 4] = first;
    tu[i * 4 + 1] = count;
    tf[i * 4 + 2] = new Float32Array(m.buffer, m.byteOffset, 1)[0];
    tf[i * 4 + 3] = kind === 2 ? 0.75 : 0.72;
    parts.push(m.subarray(1));
    first += count;
  }
  const splats = buffer(first * 16, U.storage);
  let at = 0;
  for (const p of parts) { device.queue.writeBuffer(splats, at, p as any); at += p.byteLength; }
  const models = buffer(table.byteLength, U.storage, new Uint8Array(table));
  const sway = sway_table();
  const swayBuf = buffer(sway.byteLength, U.storage, sway);

  // The plot: trees keep their distance, a glade is left open, saplings and shrubs stand between
  let seed = 12345;
  const rnd = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32; };
  const HALF = 300;
  const list: number[][] = [];
  const cells = new Map<string, [number, number][]>();
  const free = (x: number, z: number, r: number) => {
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (const p of cells.get(`${Math.floor(x / 8) + i},${Math.floor(z / 8) + j}`) ?? []) if (Math.hypot(p[0] - x, p[1] - z) < r) return false;
    return true;
  };
  const warm = q.get('leaves') === 'autumn';
  for (let k = 0; k < 14000; k++) {
    const [x, z] = [(rnd() * 2 - 1) * HALF, (rnd() * 2 - 1) * HALF];
    const small = rnd() < 0.45;
    if (Math.hypot(x, z) < (small ? 5 : 9) || Math.abs(x + 6 * Math.sin(z / 22)) < (small ? 1.6 : 3.2)) continue; // a path runs through
    if (!free(x, z, small ? 2.6 : 5.6)) continue;
    const key = `${Math.floor(x / 8)},${Math.floor(z / 8)}`;
    if (!cells.has(key)) cells.set(key, []);
    cells.get(key)!.push([x, z]);
    const pine = Math.sin(x / 47) + Math.cos(z / 39) + rnd() * 1.6 - 0.9 > 0.75;
    const high = small ? 0.8 + rnd() * rnd() * 5 : pine ? 15 + rnd() * 11 : 12 + rnd() * 9;
    const a = rnd() * 6.283;
    const colour = pine ? 9 : warm ? (rnd() < 0.5 ? 2 : 3) : small && rnd() < 0.5 ? 7 : 0;
    list.push([x, 0, z, high, Math.cos(a), Math.sin(a), rnd(), pine ? 0.7 : 1.0, (pine ? 3 : 0) + Math.floor(rnd() * 3), colour]);
  }
  const trees = list.length;
  for (let i = -26; i <= 26; i++) for (let j = -26; j <= 26; j++) {
    const a = Math.floor(rnd() * 4) * Math.PI / 2;
    list.push([i * 4, 0, j * 4, 4, Math.cos(a), Math.sin(a), rnd(), 5, 6 + ((i + j) & 1), 0]);
  }
  const data = new ArrayBuffer(list.length * 48);
  const [pf, pu] = [new Float32Array(data), new Uint32Array(data)];
  const plants = buffer(data.byteLength, U.storage);
  // Near ones first: what they hide is then never filled
  let sortedAt = [1e9, 0];
  const sort = (x: number, z: number) => {
    if (Math.hypot(x - sortedAt[0], z - sortedAt[1]) < 3) return;
    sortedAt = [x, z];
    const far = (p: number[]) => (p[0] - x) ** 2 + (p[2] - z) ** 2;
    list.sort((a, b) => far(a) - far(b));
    list.forEach((p, i) => { pf.set(p.slice(0, 8), i * 12); pu.set([p[8], p[9]], i * 12 + 8); });
    device.queue.writeBuffer(plants, 0, data);
  };

  const frameData = new ArrayBuffer(16 * 16);
  const [ff, fu] = [new Float32Array(frameData), new Uint32Array(frameData)];
  const frame = buffer(frameData.byteLength, U.uniform);
  const MAP = 1024;
  const map = buffer(MAP * MAP * 4, U.storage);
  const sets = [0, 1].map(() => ({ args: buffer(16, U.storage | U.indirect | U.copySrc), items: buffer(60000 * 16, U.storage) }));

  const largeArgs = buffer(16, U.storage | U.indirect);
  const large = buffer(200000 * 4, U.storage);

  const module = device.createShaderModule({ code });
  const info = await module.getCompilationInfo();
  for (const m of info.messages) if (m.type === 'error') faults.push(`${m.lineNum}: ${m.message}`);
  const line = (entryPoint: string, shadow?: boolean) =>
    device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint, ...(shadow === undefined ? {} : { constants: { SHADOW: shadow ? 1 : 0 } }) } });
  const cull = [line('cull', false), line('cull', true)];
  const cap = line('cap');
  const raster = [line('raster', false), line('raster', true)];
  const capLarge = line('capLarge');
  const fillLarge = device.createRenderPipeline({
    layout: 'auto', vertex: { module, entryPoint: 'cornerOf', constants: { SHADOW: 0 } }, fragment: { module, entryPoint: 'fill', targets: [{ format: 'r32uint' }] },
    primitive: { topology: 'triangle-strip' }, depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'greater' },
  });
  const coarse = line('coarse');
  const light = line('light');
  const gather = line('gather');
  const canvas = $('view') as HTMLCanvasElement;
  const ctx = canvas.getContext('webgpu') as any;
  const format = gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'opaque' });
  const show = device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'corner' }, fragment: { module, entryPoint: 'show', targets: [{ format }] }, primitive: { topology: 'triangle-list' } });
  const smp = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });

  const group = (p: any, i: number, res: Record<number, any>) =>
    device.createBindGroup({ layout: p.getBindGroupLayout(i), entries: Object.entries(res).map(([k, r]) => ({ binding: +k, resource: r.size !== undefined && r.mapState !== undefined ? { buffer: r } : r })) });
  const world = { 0: frame, 1: plants, 2: models, 3: splats, 4: swayBuf } as Record<number, any>;
  const pick = (...k: number[]) => Object.fromEntries(k.map((i) => [i, world[i]]));
  const cullG = [0, 1].map((k) => [group(cull[k], 0, pick(0, 1, 2)), group(cull[k], 1, { 0: sets[k].args, 1: sets[k].items })]);
  const capLargeG = group(capLarge, 1, { 6: largeArgs });
  const capG = [0, 1].map((k) => group(cap, 1, { 0: sets[k].args }));

  // Everything as large as the picture
  const RES = num('res', 0.75);
  let size = [0, 0];
  let small = [0, 0];
  let big: any;
  const resize = () => {
    let [w, h] = [num('w', Math.min(canvas.clientWidth * devicePixelRatio, 1920) | 0), num('h', Math.min(canvas.clientHeight * devicePixelRatio, 1200) | 0)];
    if (w === size[0] && h === size[1]) return;
    size = [w, h];
    small = [Math.round(w * RES), Math.round(h * RES)];
    canvas.width = w;
    canvas.height = h;
    big?.all.forEach((x: any) => x.destroy());
    const full = size;
    ([w, h] = small);
    const tex = (size: number[]) => device.createTexture({ size, format: 'rgba16float', usage: 0x4 | 0x8 });
    const pixels = device.createBuffer({ size: w * h * 8, usage: U.storage | U.copyDst });
    const backs = device.createBuffer({ size: Math.ceil(w / 4) * Math.ceil(h / 4) * 4, usage: U.storage });
    const [lit, a, b] = [tex(small), tex(full), tex(full)];
    const v = [lit, a, b].map((t: any) => t.createView());
    const rasterG = [0, 1].map((k) => [group(raster[k], 0, pick(0, 1, 3, 4)), group(raster[k], 1, { 0: sets[k].items, 1: pixels, 2: map, 6: largeArgs, 7: large, 9: backs })]);
    const ids = device.createTexture({ size: [w, h], format: 'r32uint', usage: 0x4 | 0x10 });
    const depth = device.createTexture({ size: [w, h], format: 'depth32float', usage: 0x4 | 0x10 });
    const [idsV, depthV] = [ids.createView(), depth.createView()];
    const largeG = [group(fillLarge, 0, pick(0, 1, 3, 4)), group(fillLarge, 1, { 0: sets[0].items, 1: large })];
    big = {
      largeG,
      coarseG: [group(coarse, 0, pick(0)), group(coarse, 1, { 3: pixels, 10: backs, 12: depthV })],
      all: [pixels, backs, ids, depth, lit, a, b], pixels, bytes: w * h * (8 + 8 + 8) + full[0] * full[1] * 16, rasterG, idsV, depthV,
      lightG: [group(light, 0, pick(0, 1, 3)), group(light, 1, { 0: sets[0].items, 3: pixels, 4: map, 5: v[0], 11: idsV, 12: depthV })],
      gatherG: [0, 1].map((k) => [group(gather, 0, pick(0)), group(gather, 1, { 0: v[0], 1: v[1 + k], 2: smp, 3: v[2 - k] })]),
      showG: [0, 1].map((k) => [group(show, 0, pick(0)), group(show, 1, { 0: v[2 - k] })]),
    };
    fresh = true;
  };

  // The eye
  const eye: V3 = [num('x', 0.5), num('y', 1.7), num('z', 14)];
  let [yaw, pitch] = [num('yaw', 0) * Math.PI / 180, num('pitch', 6) * Math.PI / 180];
  const keys = new Set<string>();
  addEventListener('keydown', (e) => keys.add(e.code));
  addEventListener('keyup', (e) => keys.delete(e.code));
  addEventListener('blur', () => keys.clear());
  canvas.addEventListener('pointerdown', (e) => canvas.setPointerCapture(e.pointerId));
  canvas.addEventListener('pointermove', (e) => {
    if (!e.buttons) return;
    yaw -= e.movementX * 0.003;
    pitch = Math.max(-1.5, Math.min(1.5, pitch + e.movementY * 0.003));
  });
  const slide = (id: string) => $(id) as HTMLInputElement;
  for (const id of ['sun', 'wind', 'grain']) if (q.has(id)) slide(id).value = q.get(id)!;
  $('panel').hidden = q.has('bare');

  // Time of each pass
  const NAMES = ['選別', '影', '塗り', '陰影', '重ね合わせ', '表示', '大きな粒'];
  const query = timed ? device.createQuerySet({ type: 'timestamp', count: NAMES.length * 2 }) : null;
  const solved = timed ? buffer(NAMES.length * 16, U.resolve | U.copySrc) : null;
  const reads: any[] = [0, 1, 2].map(() => device.createBuffer({ size: NAMES.length * 16 + 32, usage: U.map | U.copyDst }));
  const stamp = (i: number) => (query ? { timestampWrites: { querySet: query, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 } } : {});
  const took = NAMES.map(() => 0);
  const stats = ((window as any).stats = { gpu: took, names: NAMES, splats: 0, shadowSplats: 0, pages: 0, bytes: 0, frames: 0, sum: NAMES.map(() => 0), n: 0, frameMs: 0, start: 0 });

  let [fresh, flip, count, clock, last, slow] = [true, 0, 0, num('t', 0), performance.now(), 0];
  const was = new Float32Array(16);
  const shade = new Float32Array(12);
  const halton = (i: number, b: number) => { let [f, r] = [1, 0]; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };
  stats.start = performance.now() - t0;

  const draw = () => {
    const t = performance.now();
    const dt = Math.min((t - last) / 1000, 0.1);
    last = t;
    if (!q.has('still')) clock += dt;
    resize();
    const [w, h] = small;
    const ahead: V3 = [-Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch)];
    const right = norm(cross(ahead, [0, 1, 0]));
    const up = cross(right, ahead);
    const go = (v: V3, k: number) => { for (let i = 0; i < 3; i++) eye[i] += v[i] * k; };
    go(norm([ahead[0], 0, ahead[2]]), dt * num('walk', 0));
    const step = dt * (keys.has('ShiftLeft') ? 14 : 3.2);
    go(ahead, step * (+keys.has('KeyW') - +keys.has('KeyS')));
    go(right, step * (+keys.has('KeyD') - +keys.has('KeyA')));
    go([0, 1, 0], step * (+keys.has('KeyE') - +keys.has('KeyQ')));
    eye[1] = Math.max(0.4, Math.min(80, eye[1]));

    sort(eye[0], eye[2]);

    const elev = +slide('sun').value * Math.PI / 180;
    const az = num('az', 215) * Math.PI / 180;
    const sun: V3 = [Math.sin(az) * Math.cos(elev), Math.sin(elev), Math.cos(az) * Math.cos(elev)];
    const thick = 1 / Math.max(Math.sin(elev), 0.05);
    const sunCol = [0.045, 0.105, 0.26].map((k) => 4.6 * Math.exp(-k * thick));
    const skyCol = [0.42, 0.56, 0.80].map((k) => k * (0.30 + 0.85 * Math.min(1, Math.sin(elev) * 1.7)));
    // The shadow map lies around what is looked at and moves by whole texels
    const wide = 150;
    const per = MAP / wide;
    const sx = norm(cross([0, 1, 0], sun));
    const sy = cross(sun, sx);
    const flat = norm([ahead[0], 0, ahead[2]]);
    const mid: V3 = [eye[0] + flat[0] * wide * 0.33, 0, eye[2] + flat[2] * wide * 0.33];
    const snap = (x: number) => Math.round(x * per) / per;
    // Shadows move slowly enough for every second frame; the map keeps its place in between
    const shadowed = fresh || count % 2 === 0;
    if (shadowed) { shade.set([...sun, per, ...sx, snap(dot(mid, sx)), ...sy, snap(dot(mid, sy))]); }

    const jx = halton(count % 16 + 1, 2) - 0.5;
    const jy = halton(count % 16 + 1, 3) - 0.5;
    const focal = h * 0.5 / Math.tan(num('fov', 60) * Math.PI / 360);
    const now = new Float32Array(16);
    now.set([...eye, 0, ...right, w / 2, ...up, h / 2, ...ahead, focal]);
    ff.set([...eye, clock, ...right, w / 2 + jx, ...up, h / 2 + jy, ...ahead, focal, ...shade]);
    ff.set([0.8412, 0, 0.5407, +slide('wind').value, ...sunCol, fresh ? 0 : 0.9, ...skyCol, +slide('grain').value], 28);
    ff.set(fresh ? now : was, 40);
    fu.set([w, h, list.length, num('split', 400), ...size, count, 0], 56);
    ff[63] = num('gauss', 2.1);
    was.set(now);
    device.queue.writeBuffer(frame, 0, frameData);
    sets.forEach((s, k) => { if (k === 0 || shadowed) device.queue.writeBuffer(s.args, 0, new Uint32Array([0, 1, 1, 0])); });

    device.queue.writeBuffer(largeArgs, 0, new Uint32Array([4, 0, 0, 0]));

    const enc = device.createCommandEncoder();
    enc.clearBuffer(big.pixels);
    if (shadowed) enc.clearBuffer(map);
    const pass = (i: number, f: (p: any) => void) => { const p = enc.beginComputePass(stamp(i)); f(p); p.end(); };
    pass(0, (p) => {
      for (const k of shadowed ? [0, 1] : [0]) {
        p.setPipeline(cull[k]); p.setBindGroup(0, cullG[k][0]); p.setBindGroup(1, cullG[k][1]);
        p.dispatchWorkgroups(Math.ceil(list.length / 64));
        p.setPipeline(cap); p.setBindGroup(1, capG[k]);
        p.dispatchWorkgroups(1);
      }
    });
    for (const [i, k] of [[1, 1], [2, 0]]) pass(i, (p) => {
      if (k === 1 && !shadowed) return;
      p.setPipeline(raster[k]); p.setBindGroup(0, big.rasterG[k][0]); p.setBindGroup(1, big.rasterG[k][1]);
      p.dispatchWorkgroupsIndirect(sets[k].args, 0);
      if (k === 1) return;
      p.setPipeline(capLarge); p.setBindGroup(1, capLargeG); p.dispatchWorkgroups(1);
    });
    const l = enc.beginRenderPass({
      colorAttachments: [{ view: big.idsV, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }],
      depthStencilAttachment: { view: big.depthV, depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 0 }, ...stamp(6),
    });
    l.setPipeline(fillLarge); l.setBindGroup(0, big.largeG[0]); l.setBindGroup(1, big.largeG[1]); l.drawIndirect(largeArgs, 0); l.end();
    const [gx, gy] = [Math.ceil(w / 8), Math.ceil(h / 8)];
    pass(3, (p) => {
      p.setPipeline(coarse); p.setBindGroup(0, big.coarseG[0]); p.setBindGroup(1, big.coarseG[1]); p.dispatchWorkgroups(Math.ceil(w / 32), Math.ceil(h / 32));
      p.setPipeline(light); p.setBindGroup(0, big.lightG[0]); p.setBindGroup(1, big.lightG[1]); p.dispatchWorkgroups(gx, gy); });
    pass(4, (p) => { p.setPipeline(gather); p.setBindGroup(0, big.gatherG[flip][0]); p.setBindGroup(1, big.gatherG[flip][1]); p.dispatchWorkgroups(Math.ceil(size[0] / 8), Math.ceil(size[1] / 8)); });
    const r = enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }], ...stamp(5) });
    r.setPipeline(show); r.setBindGroup(0, big.showG[flip][0]); r.setBindGroup(1, big.showG[flip][1]); r.draw(3); r.end();
    const read = reads.find((b) => b.mapState === 'unmapped');
    if (read) {
      if (query) { enc.resolveQuerySet(query, 0, NAMES.length * 2, solved, 0); enc.copyBufferToBuffer(solved, 0, read, 32, NAMES.length * 16); }
      sets.forEach((s, k) => enc.copyBufferToBuffer(s.args, 0, read, k * 16, 16));
    }
    device.queue.submit([enc.finish()]);
    if (read) read.mapAsync(1).then(() => {
      const u = new Uint32Array(read.getMappedRange());
      stats.pages = u[0]; stats.splats = u[3]; stats.shadowSplats = u[7];
      if (query) {
        const ts = new BigUint64Array(u.buffer, 32, NAMES.length * 2);
        stats.n++;
        NAMES.forEach((_, i) => {
          const ms = Number(ts[i * 2 + 1] - ts[i * 2]) / 1e6;
          if (ms >= 0 && ms < 200) { took[i] += (ms - took[i]) * 0.08; stats.sum[i] += ms; }
        });
      }
      read.unmap();
    });
    flip = 1 - flip;
    fresh = false;
    count++;
    stats.frames++;
    stats.bytes = bytes + big.bytes;
    stats.frameMs += (dt * 1000 - stats.frameMs) * 0.05;
    if (t - slow > 400) {
      slow = t;
      $('numbers').textContent = `GPU ${took.reduce((a, b) => a + b, 0).toFixed(1)} ms（${NAMES.map((n, i) => `${n} ${took[i].toFixed(1)}`).join('、')}）\n`
        + `1コマ ${stats.frameMs.toFixed(1)} ms\n描いた粒 ${(stats.splats / 1e6).toFixed(2)}百万、影 ${(stats.shadowSplats / 1e6).toFixed(2)}百万\nGPUメモリ ${(stats.bytes / 2 ** 20).toFixed(0)} MB、木 ${trees}本`;
    }
    // For measuring: a card that rests between frames slows its clock
    if (q.has('busy')) device.queue.onSubmittedWorkDone().then(() => { next.port2.postMessage(0); });
    else requestAnimationFrame(draw);
  };
  const next = new MessageChannel();
  next.port1.onmessage = draw;
  requestAnimationFrame(draw);
}

main().catch((e) => { if ($('sorry').hidden) { $('sorry').textContent = `始められませんでした：${e.message}`; $('sorry').hidden = false; } console.error(e); });
