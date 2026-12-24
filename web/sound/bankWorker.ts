// Computes sounds as they are asked for, away from the page. First the sample rate, then names.
import { recipes } from './synth';

let rate = 32000;
let known = new Map<string, () => { rate?: number; ch: Float32Array[] }>();

self.onmessage = (e: MessageEvent<number | string>) => {
  if (typeof e.data === 'number') {
    rate = e.data;
    known = new Map(recipes(rate));
    return;
  }
  const o = known.get(e.data)?.();
  const ch = o?.ch ?? [];
  (postMessage as (m: unknown, t: Transferable[]) => void)({ name: e.data, rate: o?.rate ?? rate, ch }, ch.map((c) => c.buffer));
};
