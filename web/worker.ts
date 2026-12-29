// Builds terrain tiles and city cells with a second instance of the same WASM module, off the main thread.
import init, { plain_towns, run_job } from './pkg/seamoon_web.js';

const ready = init();

self.onmessage = async (e: MessageEvent<{ job: Uint32Array; mobile: boolean } | 'plain' | null>) => {
  try {
    await ready;
    if (e.data === 'plain') {
      plain_towns();
      return;
    }
    if (!e.data) {
      postMessage(null);
      return;
    }
    const bytes: Uint8Array = run_job(e.data.job, e.data.mobile);
    (postMessage as (m: unknown, t: Transferable[]) => void)({ job: e.data.job, bytes }, [bytes.buffer]);
  } catch (err) {
    postMessage({ error: String(err) });
  }
};
