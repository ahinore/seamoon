// What happens before the first picture: a bar that says how far it has come, and shaders compiled side by side.

const wait = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
/** Lets the browser show what has changed before work holds it up again. A page in the background draws no frames. */
const shown = () => Promise.race([new Promise<void>((r) => requestAnimationFrame(() => setTimeout(r, 0))), wait(120)]);

/** Share of the bar at which each stage begins. */
const STAGES = {
  data: [0.0, 0.12, 'データを読み込んでいます'],
  plan: [0.12, 0.2, '描画の準備をしています'],
  shaders: [0.2, 0.75, '描画プログラムを用意しています'],
  engine: [0.75, 0.85, '地球と月を組み立てています'],
  world: [0.85, 1.0, 'まわりの景色を作っています'],
} as const;

export class Loading {
  private box = document.getElementById('loading')!;
  private bar = document.getElementById('loading-bar')!;
  private text = document.getElementById('loading-text')!;
  private done = 0;
  over = false;

  /** `part`: how much of this stage is behind us, 0..1. */
  at(stage: keyof typeof STAGES, part = 0, note = '') {
    if (this.over) return;
    const [from, to, what] = STAGES[stage];
    // Never backwards
    this.done = Math.max(this.done, from + (to - from) * Math.min(Math.max(part, 0), 1));
    const percent = Math.round(this.done * 100);
    this.bar.style.transform = `scaleX(${this.done})`;
    this.box.setAttribute('aria-valuenow', String(percent));
    this.text.textContent = `${what}${note ? `（${note}）` : ''}　${percent}%`;
  }

  /** As `at`, for work that holds the page up. */
  async before(stage: keyof typeof STAGES, part = 0) {
    this.at(stage, part);
    await shown();
  }

  end() {
    if (this.over) return;
    this.over = true;
    this.box.classList.add('gone');
    setTimeout(() => this.box.remove(), 900);
  }
}

/** Fetches the simulator and tells how much has come. `size`: about how many bytes there are, unpacked. */
export async function fetchWasm(url: string, size: number, tell: (part: number) => void): Promise<Response> {
  const answer = await fetch(url);
  // The answer itself goes on untouched, or the browser would not keep the compiled code; a copy is counted
  const copy = answer.ok ? answer.clone().body?.getReader() : undefined;
  void (async () => {
    for (let got = 0; copy; ) {
      const { done, value } = await copy.read();
      if (done) break;
      tell((got += value.length) / size);
    }
  })().catch(() => {});
  return answer;
}

type Source = { type: number; src: string };
type Made = { prog: WebGLProgram; shaders: WebGLShader[] };

/** WebGL2 links programs one after the other if each is asked for its outcome at once, which took twenty seconds on a first visit.
 *  So the simulator is started once with a context that draws nothing and only hands on the programs; the browser compiles
 *  them side by side, and the real start finds them ready. Whatever goes wrong here is left to the ordinary way. */
export async function compileAhead(canvas: HTMLCanvasElement, rehearse: () => void, tell: (done: number, all: number) => void): Promise<void> {
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, depth: false, stencil: false, powerPreference: 'high-performance' });
  const side = gl?.getExtension('KHR_parallel_shader_compile');
  if (!gl || !side) return;
  const proto = WebGL2RenderingContext.prototype;
  const ready = new Map<string, Made[]>();
  const all: Made[] = [];
  let vs = '', fs = '';
  const make = (): Made => {
    const prog = proto.createProgram.call(gl)!;
    const shaders = [[gl.VERTEX_SHADER, vs] as const, [gl.FRAGMENT_SHADER, fs] as const].map(([type, src]) => {
      const s = proto.createShader.call(gl, type)!;
      proto.shaderSource.call(gl, s, src);
      proto.compileShader.call(gl, s);
      proto.attachShader.call(gl, prog, s);
      return s;
    });
    proto.linkProgram.call(gl, prog);
    const made = { prog, shaders };
    all.push(made);
    return made;
  };
  const key = () => `${vs}\n//\n${fs}`;
  // Shaders are only taken down; a program is asked for when both of its shaders are known (`link_program`)
  const shaders = {
    createShader: (type: number): Source => ({ type, src: '' }),
    shaderSource: (s: Source, src: string) => {
      s.src = src;
      if (s.type === gl.VERTEX_SHADER) vs = src;
      else fs = src;
    },
    compileShader: () => {},
    getShaderParameter: () => true,
    getShaderInfoLog: () => '',
    attachShader: () => {},
    deleteShader: () => {},
    linkProgram: () => {},
  };
  const dry: Record<string, unknown> = {
    ...shaders,
    createProgram: () => {
      const made = make(), k = key();
      ready.set(k, [...(ready.get(k) ?? []), made]);
      return made.prog;
    },
    getProgramParameter: () => true,
    getUniformBlockIndex: () => 0,
    getAttribLocation: () => 0,
    checkFramebufferStatus: () => gl.FRAMEBUFFER_COMPLETE,
    getError: () => 0,
    isContextLost: () => false,
    getUniformLocation: () => ({}),
    getExtension: (n: string) => gl.getExtension(n),
    getParameter: (n: number) => gl.getParameter(n),
    getSupportedExtensions: () => gl.getSupportedExtensions(),
  };
  const stage = new Proxy(gl, {
    get(_, name: string) {
      if (name in dry) return dry[name];
      const v = (gl as unknown as Record<string, unknown>)[name];
      return (dry[name] = typeof v !== 'function' ? v : /^(create|fenceSync)/.test(name) ? () => ({}) : () => null);
    },
  });
  Object.defineProperty(canvas, 'getContext', { configurable: true, value: () => stage });
  try {
    rehearse();
  } catch (e) {
    console.warn('Shaders are compiled one by one:', e);
  } finally {
    delete (canvas as { getContext?: unknown }).getContext;
  }
  for (let left = all.length; left > 0; ) {
    left = all.filter((m) => !gl.getProgramParameter(m.prog, side.COMPLETION_STATUS_KHR)).length;
    tell(all.length - left, all.length);
    if (left) await wait(60);
  }
  Object.assign(gl, shaders, {
    createProgram: () => {
      const made = ready.get(key())?.pop() ?? make();
      const at = all.indexOf(made);
      // What a shader had to complain about is asked of its program
      if (at >= 0) all.splice(at, 1);
      if (!proto.getProgramParameter.call(gl, made.prog, gl.LINK_STATUS)) console.error(made.shaders.map((s) => proto.getShaderInfoLog.call(gl, s)).join('\n'));
      for (const s of made.shaders) proto.deleteShader.call(gl, s);
      return made.prog;
    },
  });
}
