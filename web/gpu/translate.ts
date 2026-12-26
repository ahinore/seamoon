// Turns the simulator's GLSL (ES 3.00) into WGSL, so that both renderers share one set of shaders.
// It knows what these shaders use, not the whole language: no structs, no switch, no assignments inside expressions.

type Expr = { k: string; v?: string; a?: Expr; b?: Expr; c?: Expr; args?: Expr[]; t?: string };
type Stmt = { k: string; [x: string]: any };
type Decl = { name: string; type: string; count: number; init?: Expr; isConst?: boolean; dir?: string };
type Func = { name: string; type: string; params: Decl[]; body: Stmt[]; id: string; code?: string; slopes?: boolean };

export interface Uniform { name: string; type: string; count: number; at: number }
export interface Sampler { name: string; type: string; vertex: boolean; fragment: boolean }
export interface Program {
  vs: string; fs: string;
  uniforms: Map<string, Uniform>; size: number;
  blocks: string[]; samplers: Sampler[];
  attributes: Map<number, string>;
  /** How many colours the fragment shader writes. */
  outs: number;
  points: boolean;
}

const VEC: Record<string, [string, number]> = {
  float: ['float', 1], int: ['int', 1], uint: ['uint', 1], bool: ['bool', 1],
  vec2: ['float', 2], vec3: ['float', 3], vec4: ['float', 4], ivec2: ['int', 2], ivec3: ['int', 3], ivec4: ['int', 4],
  uvec2: ['uint', 2], uvec3: ['uint', 3], uvec4: ['uint', 4], bvec2: ['bool', 2], bvec3: ['bool', 3], bvec4: ['bool', 4],
};
const SCALAR: Record<string, string> = { float: 'f32', int: 'i32', uint: 'u32', bool: 'bool' };
const vecOf = (base: string, n: number) => (n === 1 ? base : ({ float: 'vec', int: 'ivec', uint: 'uvec', bool: 'bvec' } as any)[base] + n);
const isMat = (t: string) => /^mat[234]$/.test(t);
const isTex = (t: string) => t.startsWith('sampler');
const TEX: Record<string, string> = {
  sampler2D: 'texture_2d<f32>', sampler3D: 'texture_3d<f32>', sampler2DArray: 'texture_2d_array<f32>', sampler2DArrayShadow: 'texture_depth_2d_array',
};
const typeOf = (t: string): string => {
  const m = t.match(/^(\w+)\[(\d+)\]$/);
  if (m) return `array<${typeOf(m[1])}, ${m[2]}>`;
  if (isMat(t)) return `mat${t[3]}x${t[3]}f`;
  const v = VEC[t];
  if (!v) throw new Error('type ' + t);
  return v[1] === 1 ? SCALAR[v[0]] : `vec${v[1]}<${SCALAR[v[0]]}>`;
};

// ---- Reading ----

function prepare(src: string): string {
  src = src.replace(/\/\*[\s\S]*?\*\//g, ' ').replace(/\/\/.*/g, '');
  const defs = new Map<string, { args?: string[]; body: string }>();
  const out: string[] = [];
  const live = [true];
  for (const line of src.split('\n')) {
    const d = line.match(/^\s*#\s*(\w+)\s*(.*)$/);
    if (d) {
      const [, what, rest] = d;
      if (what === 'ifdef') live.push(live[live.length - 1] && defs.has(rest.trim()));
      else if (what === 'ifndef') live.push(live[live.length - 1] && !defs.has(rest.trim()));
      else if (what === 'else') { const was = live.pop()!; live.push(live[live.length - 1] && !was); }
      else if (what === 'endif') live.pop();
      else if (what === 'define' && live[live.length - 1]) {
        const m = rest.match(/^(\w+)(?:\(([^)]*)\))?\s*(.*)$/)!;
        defs.set(m[1], { args: m[2]?.split(',').map((x) => x.trim()), body: m[3] });
      } else if (!['version', 'define', 'extension'].includes(what)) throw new Error('#' + what);
      continue;
    }
    if (live[live.length - 1]) out.push(line);
  }
  let text = out.join('\n');
  for (const [name, d] of defs) {
    if (!d.args) { if (d.body) text = text.replace(new RegExp(`\\b${name}\\b`, 'g'), d.body); continue; }
    for (let at; (at = text.search(new RegExp(`\\b${name}\\(`))) >= 0; ) {
      let i = at + name.length + 1, depth = 1, from = i;
      const args: string[] = [];
      for (; depth; i++) {
        const c = text[i];
        if (c === '(') depth++;
        else if (c === ')') { if (!--depth) args.push(text.slice(from, i)); }
        else if (c === ',' && depth === 1) { args.push(text.slice(from, i)); from = i + 1; }
      }
      text = text.slice(0, at) + d.body.replace(/\b\w+\b/g, (w) => { const n = d.args!.indexOf(w); return n < 0 ? w : args[n]; }) + text.slice(i);
    }
  }
  return text;
}

const BINARY: Record<string, number> = {
  '||': 1, '^^': 2, '&&': 3, '|': 4, '^': 5, '&': 6, '==': 7, '!=': 7, '<': 8, '>': 8, '<=': 8, '>=': 8, '<<': 9, '>>': 9, '+': 10, '-': 10, '*': 11, '/': 11, '%': 11,
};
const QUALIFIERS = new Set(['highp', 'mediump', 'lowp', 'smooth', 'invariant', 'precise', 'centroid']);

class Reader {
  toks: string[]; i = 0;
  uniforms: Decl[] = []; ins: (Decl & { loc: number; flat: boolean })[] = []; outs: (Decl & { loc: number; flat: boolean })[] = [];
  blocks: { name: string; members: Decl[] }[] = [];
  globals: Decl[] = []; funcs: Func[] = [];

  constructor(src: string) {
    this.toks = prepare(src).match(/(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][-+]?\d+)?f?|0[xX][\da-fA-F]+u?|\d+u?|[A-Za-z_]\w*|<<=|>>=|\+\+|--|<<|>>|[-+*/%<>=!&|^]=|&&|\|\||\^\^|\S/g) ?? [];
    while (this.i < this.toks.length) this.top();
  }

  peek(n = 0) { return this.toks[this.i + n]; }
  next() { return this.toks[this.i++]; }
  skip(t: string) { if (this.peek() !== t) return false; this.i++; return true; }
  want(t: string) { if (!this.skip(t)) throw new Error(`expected ${t} but found ${this.toks.slice(this.i - 6, this.i + 4).join(' ')}`); }
  plain() { while (QUALIFIERS.has(this.peek())) this.i++; }
  /** `[3]` or `[]` after a type or a name; 0 without. */
  size() { if (!this.skip('[')) return 0; if (this.skip(']')) return -1; const n = +this.next(); this.want(']'); return n; }

  top() {
    if (this.skip(';')) return;
    if (this.skip('precision')) { while (this.next() !== ';'); return; }
    let loc = -1, flat = false, dir = '', isConst = false;
    for (;; ) {
      this.plain();
      if (this.skip('layout')) {
        this.want('(');
        while (!this.skip(')')) { if (this.next() === 'location') { this.want('='); loc = +this.next(); } }
      } else if (this.skip('flat')) flat = true;
      else if (this.skip('const')) isConst = true;
      else if (['uniform', 'in', 'out'].includes(this.peek())) dir = this.next();
      else break;
    }
    const type = this.next();
    if (dir === 'uniform' && this.peek() === '{') {
      this.i++;
      const members: Decl[] = [];
      while (!this.skip('}')) {
        this.plain();
        const t = this.next();
        do { const name = this.next(); members.push({ name, type: t, count: this.size() }); } while (this.skip(','));
        this.want(';');
      }
      this.want(';');
      this.blocks.push({ name: type, members });
      return;
    }
    const typeSize = this.size();
    const name = this.next();
    if (this.skip('(')) {
      const params: Decl[] = [];
      while (!this.skip(')')) {
        let d = 'in';
        for (;; ) { this.plain(); if (this.skip('const')) continue; if (['in', 'out', 'inout'].includes(this.peek())) d = this.next(); else break; }
        const t = this.next();
        if (t === 'void') continue;
        params.push({ type: t, name: this.next(), count: this.size(), dir: d });
        this.skip(',');
      }
      if (this.skip(';')) return;
      this.funcs.push({ name, type, params, body: this.block(), id: '' });
      return;
    }
    this.i--;
    do {
      const one = this.next();
      const d: Decl = { name: one, type, count: this.size() || typeSize, isConst };
      if (this.skip('=')) d.init = this.expr();
      if (dir === 'uniform') this.uniforms.push(d);
      else if (dir === 'in') this.ins.push({ ...d, loc, flat });
      else if (dir === 'out') this.outs.push({ ...d, loc, flat });
      else this.globals.push(d);
    } while (this.skip(','));
    this.want(';');
  }

  block(): Stmt[] {
    this.want('{');
    const out: Stmt[] = [];
    while (!this.skip('}')) out.push(this.stmt());
    return out;
  }

  isDecl() {
    let n = 0;
    while (QUALIFIERS.has(this.peek(n)) || this.peek(n) === 'const') n++;
    return (this.peek(n) in VEC || isMat(this.peek(n))) && (/^[A-Za-z_]/.test(this.peek(n + 1)) || (this.peek(n + 1) === '[' && /^[A-Za-z_]/.test(this.peek(n + (this.peek(n + 2) === ']' ? 3 : 4)))));
  }

  decl(): Stmt {
    let isConst = false;
    for (;; ) { this.plain(); if (this.skip('const')) isConst = true; else break; }
    const type = this.next(), typeSize = this.size(), list: Decl[] = [];
    do {
      const d: Decl = { name: this.next(), type, count: this.size() || typeSize, isConst };
      if (this.skip('=')) d.init = this.expr();
      list.push(d);
    } while (this.skip(','));
    return { k: 'decl', list };
  }

  /** An assignment, `i++` or a call. */
  act(): Stmt {
    const a = this.expr();
    const op = this.peek();
    if (/^([-+*/%&|^]|<<|>>)?=$/.test(op)) { this.i++; return { k: 'set', to: a, op: op.slice(0, -1), from: this.expr() }; }
    return { k: 'do', e: a };
  }

  stmt(): Stmt {
    const t = this.peek();
    if (t === '{') return { k: 'block', body: this.block() };
    if (this.skip(';')) return { k: 'block', body: [] };
    if (this.skip('if')) {
      this.want('(');
      const c = this.expr();
      this.want(')');
      const yes = this.stmt();
      return { k: 'if', c, yes, no: this.skip('else') ? this.stmt() : null };
    }
    if (this.skip('for')) {
      this.want('(');
      const init = this.peek() === ';' ? null : this.isDecl() ? this.decl() : this.act();
      this.want(';');
      const c = this.peek() === ';' ? null : this.expr();
      this.want(';');
      const step = this.peek() === ')' ? null : this.act();
      this.want(')');
      return { k: 'for', init, c, step, body: this.stmt() };
    }
    if (this.skip('while')) { this.want('('); const c = this.expr(); this.want(')'); return { k: 'for', init: null, c, step: null, body: this.stmt() }; }
    if (t === 'return' || t === 'break' || t === 'continue' || t === 'discard') {
      this.i++;
      const e = this.peek() === ';' ? null : this.expr();
      this.want(';');
      return { k: t, e };
    }
    const s = this.isDecl() ? this.decl() : this.act();
    this.want(';');
    return s;
  }

  expr(): Expr {
    const c = this.binary(0);
    if (!this.skip('?')) return c;
    const a = this.expr();
    this.want(':');
    return { k: '?', c, a, b: this.expr() };
  }

  binary(min: number): Expr {
    let a = this.unary();
    for (;; ) {
      const op = this.peek(), p = BINARY[op];
      if (!p || p <= min) return a;
      this.i++;
      a = { k: 'bin', v: op, a, b: this.binary(p) };
    }
  }

  unary(): Expr {
    const t = this.peek();
    if (['-', '+', '!', '~', '++', '--'].includes(t)) { this.i++; const a = this.unary(); return t.length > 1 ? { k: 'step', v: t, a } : { k: 'un', v: t, a }; }
    let e = this.first();
    for (;; ) {
      if (this.skip('.')) e = { k: 'dot', a: e, v: this.next() };
      else if (this.skip('[')) { const b = this.expr(); this.want(']'); e = { k: 'at', a: e, b }; }
      else if (this.peek() === '++' || this.peek() === '--') e = { k: 'step', v: this.next(), a: e };
      else return e;
    }
  }

  first(): Expr {
    const t = this.next();
    if (t === '(') { const e = this.expr(); this.want(')'); return e; }
    if (/^[\d.]/.test(t)) return { k: 'num', v: t };
    if (t === 'true' || t === 'false') return { k: 'bool', v: t };
    let array = -2;
    if (this.peek() === '[' && t in VEC) array = this.size();
    if (this.skip('(')) {
      const args: Expr[] = [];
      while (!this.skip(')')) { args.push(this.expr()); this.skip(','); }
      return { k: array > -2 ? 'list' : 'call', v: t, args };
    }
    return { k: 'id', v: t };
  }
}

// ---- Writing ----

const HELPERS: Record<string, string> = {
  mod: 'fn x_mod(a: T, b: T) -> T { return a - b * floor(a / b); }',
  smoothstep: 'fn x_smoothstep(a: T, b: T, x: T) -> T { let t = clamp((x - a) / (b - a), T(0.0), T(1.0)); return t * t * (3.0 - 2.0 * t); }',
};
const RENAMED: Record<string, string> = {
  inversesqrt: 'inverseSqrt', dFdx: 'dpdx', dFdy: 'dpdy', faceforward: 'faceForward', roundEven: 'round',
};
/** Built-ins whose arguments all have the type of the result, so that a lone number has to be spread. */
const EVEN = new Set(['min', 'max', 'clamp', 'mod', 'smoothstep', 'step', 'mix', 'pow', 'atan']);
const SAME = new Set([
  ...EVEN, 'abs', 'sign', 'floor', 'ceil', 'fract', 'round', 'roundEven', 'trunc', 'sqrt', 'inversesqrt', 'exp', 'exp2', 'log', 'log2', 'sin', 'cos', 'tan', 'asin', 'acos', 'sinh', 'cosh', 'tanh',
  'normalize', 'reflect', 'refract', 'faceforward', 'cross', 'dFdx', 'dFdy', 'fwidth', 'radians', 'degrees', 'fma', 'transpose',
]);
const COMPARE: Record<string, string> = { lessThan: '<', lessThanEqual: '<=', greaterThan: '>', greaterThanEqual: '>=', equal: '==', notEqual: '!=' };

class Writer {
  r: Reader; vertex: boolean; blocksAll: string[]; samplersAll: Sampler[];
  usedUniforms = new Set<string>(); usedBlocks = new Set<string>();
  usedGlobals = new Set<string>(); globalCode: string[] = [];
  helpers = new Map<string, string>(); funcCode: string[] = [];
  scopes: Map<string, { type: string; code: string; ptr?: boolean }>[] = [];
  pre: string[] = []; temps = 0; now: Func | null = null; slopes = false;

  constructor(r: Reader, vertex: boolean) {
    this.r = r; this.vertex = vertex; this.blocksAll = []; this.samplersAll = [];
    // Overloads need names of their own
    const seen = new Map<string, number>();
    for (const f of r.funcs) { const n = seen.get(f.name) ?? 0; seen.set(f.name, n + 1); f.id = `f_${f.name}${n ? '_' + n : ''}`; }
  }

  temp() { return `t_${this.temps++}`; }

  look(name: string): { type: string; code: string; ptr?: boolean } {
    for (let i = this.scopes.length - 1; i >= 0; i--) { const f = this.scopes[i].get(name); if (f) return f; }
    const full = (d: Decl) => (d.count > 0 ? `${d.type}[${d.count}]` : d.type);
    const u = this.r.uniforms.find((x) => x.name === name);
    if (u) { this.usedUniforms.add(name); return isTex(u.type) ? { type: u.type, code: `T_${name}` } : { type: full(u), code: `U.${name}_` }; }
    for (const b of this.r.blocks) { const m = b.members.find((x) => x.name === name); if (m) { this.usedBlocks.add(b.name); return { type: full(m), code: `B_${b.name}.${name}_` }; } }
    const g = this.r.globals.find((x) => x.name === name);
    if (g) {
      if (g.count === -1) g.count = g.init!.args!.length;
      if (!this.usedGlobals.has(name)) {
        this.usedGlobals.add(name);
        const init = g.init ? ` = ${this.expr(g.init).code}` : '';
        this.globalCode.push(`${g.isConst ? 'const' : 'var<private>'} g_${name}: ${typeOf(full(g))}${init};`);
      }
      return { type: full(g), code: `g_${name}` };
    }
    for (const v of [...this.r.ins, ...this.r.outs]) if (v.name === name) return { type: v.type, code: `v_${name}` };
    const own: Record<string, string> = { gl_Position: 'vec4', gl_PointSize: 'float', gl_PointCoord: 'vec2', gl_FragCoord: 'vec4', gl_FragDepth: 'float', gl_FrontFacing: 'bool', gl_VertexID: 'int', gl_InstanceID: 'int' };
    if (own[name]) return { type: own[name], code: name };
    throw new Error('unknown name ' + name);
  }

  helper(name: string, t: string) {
    const T = typeOf(t), id = `x_${name}_${t}`;
    this.helpers.set(id, HELPERS[name].replace(`x_${name}`, id).replace(/\bT\b/g, T));
    return id;
  }

  /** Runs `make` with a statement list of its own and says whether it took slopes between pixels. */
  apart<R>(make: () => R): { out: R; pre: string[]; slopes: boolean } {
    const [pre, slopes] = [this.pre, this.slopes];
    this.pre = []; this.slopes = false;
    const out = make();
    const r = { out, pre: this.pre, slopes: this.slopes };
    this.pre = pre; this.slopes = slopes || r.slopes;
    return r;
  }

  spread(e: { code: string; type: string }, t: string) {
    return e.type === t || VEC[t]?.[1] === 1 || !VEC[t] ? e.code : VEC[e.type]?.[1] === 1 ? `${typeOf(t)}(${e.code})` : e.code;
  }

  expr(e: Expr): { code: string; type: string } {
    switch (e.k) {
      case 'num': {
        const v = e.v!;
        if (/^0[xX]/.test(v) || /^\d+u?$/.test(v)) return v.endsWith('u') ? { code: v, type: 'uint' } : { code: v + 'i', type: 'int' };
        let s = v.replace(/f$/, '');
        if (s.startsWith('.')) s = '0' + s;
        return { code: s.replace(/\.(?=$|[eE])/, '.0'), type: 'float' };
      }
      case 'bool': return { code: e.v!, type: 'bool' };
      case 'id': { const f = this.look(e.v!); return { code: f.ptr ? `(*${f.code})` : f.code, type: f.type }; }
      case 'un': {
        const a = this.expr(e.a!);
        return e.v === '+' ? a : { code: `(${e.v}${a.code})`, type: a.type };
      }
      case 'dot': {
        const a = this.expr(e.a!);
        const n = e.v!.length, base = VEC[a.type][0];
        return { code: `${a.code}.${e.v!.replace(/[stpq]/g, (c) => 'xyzw'['stpq'.indexOf(c)])}`, type: vecOf(base, n) };
      }
      case 'at': {
        const a = this.expr(e.a!), b = this.expr(e.b!);
        const t = a.type.includes('[') ? a.type.slice(0, a.type.indexOf('[')) : isMat(a.type) ? 'vec' + a.type[3] : VEC[a.type][0];
        return { code: `${a.code}[${b.code}]`, type: t };
      }
      case '?': {
        const c = this.expr(e.c!);
        const a = this.apart(() => this.expr(e.a!)), b = this.apart(() => this.expr(e.b!));
        const t = a.out.type, dear = /\bf_|texture/.test(a.out.code + b.out.code);
        if (!a.pre.length && !b.pre.length && VEC[t] && (!dear || a.slopes || b.slopes || !this.now)) return { code: `select(${b.out.code}, ${a.out.code}, ${c.code})`, type: t };
        const v = this.temp();
        this.pre.push(`var ${v}: ${typeOf(t)};`, `if (${c.code}) {`, ...a.pre, `${v} = ${a.out.code};`, '} else {', ...b.pre, `${v} = ${b.out.code};`, '}');
        return { code: v, type: t };
      }
      case 'bin': return this.binary(e);
      case 'list': {
        const args = e.args!.map((x) => this.expr(x).code);
        return { code: `array<${typeOf(e.v!)}, ${args.length}>(${args.join(', ')})`, type: `${e.v}[${args.length}]` };
      }
      case 'call': return this.call(e);
    }
    throw new Error('expression ' + e.k);
  }

  binary(e: Expr): { code: string; type: string } {
    const op = e.v!;
    const a = this.expr(e.a!);
    if (op === '&&' || op === '||') {
      const b = this.apart(() => this.expr(e.b!));
      if (!b.pre.length) return { code: `(${a.code} ${op} ${b.out.code})`, type: 'bool' };
      const v = this.temp();
      this.pre.push(`var ${v} = ${a.code};`, `if (${op === '&&' ? '' : '!'}${v}) {`, ...b.pre, `${v} = ${b.out.code};`, '}');
      return { code: v, type: 'bool' };
    }
    const b = this.expr(e.b!);
    return this.join(op, a, b);
  }

  join(op: string, a: { code: string; type: string }, b: { code: string; type: string }): { code: string; type: string } {
    if (op === '^^') return { code: `(${a.code} != ${b.code})`, type: 'bool' };
    if (op === '==' || op === '!=') {
      const c = `(${a.code} ${op} ${b.code})`;
      return { code: VEC[a.type][1] === 1 ? c : `${op === '==' ? 'all' : 'any'}${c}`, type: 'bool' };
    }
    if (/^[<>]=?$/.test(op)) return { code: `(${a.code} ${op} ${b.code})`, type: 'bool' };
    if (op === '<<' || op === '>>') {
      const n = VEC[a.type][1], u = n === 1 ? 'u32' : `vec${n}<u32>`;
      return { code: `(${a.code} ${op} ${u}(${b.code}))`, type: a.type };
    }
    let type = a.type;
    if (isMat(a.type) || isMat(b.type)) type = isMat(a.type) && isMat(b.type) ? a.type : VEC[a.type]?.[1] === 1 ? b.type : VEC[b.type]?.[1] === 1 ? a.type : isMat(a.type) ? b.type : a.type;
    else {
      if (VEC[a.type][0] !== VEC[b.type][0]) throw new Error(`${a.type} ${op} ${b.type}: ${a.code} ${op} ${b.code}`);
      if (VEC[b.type][1] > VEC[a.type][1]) type = b.type;
    }
    if (/[&|^]/.test(op)) return { code: `(${this.spread(a, type)} ${op} ${this.spread(b, type)})`, type };
    return { code: `(${a.code} ${op} ${b.code})`, type };
  }

  construct(t: string, args: { code: string; type: string }[]): string {
    if (isMat(t)) {
      const n = +t[3];
      if (args.length === 1 && isMat(args[0].type)) return `${typeOf(t)}(${[...Array(n)].map((_, i) => `${args[0].code}[${i}]${args[0].type === t ? '' : '.' + 'xyzw'.slice(0, n)}`).join(', ')})`;
      if (args.length === 1) return `${typeOf(t)}(${[...Array(n * n)].map((_, i) => (i % (n + 1) ? '0.0' : args[0].code)).join(', ')})`;
      return `${typeOf(t)}(${args.map((x) => x.code).join(', ')})`;
    }
    const [base, n] = VEC[t];
    if (args.length === 1) {
      const [ab, an] = VEC[args[0].type];
      let c = args[0].code;
      if (an > n) c = `${c}.${'xyzw'.slice(0, n)}`;
      return ab === base && (an === n || an > n) ? c : `${typeOf(t)}(${c})`;
    }
    // Each part is turned into the right kind by itself; the last one may be longer than needed
    let have = 0;
    const parts = args.map((x) => {
      const [ab, an] = VEC[x.type], k = Math.min(an, n - have);
      have += k;
      const c = k < an ? `${x.code}.${'xyzw'.slice(0, k)}` : x.code;
      return ab === base ? c : `${typeOf(vecOf(base, k))}(${c})`;
    });
    return `${typeOf(t)}(${parts.join(', ')})`;
  }

  texture(e: Expr): { code: string; type: string } {
    const name = e.v!;
    const s = this.look(e.args![0].v!);
    const smp = s.code.startsWith('T_') ? 'S_' + s.code.slice(2) : s.code + '_s';
    const a = e.args!.slice(1).map((x) => this.expr(x));
    const own = (id: string, code: string) => { this.helpers.set(id, code); return id; };
    if (name === 'textureSize') return { code: `vec${s.type === 'sampler2D' || s.type.includes('Array') ? 2 : 3}<i32>(textureDimensions(${s.code}, ${a[0].code}))`, type: s.type === 'sampler2D' ? 'ivec2' : 'ivec3' };
    if (name === 'texelFetch') return { code: s.type === 'sampler2DArray' ? `${own('x_fetch', 'fn x_fetch(t: texture_2d_array<f32>, p: vec3i, l: i32) -> vec4f { return textureLoad(t, p.xy, p.z, l); }')}(${s.code}, ${a[0].code}, ${a[1].code})` : `textureLoad(${s.code}, ${a[0].code}, ${a[1].code})`, type: 'vec4' };
    if (s.type === 'sampler2DArrayShadow') return { code: `${own('x_shade', 'fn x_shade(t: texture_depth_2d_array, s: sampler_comparison, p: vec4f) -> f32 { return textureSampleCompareLevel(t, s, p.xy, i32(p.z + 0.5), p.w); }')}(${s.code}, ${smp}, ${a[0].code})`, type: 'float' };
    const array = s.type === 'sampler2DArray';
    const kind = name === 'textureLod' || (name === 'texture' && this.vertex) ? 'Level' : name === 'textureGrad' ? 'Grad' : a.length > 1 ? 'Bias' : '';
    const rest = name === 'texture' && this.vertex ? ['0.0'] : a.slice(1).map((x) => x.code);
    if (kind === '' || kind === 'Bias') this.slopes = true;
    if (!array) return { code: `textureSample${kind}(${[s.code, smp, a[0].code, ...rest].join(', ')})`, type: 'vec4' };
    const more = kind === 'Grad' ? ', a: vec2f, b: vec2f' : kind ? ', a: f32' : '', pass = kind === 'Grad' ? ', a, b' : kind ? ', a' : '';
    const id = own(`x_array${kind}`, `fn x_array${kind}(t: texture_2d_array<f32>, s: sampler, p: vec3f${more}) -> vec4f { return textureSample${kind}(t, s, p.xy, i32(max(p.z, 0.0) + 0.5)${pass}); }`);
    return { code: `${id}(${[s.code, smp, a[0].code, ...rest].join(', ')})`, type: 'vec4' };
  }

  call(e: Expr): { code: string; type: string } {
    const name = e.v!;
    if (name.startsWith('texture') || name === 'texelFetch') return this.texture(e);
    if (name in VEC || isMat(name)) return { code: this.construct(name, e.args!.map((x) => this.expr(x))), type: name };
    const own = this.r.funcs.filter((f) => f.name === name);
    if (own.length) return this.callOwn(e, own);
    const a = e.args!.map((x) => this.expr(x)), codes = a.map((x) => x.code);
    if (name in COMPARE) return { code: `(${codes.join(` ${COMPARE[name]} `)})`, type: vecOf('bool', VEC[a[0].type][1]) };
    if (name === 'not') return { code: `(!${codes[0]})`, type: a[0].type };
    if (name === 'any' || name === 'all') return { code: `${name}(${codes[0]})`, type: 'bool' };
    if (name === 'length' || name === 'distance' || name === 'dot') return { code: `${name}(${codes.join(', ')})`, type: 'float' };
    if (name === 'floatBitsToUint') return { code: `bitcast<${typeOf(vecOf('uint', VEC[a[0].type][1]))}>(${codes[0]})`, type: vecOf('uint', VEC[a[0].type][1]) };
    if (name === 'uintBitsToFloat') return { code: `bitcast<${typeOf(vecOf('float', VEC[a[0].type][1]))}>(${codes[0]})`, type: vecOf('float', VEC[a[0].type][1]) };
    if (!SAME.has(name)) throw new Error('unknown function ' + name);
    if (/^dFd|fwidth/.test(name)) this.slopes = true;
    let type = a[0].type;
    if (EVEN.has(name)) {
      for (const x of a) if (VEC[x.type][0] !== 'bool' && VEC[x.type][1] > VEC[type][1]) type = x.type;
      if (name === 'mix' && VEC[a[2].type][0] === 'bool') return { code: `select(${codes.join(', ')})`, type };
      const c = a.map((x) => this.spread(x, type));
      if (name === 'atan' && a.length === 2) return { code: `atan2(${c.join(', ')})`, type };
      return { code: `${HELPERS[name] ? this.helper(name, type) : name}(${c.join(', ')})`, type };
    }
    return { code: `${RENAMED[name] ?? name}(${codes.join(', ')})`, type };
  }

  callOwn(e: Expr, own: Func[]): { code: string; type: string } {
    const args = e.args!;
    // A texture stays a name; everything else is worked out first, to tell overloads apart by type
    const isT = args.map((x) => x.k === 'id' && isTex(this.look(x.v!).type));
    const a = args.map((x, i) => (isT[i] ? this.look(x.v!) : this.expr(x)));
    const f = own.length === 1 ? own[0] : own.find((g) => g.params.length === a.length && g.params.every((p, i) => p.type === a[i].type));
    if (!f || f.params.length !== a.length) throw new Error(`no ${e.v}(${a.map((x) => x.type).join(', ')})`);
    this.emit(f);
    if (f.slopes) this.slopes = true;
    const codes: string[] = [], after: string[] = [];
    f.params.forEach((p, i) => {
      if (isT[i]) { codes.push(a[i].code, a[i].code.startsWith('T_') ? 'S_' + a[i].code.slice(2) : a[i].code + '_s'); return; }
      if (p.type !== a[i].type) throw new Error(`${e.v}: ${p.name} is ${p.type}, not ${a[i].type}`);
      if (p.dir === 'in') { codes.push(a[i].code); return; }
      if (args[i].k === 'id') {
        const v = this.look(args[i].v!);
        if (v.ptr) { codes.push(v.code); return; }
        if (v.code.startsWith('l_')) { codes.push('&' + v.code); return; }
      }
      const t = this.temp();
      this.pre.push(`var ${t}: ${typeOf(p.type)}${p.dir === 'inout' ? ` = ${a[i].code}` : ''};`);
      codes.push('&' + t);
      after.push(...this.set(args[i], { code: t, type: p.type }));
    });
    const call = `${f.id}(${codes.join(', ')})`;
    if (f.type === 'void') { this.pre.push(call + ';', ...after); return { code: '', type: 'void' }; }
    // What a call changes must be there for the rest of the expression
    if (f.params.some((p) => p.dir !== 'in')) { const t = this.temp(); this.pre.push(`let ${t} = ${call};`, ...after); return { code: t, type: f.type }; }
    return { code: call, type: f.type };
  }

  set(to: Expr, from: { code: string; type: string }): string[] {
    if (to.k === 'dot' && to.v!.length > 1) {
      const a = this.expr(to.a!), t = this.temp();
      return [`let ${t} = ${this.spread(from, vecOf(VEC[a.type][0], to.v!.length))};`, ...[...to.v!].map((c, i) => `${a.code}.${c} = ${t}.${'xyzw'[i]};`)];
    }
    return [`${this.expr(to).code} = ${from.code};`];
  }

  // Statements

  block(list: Stmt[], out: string[]) {
    this.scopes.push(new Map());
    for (const s of list) this.stmt(s, out);
    this.scopes.pop();
  }

  body(s: Stmt, out: string[]) { this.block(s.k === 'block' ? s.body : [s], out); }

  flush(out: string[]) { out.push(...this.pre); this.pre = []; }

  stmt(s: Stmt, out: string[]) {
    switch (s.k) {
      case 'block': out.push('{'); this.block(s.body, out); out.push('}'); return;
      case 'decl':
        for (const d of s.list as Decl[]) {
          const init = d.init ? this.expr(d.init) : null;
          this.flush(out);
          if (d.count === -1) d.count = d.init!.args!.length;
          const type = d.count > 0 ? `${d.type}[${d.count}]` : d.type;
          if (init && init.type !== type) throw new Error(`${d.name} is ${type}, not ${init.type}`);
          this.scopes[this.scopes.length - 1].set(d.name, { type, code: `l_${d.name}` });
          out.push(`var l_${d.name}: ${typeOf(type)}${init ? ` = ${init.code}` : ''};`);
        }
        return;
      case 'set': {
        let v = this.expr(s.from);
        if (s.op) v = this.join(s.op, this.expr(s.to), v);
        const lines = this.set(s.to, v);
        this.flush(out);
        out.push(...lines);
        return;
      }
      case 'do': {
        const e = s.e as Expr;
        if (e.k === 'step') { out.push(`${this.expr(e.a!).code}${e.v};`); return; }
        const r = this.expr(e);
        this.flush(out);
        if (r.code && !r.code.startsWith('t_')) out.push(`_ = ${r.code};`);
        return;
      }
      case 'if': {
        const c = this.expr(s.c);
        this.flush(out);
        out.push(`if (${c.code}) {`);
        this.body(s.yes, out);
        if (s.no) { out.push('} else {'); this.body(s.no, out); }
        out.push('}');
        return;
      }
      case 'for': {
        this.scopes.push(new Map());
        out.push('{');
        if (s.init) this.stmt(s.init, out);
        const c = s.c ? this.expr(s.c) : null;
        const pre = this.pre;
        this.pre = [];
        const step: string[] = [];
        if (s.step) this.stmt(s.step, step);
        if (!pre.length && step.length <= 1) out.push(`for (; ${c?.code ?? ''}; ${(step[0] ?? '').replace(/;$/, '')}) {`);
        else { out.push('loop {', ...pre); if (c) out.push(`if (!${c.code}) { break; }`); }
        this.body(s.body, out);
        if (pre.length || step.length > 1) out.push('continuing {', ...step, '}');
        out.push('}', '}');
        this.scopes.pop();
        return;
      }
      case 'return': {
        if (!s.e) { out.push('return;'); return; }
        const e = this.expr(s.e);
        this.flush(out);
        out.push(`return ${e.code};`);
        return;
      }
      default: out.push(s.k + ';');
    }
  }

  emit(f: Func) {
    if (f.code !== undefined) return;
    f.code = '';
    const was = { scopes: this.scopes, pre: this.pre, now: this.now, slopes: this.slopes };
    this.scopes = [new Map()]; this.pre = []; this.now = f; this.slopes = false;
    const head: string[] = [], params = f.params.map((p) => {
      if (isTex(p.type)) { this.scopes[0].set(p.name, { type: p.type, code: `p_${p.name}` }); return `p_${p.name}: ${TEX[p.type]}, p_${p.name}_s: sampler`; }
      if (p.dir !== 'in') { this.scopes[0].set(p.name, { type: p.type, code: `p_${p.name}`, ptr: true }); return `p_${p.name}: ptr<function, ${typeOf(p.type)}>`; }
      this.scopes[0].set(p.name, { type: p.type, code: `l_${p.name}` });
      head.push(`var l_${p.name} = p_${p.name};`);
      return `p_${p.name}: ${typeOf(p.type)}`;
    });
    const out: string[] = [];
    this.block(f.body, out);
    if (f.type !== 'void' && f.body[f.body.length - 1]?.k !== 'return') out.push(`return ${typeOf(f.type)}();`);
    f.slopes = this.slopes;
    f.code = `fn ${f.id}(${params.join(', ')})${f.type === 'void' ? '' : ` -> ${typeOf(f.type)}`} {\n${[...head, ...out].join('\n')}\n}`;
    this.funcCode.push(f.code);
    this.scopes = was.scopes; this.pre = was.pre; this.now = was.now; this.slopes = was.slopes;
  }
}

// ---- Putting a program together ----

/** Size and alignment of a uniform. */
const LAYOUT: Record<string, [number, number]> = {
  float: [4, 4], int: [4, 4], uint: [4, 4], vec2: [8, 8], ivec2: [8, 8], vec3: [12, 16], ivec3: [12, 16], vec4: [16, 16], ivec4: [16, 16], mat2: [16, 8], mat3: [48, 16], mat4: [64, 16],
};

export function translate(vsSrc: string, fsSrc: string): Program {
  const V = new Reader(vsSrc), F = new Reader(fsSrc);
  const vw = new Writer(V, true), fw = new Writer(F, false);
  for (const w of [vw, fw]) w.emit(w.r.funcs.find((f) => f.name === 'main')!);
  const points = /\bgl_PointSize\b/.test(vsSrc);

  const uniforms = new Map<string, Uniform>(), samplers: Sampler[] = [], fields: string[] = ['x_view: vec4f'];
  let size = 16;
  for (const w of [vw, fw]) for (const u of w.r.uniforms) {
    if (!w.usedUniforms.has(u.name)) continue;
    if (isTex(u.type)) {
      let s = samplers.find((x) => x.name === u.name);
      if (!s) samplers.push((s = { name: u.name, type: u.type, vertex: false, fragment: false }));
      if (w === vw) s.vertex = true; else s.fragment = true;
      continue;
    }
    if (uniforms.has(u.name)) continue;
    const n = Math.max(u.count, 0);
    // In a list every item takes 16 bytes or more
    const [bytes, align] = n && LAYOUT[u.type][0] < 16 ? [16, 16] : LAYOUT[u.type];
    size = Math.ceil(size / align) * align;
    uniforms.set(u.name, { name: u.name, type: u.type, count: n, at: size });
    size += bytes * Math.max(n, 1);
    const T = typeOf(u.type);
    fields.push(`${u.name}_: ${n ? `array<${bytes === 16 && LAYOUT[u.type][0] < 16 ? 'vec4f' : T}, ${n}>` : T}`);
  }
  size = Math.ceil(size / 16) * 16;

  const blocks = [...new Set([...vw.usedBlocks, ...fw.usedBlocks])];
  const bindings = (w: Writer) => [
    `struct Uniforms { ${fields.join(', ')} }\n@group(0) @binding(0) var<uniform> U: Uniforms;`,
    ...blocks.map((b, i) => {
      const d = w.r.blocks.find((x) => x.name === b);
      return d && w.usedBlocks.has(b) ? `struct Block_${b} { ${d.members.map((m) => `${m.name}_: ${typeOf(m.count > 0 ? `${m.type}[${m.count}]` : m.type)}`).join(', ')} }\n@group(0) @binding(${i + 1}) var<uniform> B_${b}: Block_${b};` : '';
    }),
    ...samplers.map((s, i) => (w.usedUniforms.has(s.name) ? `@group(1) @binding(${i * 2}) var T_${s.name}: ${TEX[s.type]};\n@group(1) @binding(${i * 2 + 1}) var S_${s.name}: ${s.type.endsWith('Shadow') ? 'sampler_comparison' : 'sampler'};` : '')),
  ].join('\n');
  // Short arrays of small things are read out of wider items
  const narrow = (code: string) => {
    for (const u of uniforms.values()) if (u.count && LAYOUT[u.type][0] < 16) code = code.replace(new RegExp(`\\bU\\.${u.name}_\\[((?:[^\\[\\]]|\\[[^\\]]*\\])*)\\]`, 'g'), (m) => `${m}.${'xyz'.slice(0, LAYOUT[u.type][0] / 4)}`);
    return code;
  };
  const module = (w: Writer) => ['diagnostic(off, derivative_uniformity);', 'override FLIP: f32 = 1.0;', bindings(w), ...w.helpers.values(), ...w.globalCode, narrow(w.funcCode.join('\n'))].join('\n');

  // What the fragment shader wants, in its order; it reads zero where the vertex shader says nothing
  const pass = F.ins.filter((v) => V.outs.some((o) => o.name === v.name));
  const way = (v: { flat: boolean }) => (v.flat ? '@interpolate(flat, either) ' : '');
  const varyings = pass.map((v, i) => `@location(${i}) ${way(v)}${v.name}_: ${typeOf(v.type)}`);
  if (points) varyings.push(`@location(${pass.length}) x_point: vec2f`);
  const attributes = new Map(V.ins.map((a) => [a.loc, a.type] as [number, string]));

  const vs = `${module(vw)}
${V.ins.map((a) => `var<private> v_${a.name}: ${typeOf(a.type)};`).join('\n')}
${V.outs.map((a) => `var<private> v_${a.name}: ${typeOf(a.type)};`).join('\n')}
var<private> gl_Position: vec4f; var<private> gl_PointSize: f32; var<private> gl_VertexID: i32; var<private> gl_InstanceID: i32;
struct Out { @builtin(position) x_at: vec4f, ${varyings.join(', ')} }
@vertex fn vmain(@builtin(vertex_index) x_v: u32, @builtin(instance_index) x_i: u32${V.ins.map((a) => `, @location(${a.loc}) a_${a.name}: ${typeOf(a.type)}`).join('')}) -> Out {
${V.ins.map((a) => `v_${a.name} = a_${a.name};`).join(' ')}
gl_VertexID = i32(${points ? 'x_i' : 'x_v'}); gl_InstanceID = i32(x_i);
f_main();
var o: Out;
${pass.map((v) => `o.${v.name}_ = v_${v.name};`).join(' ')}
${points ? 'let c = vec2f(f32(x_v & 1u), f32(x_v >> 1u));\ngl_Position += vec4f((c * 2.0 - 1.0) * gl_PointSize / U.x_view.xy * gl_Position.w, 0.0, 0.0);\no.x_point = vec2f(c.x, 1.0 - c.y);' : ''}
o.x_at = vec4f(gl_Position.x, -FLIP * gl_Position.y, gl_Position.zw);
return o;
}`;
  F.outs.forEach((o) => { if (o.loc < 0) o.loc = 0; });
  const outs = Math.max(0, ...F.outs.map((o) => o.loc + 1)), deep = fw.funcCode.join('').includes('gl_FragDepth');
  const fs = `${module(fw)}
${[...F.ins, ...F.outs].map((a) => `var<private> v_${a.name}: ${typeOf(a.type)};`).join('\n')}
var<private> gl_FragCoord: vec4f; var<private> gl_PointCoord: vec2f; var<private> gl_FrontFacing: bool; var<private> gl_FragDepth: f32;
struct In { @builtin(position) x_at: vec4f, @builtin(front_facing) x_front: bool, ${varyings.join(', ')} }
${outs ? `struct Colours { ${F.outs.map((o) => `@location(${o.loc}) ${o.name}_: ${typeOf(o.type)}`).join(', ')}${deep ? ', @builtin(frag_depth) depth_: f32' : ''} }` : ''}
@fragment fn fmain(i: In)${outs ? ' -> Colours' : ''} {
gl_FragCoord = vec4f(i.x_at.x, select(U.x_view.w - i.x_at.y, i.x_at.y, FLIP > 0.0), i.x_at.zw);
gl_FrontFacing = i.x_front;
${points ? 'gl_PointCoord = i.x_point;' : ''}
${pass.map((v) => `v_${v.name} = i.${v.name}_;`).join(' ')}
f_main();
${outs ? `return Colours(${F.outs.map((o) => `v_${o.name}`).join(', ')}${deep ? ', gl_FragDepth' : ''});` : ''}
}`;
  return { vs, fs, uniforms, size, blocks, samplers, attributes, outs, points };
}
