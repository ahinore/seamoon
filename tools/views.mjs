// Looks at the same places again and again: a picture and the GPU time of every pass, to compare before and after.
//   node tools/views.mjs OUT_DIR [view,view,...] [url parameters]      (shows what is in dist/)
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';

const [, , out = 'views', wanted = '', extra = ''] = process.argv;
const VIEWS = {
  coast: '',
  ocean: 'lat=18&lon=-99&alt=7&hdg=40&pitch=-7',
  oceanSun: 'lat=18&lon=-99&alt=25&hdg=250&pitch=-9',
  oceanHigh: 'lat=18&lon=-99&alt=1500&pitch=-30',
  oceanFar: 'lat=18&lon=-99&alt=12000&pitch=-25',
  roaring: 'lat=-48&lon=-174&alt=12&hdg=80&pitch=-8',
  beach: '#sight=流木の浜',
  surf: 'lat=39.76821&lon=-143.65715&alt=5&hdg=245&pitch=-10',
  surfSide: 'lat=-33.30326&lon=154.64745&alt=16&hdg=262&pitch=-20',
  low: 'lat=-48&lon=-174&alt=2&hdg=20&pitch=-3',
  under: 'lat=18&lon=-99&alt=-6&pitch=35',
  clouds: 'lat=18&lon=-99&alt=2600&pitch=0',
  cloudSun: 'lat=18&lon=-99&alt=120&pitch=14&hdg=250&sunElev=24',
  cloudBack: 'lat=18&lon=-99&alt=120&pitch=16&hdg=70&sunElev=24',
  cloudDusk: 'lat=18&lon=-99&alt=900&pitch=6&hdg=270&sunElev=4',
  cloudAbove: 'lat=18&lon=-99&alt=6500&pitch=-14&hdg=70&sunElev=40',
  cloudRain: 'lat=18&lon=-99&alt=120&pitch=12&hdg=250&sunElev=30&wx=2',
  cloudNight: 'lat=18&lon=-99&alt=300&pitch=14&sunElev=-14',
  cloudIn: 'lat=18&lon=-99&alt=2100&pitch=4&hdg=120&sunElev=35',
  cloudOrbit: 'lat=18&lon=-99&alt=52000&pitch=-35&sunElev=40',
  cloudFar: 'lat=18&lon=-99&alt=30000&pitch=-30&sunElev=40',
  forest: 'lat=61.70&lon=190.65&alt=260&pitch=-20',
  river: 'lat=32.38478&lon=-173.54103&alt=9&hdg=80&pitch=-9',
  riverHigh: 'lat=32.38478&lon=-173.54103&alt=420&hdg=80&pitch=-22',
  rapids: 'lat=42.54198&lon=-72.16339&alt=6&hdg=48&pitch=-8',
  brook: 'lat=-8.90643&lon=-44.61537&alt=5&hdg=355&pitch=-10',
  brookCalm: 'lat=9.30205&lon=142.78907&alt=5&hdg=158&pitch=-10',
  jungle: '#sight=密林',
  autumn: '#sight=錦の森',
  taiga: '#sight=針葉樹海',
  blossom: '#sight=千本桜',
  savanna: '#sight=象の道',
  bamboo: '#sight=竹林',
  mangrove: '#sight=根の森',
  oasis: '#sight=蜃気楼の泉',
  falls: '#sight=大瀑布',
  canyon: '#sight=渓谷',
  city: '#city',
};
const CHROME = process.env.CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const root = path.resolve('dist');
const types = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm' };
const server = http.createServer((q, s) => {
  const f = path.join(root, decodeURIComponent(q.url.split('?')[0]).replace(/\/$/, '/index.html'));
  if (!f.startsWith(root) || !fs.existsSync(f)) { s.writeHead(404); return s.end(); }
  s.writeHead(200, { 'content-type': types[path.extname(f)] ?? 'application/octet-stream' });
  fs.createReadStream(f).pipe(s);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const base = `http://localhost:${server.address().port}/`;

const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'seamoon-views-'));
const port = 9400 + Math.floor(Math.random() * 500);
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-first-run',
  '--enable-gpu', '--ignore-gpu-blocklist', '--window-size=1920,1080', '--disable-background-timer-throttling', 'about:blank'], { stdio: 'ignore' });
let page;
for (let i = 0; i < 100 && !page; i++) {
  await wait(200);
  try { page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((x) => x.type === 'page'); } catch {}
}
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));
let id = 0;
const open = new Map();
ws.onmessage = (m) => {
  const d = JSON.parse(m.data);
  if (d.id) { open.get(d.id)(d.result); open.delete(d.id); }
  else if (d.method === 'Runtime.exceptionThrown') console.log('EXCEPTION', d.params.exceptionDetails.exception?.description);
  else if (d.method === 'Runtime.consoleAPICalled' && /error|warning/.test(d.params.type)) console.log(d.params.type, ...d.params.args.map((a) => a.value ?? a.description));
};
const send = (method, params = {}) => new Promise((r) => { open.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
const run = async (body) => {
  const r = await send('Runtime.evaluate', { expression: `(async()=>{${body}})()`, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description);
  return r.result.value;
};
await send('Runtime.enable');
await send('Page.enable');

// Runs in the page: one timer query for each program in each pass
const PROFILE = `
// With gpu=1: whole passes for the sum, then every program by itself for the parts. Many frames at once, as a card that waits clocks down; its speed still varies, so compare with the frame rate too
const onGpu=async(gl,e,z)=>{const go=async(split)=>{let c=null;for(let k=0;k<200;k++){if(k===100)c=gl.measure(split);e.step_and_render(1/60);gl.submit()}await gl.device.queue.onSubmittedWorkDone();await z(300);gl.clock=null;return c.sum};
const whole=await go(false),parts=await go(true),sum={};let total=0;for(const k in whole)total+=whole[k]/100;for(const k in parts){const l=k==='mips'||k==='clear'?k:(KNOWN.find(x=>x[1].test('fb '+k))??[k.slice(0,60)])[0];sum[l]=(sum[l]??0)+parts[k]/100}return{total,sum,gl:0}};
const z=ms=>new Promise(r=>setTimeout(r,ms)), e=window.sm;
const gl=[...document.querySelectorAll('canvas')].map(c=>c.getContext('webgl2')).find(Boolean);
const X=gl.getExtension('EXT_disjoint_timer_query_webgl2');
if(!X&&!gl.isGpu) return null;
const KNOWN=[['clouds',/^fb.*gl_VertexID .*\\buDepthTex$|uMarch|uCloudGrain/],['terrain',/aBiome.*uTileMorph/],['shadow of the land',/^fb aPos aMorphPos \\| uLightVP/],['grass',/aBlade/],['tone luts',/^fb gl_VertexID \\| $/],['sea',/aDepth/],['sea start',/uSpectrum/],['sea fft',/uStage/],['sea tiles',/uFoam/],['river',/uMid/],['stones',/uBase/],['drops',/aLip/],['trees',/uImpostor/],['buildings',/uBldgLod/],['composite',/uBloomTex/],['taa',/uTaaParams/],['bloom',/uSrcTex/],['present',/uResolvedTex/],['stations & ruins',/uStruct/],['signs',/uFadeRange/],['roads',/aUKind/],['wild',/uWildReach|uReach/]];
if(gl.isGpu) return await onGpu(gl,e,z);
const names=new Map(), label=p=>{if(!p)return'clear';if(!names.has(p)){const l=[];for(let i=0,n=gl.getProgramParameter(p,gl.ACTIVE_ATTRIBUTES);i<n;i++)l.push(gl.getActiveAttrib(p,i).name);l.push('|');for(let i=0,n=gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i<n;i++){const u=gl.getActiveUniform(p,i).name;if(!/^u(Transmittance|MultiScatter|SkyView)Lut|^uShadow|^u(Cam|ViewProj|Sun|Planet|Proj|Flags|Origin|City)/.test(u))l.push(u)}const s=l.join(' ');names.set(p,(KNOWN.find(k=>k[1].test('fb '+s))??[s.slice(0,60)])[0])}return names.get(p)};
let on=false,cur=null,list=[],prog=null;const use=gl.useProgram;
const cut=()=>{if(!on)return;if(cur){gl.endQuery(X.TIME_ELAPSED_EXT);list.push(cur)}const q=gl.createQuery();gl.beginQuery(X.TIME_ELAPSED_EXT,q);cur={q,l:label(prog)}};
gl.useProgram=function(p){const d=p!==prog;use.call(gl,p);prog=p;if(d)cut()};
// The timer slips by seconds now and then: such values are left out. A card that is given rests between frames clocks down and seems twice as slow: frame upon frame, and only the last ones count
const sum={};let total=0;const N=30,WARM=150,ends=[],soon=()=>new Promise(r=>{const c=new MessageChannel();c.port1.onmessage=r;c.port2.postMessage(0)}),all=[];
for(let k=0;k<WARM+N;k++){list=[];cur=null;on=true;prog=null;e.step_and_render(1/60);on=false;gl.endQuery(X.TIME_ELAPSED_EXT);list.push(cur);gl.flush();
if(k>=WARM)all.push(...list);else for(const x of list.slice(0,-1))gl.deleteQuery(x.q);ends.push(list.at(-1).q);
if(ends.length>3){const q=ends.at(-3);for(let g=0;g<3000&&!gl.getQueryParameter(q,gl.QUERY_RESULT_AVAILABLE);g++)await soon()}}
await z(300);for(const x of all){const v=gl.getQueryParameter(x.q,gl.QUERY_RESULT)/1e6/N;if(v*N>100)continue;sum[x.l]=(sum[x.l]??0)+v;total+=v}
delete gl.useProgram;
return {total,sum,gl:gl.getError()};`;

fs.mkdirSync(out, { recursive: true });
for (const name of wanted ? wanted.split(',') : Object.keys(VIEWS)) {
  const [query, act] = VIEWS[name].split('#');
  await send('Page.navigate', { url: `${base}?${['dbg', query, extra].filter(Boolean).join('&')}` });
  for (let i = 0; i < 200; i++) { await wait(200); if (await run('return !!window.sm').catch(() => false)) break; }
  await wait(1500);
  await run(`const e=window.sm,z=ms=>new Promise(r=>setTimeout(r,ms));
    ${act?.startsWith('sight') ? `const k=${JSON.stringify(act.slice(6))};for(let i=0;i<60;i++)if(e.sight_name(i).includes(k)){e.fly_to_sight(i);break}` : act === 'city' ? 'e.fly_to_next_city();' : ''}
    for(let g=0;e.mode_id()===5&&g<3000;g++){e.step_and_render(1/30);if(g%20==0)await z(4)}
    await z(9000)`);
  const p = await run(PROFILE);
  const shot = await send('Page.captureScreenshot', { format: 'jpeg', quality: 82 });
  fs.writeFileSync(path.join(out, `${name}.jpg`), Buffer.from(shot.data, 'base64'));
  if (!p) { console.log(name, 'no GPU timer'); continue; }
  const top = Object.entries(p.sum).sort((a, b) => b[1] - a[1]).slice(0, 11).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(', ');
  console.log(`${name}: GPU ${p.total.toFixed(1)} ms${p.gl ? ' GL ERROR ' + p.gl : ''} | ${top}`);
}
await send('Browser.close');
server.close();
await wait(800);
try { fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 300 }); } catch {}
process.exit(0);
