'use strict';
// Browserless game host: runs one HTML5 game in a Node vm context with a software canvas, on the harness's
// virtual clock (20 fps, 50 ms per frame). Driven over stdin (JSON lines) / stdout (length-prefixed frames).
//   node --experimental-vm-modules labhost.js cfg.json
// cfg: {root, entry, width, height, seed, atlas, hooks:{relpath:{replace:[[a,b]],append:""}}}
const fs = require('fs'), path = require('path'), vm = require('vm'), nodeCrypto = require('crypto');
let sharp = null;
for (const p of [process.env.LAB_SHARP, 'sharp', '/opt/cowork-node-tools/node_modules/sharp']) { if (!p) continue; try { sharp = require(p); break; } catch (e) {} }
const cfg = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const W = cfg.width, HH = cfg.height;
const entryAbs = path.resolve(cfg.root, cfg.entry), pageDir = path.dirname(entryAbs);
const hooks = cfg.hooks || {};
const c2dSrc = fs.readFileSync(path.join(__dirname, 'canvas2d.js'), 'utf8');
const domSrc = fs.readFileSync(path.join(__dirname, 'dom.js'), 'utf8');
const atlasRaw = JSON.parse(fs.readFileSync(cfg.atlas, 'utf8'));
for (const k of ['regular', 'bold']) atlasRaw[k].px = new Uint8Array(Buffer.from(atlasRaw[k].px, 'base64'));
const hostErrors = [];
process.on('unhandledRejection', e => { if (hostErrors.length < 40) hostErrors.push('rejection: ' + (e && e.stack ? String(e.stack).split('\n').slice(0, 2).join(' | ') : String(e))); });
process.on('uncaughtException', e => { if (hostErrors.length < 40) hostErrors.push('uncaught: ' + (e && e.stack ? String(e.stack).split('\n').slice(0, 2).join(' | ') : String(e))); });

function resolveUrl(url, fromDir) {
  url = String(url).split('#')[0].split('?')[0];
  url = url.replace(/^https?:\/\/127\.0\.0\.1\/game\//, '');
  if (/^[a-z][a-z0-9+.-]*:/i.test(url)) return null;
  try { url = decodeURIComponent(url); } catch (e) {}
  if (url.startsWith('/')) { const a = path.join(pageDir, url); if (fs.existsSync(a)) return a; return path.join(cfg.root, url); }
  return path.resolve(fromDir || pageDir, url);
}
function readAbs(abs) {
  let buf; try { buf = fs.readFileSync(abs); } catch (e) { return null; }
  const rel = path.relative(cfg.root, abs).split(path.sep).join('/'); const h = hooks[rel];
  if (h) { let t = buf.toString('utf8'); for (const [a, b] of (h.replace || [])) { if (t.includes(a)) t = t.replace(a, b); else hostErrors.push('hook anchor missing in ' + rel + ': ' + a.slice(0, 40)); } t += '\n' + (h.append || '') + '\n'; buf = Buffer.from(t, 'utf8'); }
  return buf;
}
function micro() { return new Promise(r => setImmediate(r)); }
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

class Page {
  constructor() {
    const sandbox = {}; this.sandbox = sandbox; this.ctx = vm.createContext(sandbox, { name: 'game' });
    const c2d = vm.runInContext('(function(){const module={exports:{}};' + c2dSrc + '\n;return module.exports;})()', this.ctx, { filename: 'canvas2d.js' });
    c2d.setAtlas(atlasRaw);
    const self = this;
    sandbox.__host = {
      W, H: HH, seed: cfg.seed >>> 0, c2d,
      readText(u) { const a = resolveUrl(u); const b = a && readAbs(a); return b ? b.toString('utf8') : null; },
      readBytes(u) { const a = resolveUrl(u); const b = a && readAbs(a); if (!b) throw new Error('404 ' + u); return new Uint8Array(b.buffer, b.byteOffset, b.length); },
      decodeImage(spec, cb) { self.decodeImage(spec).then(r => cb(r[0], r[1], r[2]), () => cb(0, 0, null)); },
      runScript(src, code) { return self.runClassic({ src, code }, 'dyn'); },
      encode: s => new TextEncoder().encode(s), decode: b => new TextDecoder().decode(b),
      URL, URLSearchParams, TextEncoder, TextDecoder, atob, btoa,
      crypto: { getRandomValues(a) { for (let i = 0; i < a.length; i++) a[i] = Math.floor(sandbox.Math.random() * 256); return a; }, randomUUID() { return 'xxxxxxxx-xxxx-4xxx-8xxx-xxxxxxxxxxxx'.replace(/x/g, () => Math.floor(sandbox.Math.random() * 16).toString(16)); }, subtle: {} },
    };
    vm.runInContext(domSrc, this.ctx, { filename: 'dom.js' });
    this.lab = sandbox.__lab; this.mods = new Map();
    this.readerScript = new vm.Script("typeof __ggaGroundTruthRead==='function'?__ggaGroundTruthRead():null");
  }
  async decodeImage(spec) {
    if (!sharp) return [0, 0, null];
    let buf = null;
    if (spec.bytes) buf = Buffer.from(spec.bytes);
    else if (/^data:/i.test(spec.url)) { const i = spec.url.indexOf(','); const meta = spec.url.slice(5, i), body = spec.url.slice(i + 1); buf = /;base64/i.test(meta) ? Buffer.from(body, 'base64') : Buffer.from(decodeURIComponent(body), 'utf8'); }
    else { const a = resolveUrl(spec.url); buf = a && readAbs(a); }
    if (!buf || !buf.length) return [0, 0, null];
    const r = await sharp(buf, { limitInputPixels: 64e6 }).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    return [r.info.width, r.info.height, new Uint8Array(r.data.buffer, r.data.byteOffset, r.data.length)];
  }
  runClassic(s, tag) {
    let code = s.code; const name = s.src || ('inline:' + tag);
    if (s.src) { const a = resolveUrl(s.src); const b = a && readAbs(a); if (!b) { this.lab.errors.push('script 404: ' + s.src); return false; } code = b.toString('utf8'); }
    this.lab.doc.currentScript = { src: s.src ? 'http://127.0.0.1/game/' + s.src : '', getAttribute: () => null, dataset: {}, parentNode: this.lab.doc.head, remove() {} };
    try { vm.runInContext(code, this.ctx, { filename: name }); } catch (e) { this.lab.errors.push('script ' + name + ': ' + (e && e.stack ? String(e.stack).split('\n').slice(0, 3).join(' | ') : String(e))); this.lab.doc.currentScript = null; return false; }
    this.lab.doc.currentScript = null; return true;
  }
  loadModule(abs, inlineCode) {
    if (this.mods.has(abs)) return this.mods.get(abs);
    let code = inlineCode; if (code == null) { const b = readAbs(abs); if (!b) throw new Error('module 404: ' + abs); code = b.toString('utf8'); }
    const self = this, rel = path.relative(pageDir, abs).split(path.sep).join('/');
    const m = new vm.SourceTextModule(code, { context: this.ctx, identifier: abs,
      initializeImportMeta(meta) { meta.url = 'http://127.0.0.1/game/' + rel; },
      importModuleDynamically: async (spec) => { const mm = self.loadModule(resolveUrl(spec, path.dirname(abs))); if (mm.status === 'unlinked') await mm.link(self.linker); if (mm.status !== 'evaluated') await mm.evaluate(); return mm; } });
    this.mods.set(abs, m); return m;
  }
  async runModule(s, i) {
    try {
      const abs = s.src ? resolveUrl(s.src) : path.join(pageDir, '__inline_module_' + i + '.js');
      this.linker = async (spec, ref) => this.loadModule(resolveUrl(spec, path.dirname(ref.identifier)));
      const m = this.loadModule(abs, s.src ? null : s.code); await m.link(this.linker); await m.evaluate();
    } catch (e) { this.lab.errors.push('module ' + (s.src || 'inline') + ': ' + (e && e.stack ? String(e.stack).split('\n').slice(0, 3).join(' | ') : String(e))); }
  }
  async settle() { const t0 = Date.now(); while (this.lab.pending > 0 && Date.now() - t0 < 4000) await sleep(1); await micro(); }
  async load() {
    const html = readAbs(entryAbs); if (!html) throw new Error('entry not found: ' + entryAbs);
    this.lab.loadHTML(html.toString('utf8'));
    const scripts = this.lab.scripts.slice(); let i = 0;
    for (const s of scripts) { i++; if (s.skip) continue; if (s.module) await this.runModule(s, i); else this.runClassic(s, i); await this.settle(); }
    this.lab.loaded(); await this.settle();
  }
  async frame(evs) {
    const lab = this.lab;
    await this.settle();
    if (evs && evs.length) { lab.input(evs); await micro(); }
    lab.advance(); await micro();
    lab.raf(); await micro();
    await this.settle();
    let rd = null; try { rd = this.readerScript.runInContext(this.ctx); } catch (e) { rd = null; }
    if (process.env.LAB_PROF) prof(this);
    return rd ? { state: String(rd.state), value: Number(rd.value) } : null;
  }
}

let page = null, best = null, reloads = 0;
function prof(){}
async function newPage() { page = new Page(); await page.load(); }
async function handle(cmd) {
  if (cmd.op === 'frames') {
    const n = cmd.n | 0, bufs = []; let rd = null, dropped = false; const states = [];
    for (let i = 0; i < n; i++) {
      rd = await page.frame(cmd.events ? cmd.events[i] : null);
      if (rd && isFinite(rd.value) && rd.state !== 'loading' && rd.state !== 'unavailable') { if (best === null || rd.value > best) best = rd.value; }
      states.push(rd ? rd.state : null);
      if (page.lab.navigated) { dropped = true; reloads++; await newPage(); }
      if (cmd.pix === false && i < n - 1) continue;
      { const u=page.lab.render(); bufs.push(Buffer.from(Buffer.from(u.buffer,u.byteOffset,u.length))); }
    }
    const errs = page.lab.errors.splice(0).concat(hostErrors.splice(0));
    const header = Buffer.from(JSON.stringify({ reader: rd, best, states, errors: errs, dropped, reloads, frame: page.lab.frame, nframes: bufs.length }), 'utf8');
    const len = Buffer.alloc(4); len.writeUInt32LE(header.length, 0);
    process.stdout.write(Buffer.concat([len, header, ...bufs]));
  } else if (cmd.op === 'eval') {
    let r; try { r = vm.runInContext(cmd.code, page.ctx); r = JSON.stringify(r === undefined ? null : r); } catch (e) { r = JSON.stringify('ERR ' + e); }
    const header = Buffer.from(JSON.stringify({ result: r }), 'utf8'); const len = Buffer.alloc(4); len.writeUInt32LE(header.length, 0);
    process.stdout.write(Buffer.concat([len, header]));
  } else if (cmd.op === 'quit') { process.exit(0); }
}
(async () => {
  await newPage();
  const rl = require('readline').createInterface({ input: process.stdin, terminal: false });
  const q = []; let busy = false, closed = false;
  const pump = async () => { if (busy) return; busy = true; while (q.length) { try { await handle(q.shift()); } catch (e) { hostErrors.push('handle: ' + e); const header = Buffer.from(JSON.stringify({ fatal: String(e && e.stack || e) }), 'utf8'); const len = Buffer.alloc(4); len.writeUInt32LE(header.length, 0); process.stdout.write(Buffer.concat([len, header])); } } busy = false; if (closed) process.exit(0); };
  rl.on('line', line => { if (!line.trim()) return; q.push(JSON.parse(line)); pump(); });
  rl.on('close', () => { closed = true; if (!busy && !q.length) process.exit(0); });
})().catch(e => { process.stderr.write('FATAL ' + (e && e.stack || e) + '\n'); process.exit(2); });
