'use strict';
// Minimal DOM + window for the browserless lab. Evaluated INSIDE the game's vm context (same realm as the game).
// Host bridge: __host {W,H,seed,readText(url),readBytes(url),decodeImage(spec,cb),runScript(src,code),encode,decode,URL,c2d}
(function(){
const H=__host, VW=H.W, VH=H.H, C2D=H.c2d, G=globalThis;
const lab=G.__lab={vt:0,epoch:1767225600000,frame:0,errors:[],navigated:false,rafs:[],timers:[],tid:1,scripts:[],pending:0};
function err(e,where){ const s=(where||'')+': '+(e&&e.stack?String(e.stack).split('\n').slice(0,3).join(' | '):String(e)); if(lab.errors.length<40) lab.errors.push(s); }
function safe(fn,self,args,where){ try{ return fn.apply(self,args||[]); }catch(e){ err(e,where); } }
// ---- clock, timers, random ----------------------------------------------------------------------
const RealDate=Date;
class VDate extends RealDate{ constructor(...a){ if(a.length===0) super(lab.epoch+lab.vt); else super(...a); } static now(){ return lab.epoch+lab.vt; } }
G.Date=VDate;
(function(){ let a=(H.seed>>>0)||1; Math.random=function(){ a=(a+0x6D2B79F5)|0; let t=Math.imul(a^(a>>>15),1|a); t=(t+Math.imul(t^(t>>>7),61|t))^t; return ((t^(t>>>14))>>>0)/4294967296; }; })();
G.performance={now:()=>lab.vt,mark(){},measure(){},timeOrigin:lab.epoch,getEntriesByType:()=>[],getEntriesByName:()=>[],clearMarks(){},clearMeasures(){},memory:{usedJSHeapSize:0}};
function addTimer(fn,ms,rep,args){ if(typeof fn==='string'){ const code=fn; fn=()=>(0,eval)(code); } const id=lab.tid++; lab.timers.push({id,t:lab.vt+Math.max(rep?1:0,+ms||0),fn,rep:rep?Math.max(1,+ms||1):0,args}); return id; }
G.setTimeout=(fn,ms,...a)=>addTimer(fn,ms,false,a); G.setInterval=(fn,ms,...a)=>addTimer(fn,ms,true,a);
G.clearTimeout=G.clearInterval=id=>{ const i=lab.timers.findIndex(t=>t.id===id); if(i>=0) lab.timers.splice(i,1); };
G.requestAnimationFrame=fn=>{ const id=lab.tid++; lab.rafs.push({id,fn}); return id; };
G.cancelAnimationFrame=id=>{ const i=lab.rafs.findIndex(t=>t.id===id); if(i>=0) lab.rafs.splice(i,1); };
G.requestIdleCallback=fn=>addTimer(()=>fn({didTimeout:false,timeRemaining:()=>10}),1,false); G.cancelIdleCallback=G.clearTimeout;
G.queueMicrotask=fn=>Promise.resolve().then(fn); G.setImmediate=fn=>addTimer(fn,0,false);
lab.advance=function(){ lab.vt+=50; lab.frame++; let guard=0;
  for(;;){ let best=-1; for(let i=0;i<lab.timers.length;i++){ const t=lab.timers[i]; if(t.t<=lab.vt&&(best<0||t.t<lab.timers[best].t)) best=i; }
    if(best<0||++guard>3000) break; const t=lab.timers[best]; if(t.rep) t.t+=t.rep; else lab.timers.splice(best,1); safe(t.fn,G,t.args,'timer'); } };
lab.raf=function(){ const r=lab.rafs; lab.rafs=[]; for(const x of r) safe(x.fn,G,[lab.vt],'raf'); };
// ---- black hole stubs ---------------------------------------------------------------------------
function hole(extra){ const store=Object.assign({},extra); const f=function(){}; const p=new Proxy(f,{
  get(t,k){ if(k in store) return store[k]; if(k===Symbol.unscopables) return undefined; if(k===Symbol.toPrimitive) return ()=>0; if(k==='then'||k==='prototype') return undefined; if(k===Symbol.iterator) return function*(){}; if(k==='length') return 0; return p; },
  set(t,k,v){ store[k]=v; return true; }, has(){ return true; }, apply(){ return p; }, construct(){ return p; } }); return p; }
lab.hole=hole;
// ---- events -------------------------------------------------------------------------------------
class EvT { constructor(){ this._l={}; }
  addEventListener(t,fn,o){ if(!fn) return; (this._l[t]=this._l[t]||[]).push({fn,once:!!(o&&o.once)}); }
  removeEventListener(t,fn){ const a=this._l[t]; if(!a) return; const i=a.findIndex(x=>x.fn===fn); if(i>=0) a.splice(i,1); }
  _fire(ev){ const h=this===win?G['on'+ev.type]:this['on'+ev.type]; ev.currentTarget=this===win?G:this;
    if(typeof h==='function'){ const r=safe(h,ev.currentTarget,[ev],'on'+ev.type); if(r===false) ev.defaultPrevented=true; }
    const a=this._l[ev.type]; if(a) for(const x of a.slice()){ if(ev._now) break; if(x.once) this.removeEventListener(ev.type,x.fn);
      if(typeof x.fn==='function') safe(x.fn,ev.currentTarget,[ev],ev.type); else if(x.fn&&x.fn.handleEvent) safe(x.fn.handleEvent,x.fn,[ev],ev.type); } }
  dispatchEvent(ev){ if(!ev.target) ev.target=this===win?G:this; let n=this; const path=[]; while(n){ path.push(n); n=n.parentNode||(n===doc?win:(n instanceof El&&n._inDoc()?doc:null)); if(path.length>64) break; }
    if(this!==win&&this!==doc&&!(this instanceof El)) path.length=1;
    ev.composedPath=()=>path.map(p=>p===win?G:p);
    for(const p of path){ p._fire(ev); if(ev._stop||ev.bubbles===false) break; } return !ev.defaultPrevented; } }
class Ev { constructor(type,init){ this.type=type; this.bubbles=true; this.cancelable=true; this.defaultPrevented=false; this.isTrusted=true; this.timeStamp=lab.vt; this.detail=0; if(init) Object.assign(this,init); }
  preventDefault(){ this.defaultPrevented=true; } stopPropagation(){ this._stop=true; } stopImmediatePropagation(){ this._stop=this._now=true; }
  get srcElement(){ return this.target; } get returnValue(){ return !this.defaultPrevented; } set returnValue(v){ if(v===false) this.defaultPrevented=true; }
  getModifierState(){ return false; } initEvent(t){ this.type=t; } }
G.Event=Ev; G.CustomEvent=Ev; G.KeyboardEvent=Ev; G.MouseEvent=Ev; G.PointerEvent=Ev; G.WheelEvent=Ev; G.UIEvent=Ev; G.EventTarget=EvT;
// ---- css ----------------------------------------------------------------------------------------
const rules=[];
function camel(k){ return k.replace(/-([a-z])/g,(m,c)=>c.toUpperCase()); }
function parseDecl(s){ const o={}; for(const d of s.split(';')){ const i=d.indexOf(':'); if(i<0) continue; const k=camel(d.slice(0,i).trim().toLowerCase()), v=d.slice(i+1).trim().replace(/\s*!important/,''); if(k) o[k]=v; } return o; }
function addCSS(css){ css=css.replace(/\/\*[\s\S]*?\*\//g,''); css=css.replace(/@media[^{]*\{(?:[^{}]*\{[^{}]*\})*[^{}]*\}/g,'').replace(/@(?:keyframes|font-face|supports|import)[^{;]*(?:;|\{(?:[^{}]*\{[^{}]*\})*[^{}]*\})/g,'');
  const re=/([^{}]+)\{([^{}]*)\}/g; let m; while((m=re.exec(css))){ const props=parseDecl(m[2]); if(props.background&&!props.backgroundColor){ const c=props.background.match(/#[0-9a-f]{3,8}\b|rgba?\([^)]*\)|hsla?\([^)]*\)|\b[a-z]+\b/i); if(c) props.backgroundColor=c[0]; }
    for(let s of m[1].split(',')){ s=s.trim(); if(!s||/:(?!root)/.test(s)||/[\[>+~]/.test(s)) continue; rules.push({sel:s.replace(':root','html').split(/\s+/),props}); } } }
function matchC(el,c){ if(c==='*') return true; const m=c.match(/^([a-zA-Z][\w-]*)?((?:[#.][\w-]+)*)$/); if(!m) return false; if(m[1]&&el.tagName!==m[1].toUpperCase()) return false;
  for(const part of (m[2].match(/[#.][\w-]+/g)||[])){ if(part[0]==='#'){ if(el.id!==part.slice(1)) return false; } else if(!(' '+el.className+' ').includes(' '+part.slice(1)+' ')) return false; } return true; }
function css(el,prop){ let v=el.style&&el.style._o[prop]; if(v) return v; v='';
  for(const r of rules){ if(!(prop in r.props)) continue; const s=r.sel; if(!matchC(el,s[s.length-1])) continue; let ok=true, n=el.parentNode;
    for(let i=s.length-2;i>=0&&ok;i--){ while(n&&!(n instanceof El&&matchC(n,s[i]))) n=n.parentNode; if(!n) ok=false; else n=n.parentNode; }
    if(ok) v=r.props[prop]; } return v; }
function hidden(el){ if(el.hidden||el._attrs.hidden!==undefined) return true; if(css(el,'display')==='none'||css(el,'visibility')==='hidden') return true; const o=css(el,'opacity'); return o!==''&&parseFloat(o)===0; }
function px(v,ref,dflt){ if(v===''||v==null||v==='auto') return dflt; const s=String(v).trim(); const n=parseFloat(s); if(isNaN(n)) return dflt; if(s.endsWith('%')) return n/100*ref; if(s.endsWith('vw')) return n/100*VW; if(s.endsWith('vh')) return n/100*VH; if(s.endsWith('vmin')) return n/100*Math.min(VW,VH); if(s.endsWith('vmax')) return n/100*Math.max(VW,VH); if(s.endsWith('em')) return n*16; return n; }
// ---- nodes --------------------------------------------------------------------------------------
function mkStyle(el){ const o={}; const api={ _o:o, setProperty(k,v){ o[camel(k)]=String(v); }, getPropertyValue(k){ return o[camel(k)]||''; }, removeProperty(k){ delete o[camel(k)]; } };
  return new Proxy(api,{ get(t,k){ if(k in t) return t[k]; if(typeof k!=='string') return undefined; if(k==='cssText') return Object.keys(o).map(x=>x+':'+o[x]).join(';'); return o[camel(k)]||''; },
    set(t,k,v){ if(k==='cssText'){ for(const x in o) delete o[x]; Object.assign(o,parseDecl(String(v))); } else o[camel(String(k))]=v==null?'':String(v); lab.dirty=true; return true; } }); }
class TextNode { constructor(t){ this.nodeType=3; this.data=String(t); this.parentNode=null; this.nodeName='#text'; } get textContent(){ return this.data; } set textContent(v){ this.data=String(v); } get nodeValue(){ return this.data; } set nodeValue(v){ this.data=String(v); }
  remove(){ if(this.parentNode) this.parentNode.removeChild(this); } cloneNode(){ return new TextNode(this.data); } }
class El extends EvT {
  constructor(tag){ super(); this.tagName=String(tag).toUpperCase(); this.nodeName=this.tagName; this.nodeType=1; this.childNodes=[]; this.parentNode=null; this._attrs={}; this._style=mkStyle(this); this.id=''; this.className=''; this.dataset={}; this.hidden=false;
    this.scrollTop=0; this.scrollLeft=0; this.value=''; this.checked=false; this.disabled=false; this.tabIndex=-1; }
  get style(){ return this._style; } set style(v){ this._style.cssText=String(v); }
  get children(){ return this.childNodes.filter(n=>n.nodeType===1); } get firstChild(){ return this.childNodes[0]||null; } get lastChild(){ return this.childNodes[this.childNodes.length-1]||null; }
  get firstElementChild(){ return this.children[0]||null; } get lastElementChild(){ const c=this.children; return c[c.length-1]||null; } get childElementCount(){ return this.children.length; }
  get parentElement(){ return this.parentNode instanceof El?this.parentNode:null; } get ownerDocument(){ return doc; } get isConnected(){ return this._inDoc(); }
  get nextSibling(){ const p=this.parentNode; if(!p) return null; return p.childNodes[p.childNodes.indexOf(this)+1]||null; } get previousSibling(){ const p=this.parentNode; if(!p) return null; return p.childNodes[p.childNodes.indexOf(this)-1]||null; }
  get nextElementSibling(){ const p=this.parentNode; if(!p) return null; const c=p.children; return c[c.indexOf(this)+1]||null; }
  get previousElementSibling(){ const p=this.parentNode; if(!p) return null; const c=p.children; return c[c.indexOf(this)-1]||null; }
  _inDoc(){ let n=this; while(n.parentNode) n=n.parentNode; return n===doc.documentElement; }
  get classList(){ const el=this, get=()=>el.className.split(/\s+/).filter(Boolean), set=a=>{ el.className=a.join(' '); lab.dirty=true; };
    return { add(...c){ const a=get(); for(const x of c) if(!a.includes(x)) a.push(x); set(a); }, remove(...c){ set(get().filter(x=>!c.includes(x))); }, contains(c){ return get().includes(c); },
      toggle(c,f){ const a=get(), has=a.includes(c), want=f===undefined?!has:!!f; if(want&&!has) a.push(c); set(want?a:a.filter(x=>x!==c)); return want; }, replace(a,b){ set(get().map(x=>x===a?b:x)); }, item(i){ return get()[i]; }, get length(){ return get().length; }, forEach(f){ get().forEach(f); }, get value(){ return el.className; }, toString(){ return el.className; } }; }
  setAttribute(k,v){ k=String(k); v=String(v); const lk=k.toLowerCase(); this._attrs[lk]=v; lab.dirty=true; if(lk==='id') this.id=v; else if(lk==='class') this.className=v; else if(lk==='style') this.style.cssText=v; else if(lk==='width'||lk==='height'){ if(this instanceof Canvas||this instanceof Img) this[lk]=parseInt(v)||0; }
    else if(lk==='src'||lk==='href'||lk==='value'||lk==='type'||lk==='name'||lk==='title') this[lk]=v; else if(lk.startsWith('data-')) this.dataset[camel(lk.slice(5))]=v; else if(lk==='tabindex') this.tabIndex=+v;
    else if(lk.startsWith('on')){ try{ this[lk]=new Function('event',v); }catch(e){ err(e,'attr '+lk); } } }
  getAttribute(k){ k=String(k).toLowerCase(); if(k==='id') return this.id||null; if(k==='class') return this.className||null; if(k==='width'||k==='height'){ if(this instanceof Canvas) return String(this[k]); } const v=this._attrs[k]; return v===undefined?null:v; }
  hasAttribute(k){ return this.getAttribute(k)!==null; } removeAttribute(k){ k=String(k).toLowerCase(); delete this._attrs[k]; lab.dirty=true; if(k==='class') this.className=''; if(k==='id') this.id=''; if(k==='hidden') this.hidden=false; if(k==='style') this.style.cssText=''; }
  toggleAttribute(k,f){ const want=f===undefined?!this.hasAttribute(k):f; if(want) this.setAttribute(k,''); else this.removeAttribute(k); return want; } get attributes(){ return Object.keys(this._attrs).map(k=>({name:k,value:this._attrs[k]})); }
  _adopt(n){ if(typeof n==='string') n=new TextNode(n); if(n&&n.tagName==='#FRAGMENT'){ const out=[]; for(const c of n.childNodes.slice()) out.push(...this._adopt(c)); return out; } if(n.parentNode) n.parentNode.removeChild(n); n.parentNode=this; return [n]; }
  appendChild(n){ if(!n) return n; this.childNodes.push(...this._adopt(n)); lab.dirty=true; if(n instanceof El&&n.tagName==='SCRIPT'&&this._inDoc()) lab.dynScript(n); return n; }
  append(...a){ for(const n of a) this.appendChild(n); } prepend(...a){ for(const n of a.reverse()) this.insertBefore(n,this.firstChild); }
  insertBefore(n,ref){ if(!ref) return this.appendChild(n); const ad=this._adopt(n); const i=this.childNodes.indexOf(ref); this.childNodes.splice(i<0?this.childNodes.length:i,0,...ad); lab.dirty=true; if(n instanceof El&&n.tagName==='SCRIPT'&&this._inDoc()) lab.dynScript(n); return n; }
  insertAdjacentHTML(pos,html){ const f=parseFragment(html); if(pos==='afterbegin') this.prepend(...f); else if(pos==='beforeend') this.append(...f); else if(this.parentNode){ for(const n of f) this.parentNode.insertBefore(n,pos==='beforebegin'?this:this.nextSibling); } }
  insertAdjacentElement(pos,el){ if(pos==='afterbegin') this.prepend(el); else if(pos==='beforeend') this.append(el); else if(this.parentNode) this.parentNode.insertBefore(el,pos==='beforebegin'?this:this.nextSibling); return el; }
  removeChild(n){ const i=this.childNodes.indexOf(n); if(i>=0){ this.childNodes.splice(i,1); n.parentNode=null; } lab.dirty=true; return n; }
  replaceChild(n,old){ this.insertBefore(n,old); this.removeChild(old); return old; } replaceWith(n){ if(this.parentNode) this.parentNode.replaceChild(n,this); } replaceChildren(...a){ this.textContent=''; this.append(...a); }
  remove(){ if(this.parentNode) this.parentNode.removeChild(this); } contains(n){ while(n){ if(n===this) return true; n=n.parentNode; } return false; } hasChildNodes(){ return this.childNodes.length>0; }
  after(...a){ for(const n of a.reverse()) this.parentNode&&this.parentNode.insertBefore(typeof n==='string'?new TextNode(n):n,this.nextSibling); } before(...a){ for(const n of a) this.parentNode&&this.parentNode.insertBefore(typeof n==='string'?new TextNode(n):n,this); }
  cloneNode(deep){ const c=doc.createElement(this.tagName); for(const k in this._attrs) c.setAttribute(k,this._attrs[k]); c.id=this.id; c.className=this.className; c.style.cssText=this.style.cssText; if(deep) for(const n of this.childNodes) c.appendChild(n.cloneNode(true)); return c; }
  get textContent(){ return this.childNodes.map(n=>n.nodeType===3?n.data:(n.tagName==='SCRIPT'||n.tagName==='STYLE'?'':n.textContent)).join(''); }
  set textContent(v){ for(const n of this.childNodes) n.parentNode=null; this.childNodes=[]; if(v!==''&&v!=null) this.appendChild(new TextNode(v)); lab.dirty=true; }
  get innerText(){ return this.textContent; } set innerText(v){ this.textContent=v; }
  get innerHTML(){ return this.childNodes.map(n=>n.nodeType===3?n.data:n.outerHTML).join(''); }
  set innerHTML(v){ this.textContent=''; for(const n of parseFragment(String(v))) this.appendChild(n); }
  get outerHTML(){ return '<'+this.tagName.toLowerCase()+(this.id?' id="'+this.id+'"':'')+(this.className?' class="'+this.className+'"':'')+'>'+this.innerHTML+'</'+this.tagName.toLowerCase()+'>'; }
  _walk(f){ for(const n of this.childNodes) if(n.nodeType===1){ if(f(n)===false) return false; if(n._walk(f)===false) return false; } }
  querySelectorAll(sel){ const out=[]; const sels=String(sel).split(',').map(s=>s.trim().split(/\s*>\s*|\s+/)); this._walk(n=>{ for(const s of sels){ if(!matchSel(n,s[s.length-1])) continue; let ok=true,p=n.parentNode; for(let i=s.length-2;i>=0&&ok;i--){ while(p&&!(p instanceof El&&matchSel(p,s[i]))) p=p.parentNode; if(!p) ok=false; else p=p.parentNode; } if(ok){ out.push(n); break; } } }); return out; }
  getElementById(id){ let r=null; this._walk(n=>{ if(n.id===id){ r=n; return false; } }); return r; }
  querySelector(sel){ return this.querySelectorAll(sel)[0]||null; } getElementsByTagName(t){ return this.querySelectorAll(t); } getElementsByClassName(c){ return this.querySelectorAll('.'+String(c).trim().split(/\s+/).join('.')); }
  matches(sel){ return String(sel).split(',').some(s=>matchSel(this,s.trim().split(/\s+/).pop())); } closest(sel){ let n=this; while(n instanceof El){ if(n.matches(sel)) return n; n=n.parentNode; } return null; }
  getBoundingClientRect(){ const r=lab.rectOf(this); return {x:r.x,y:r.y,left:r.x,top:r.y,width:r.w,height:r.h,right:r.x+r.w,bottom:r.y+r.h,toJSON(){ return this; }}; } getClientRects(){ return [this.getBoundingClientRect()]; }
  get offsetWidth(){ return lab.rectOf(this).w; } get offsetHeight(){ return lab.rectOf(this).h; } get clientWidth(){ return lab.rectOf(this).w; } get clientHeight(){ return lab.rectOf(this).h; }
  get offsetLeft(){ return lab.rectOf(this).x; } get offsetTop(){ return lab.rectOf(this).y; } get clientLeft(){ return 0; } get clientTop(){ return 0; } get offsetParent(){ return doc.body; } get scrollWidth(){ return lab.rectOf(this).w; } get scrollHeight(){ return lab.rectOf(this).h; }
  focus(){ doc.activeElement=this; } blur(){ if(doc.activeElement===this) doc.activeElement=doc.body; } click(){ lab.click(this,{clientX:0,clientY:0,button:0}); }
  scrollIntoView(){} scrollTo(){} scroll(){} scrollBy(){} animate(){ return hole({finished:Promise.resolve()}); } requestFullscreen(){ return Promise.resolve(); } requestPointerLock(){ doc.pointerLockElement=this; return Promise.resolve(); }
  setPointerCapture(){} releasePointerCapture(){} hasPointerCapture(){ return false; } getAnimations(){ return []; } attachShadow(){ return this; } select(){} setSelectionRange(){} normalize(){} getRootNode(){ return doc; }
  get content(){ return this; } get sheet(){ return hole({cssRules:[],insertRule(){},deleteRule(){}}); } get contentWindow(){ return G; } get options(){ return this.children; } get selectedIndex(){ return 0; }
}
function matchSel(el,c){ if(!c) return false; c=c.replace(/:[\w-]+(\([^)]*\))?/g,'').replace(/\[[^\]]*\]/g,''); if(c==='') return true; return matchC(el,c); }
class Canvas extends El { constructor(){ super('canvas'); this._w=300; this._h=150; this._ctx=null; this._alloc(); }
  _alloc(){ this._px=new Uint8ClampedArray(Math.max(4,this._w*this._h*4)); this._u32=new Uint32Array(this._px.buffer,0,(this._px.length>>2)); if(this._ctx){ this._ctx._reset(); this._ctx._stack=[]; } lab.dirty=true; }
  get width(){ return this._w; } set width(v){ v=Math.max(0,Math.min(8192,Math.floor(+v)||0)); this._w=v; this._alloc(); } get height(){ return this._h; } set height(v){ v=Math.max(0,Math.min(8192,Math.floor(+v)||0)); this._h=v; this._alloc(); }
  getContext(t){ if(t!=='2d') return null; return this._ctx||(this._ctx=new C2D.Ctx(this)); }
  toDataURL(){ const id=lab.snaps.length; lab.snaps.push({px:this._px.slice(),w:this._w,h:this._h}); return 'data:lab/'+id; } toBlob(cb){ const b=new G.Blob([]); b._snap={px:this._px.slice(),w:this._w,h:this._h}; addTimer(()=>cb(b),0,false); }
  transferControlToOffscreen(){ return this; } captureStream(){ return hole(); } transferToImageBitmap(){ return {_px:this._px.slice(),_w:this._w,_h:this._h,width:this._w,height:this._h,close(){}}; } convertToBlob(){ return Promise.resolve(new G.Blob([])); } }
lab.snaps=[];
class Img extends El { constructor(w,h){ super('img'); this._px=null; this._w=0; this._h=0; this._ew=w; this._eh=h; this.complete=false; this._src=''; this.crossOrigin=null; }
  get width(){ return this._ew||this._w; } set width(v){ this._ew=+v; } get height(){ return this._eh||this._h; } set height(v){ this._eh=+v; } get naturalWidth(){ return this._w; } get naturalHeight(){ return this._h; }
  get src(){ return this._src; } set src(v){ v=String(v); this._src=v; this.complete=false; const done=(w,h,pxl)=>{ if(this._src!==v) return; if(pxl){ this._px=pxl; this._w=w; this._h=h; this.complete=true; this.dispatchEvent(new Ev('load',{bubbles:false})); } else this.dispatchEvent(new Ev('error',{bubbles:false})); if(this._res){ this._res(); this._res=null; } };
    const m=v.match(/^data:lab\/(\d+)/); if(m){ const s=lab.snaps[+m[1]]; lab.pending++; Promise.resolve().then(()=>{ lab.pending--; done(s.w,s.h,s.px); }); return; }
    const b=v.match(/^blob:lab\/(\d+)/); if(b&&lab.blobs[+b[1]]&&lab.blobs[+b[1]]._snap){ const s=lab.blobs[+b[1]]._snap; lab.pending++; Promise.resolve().then(()=>{ lab.pending--; done(s.w,s.h,s.px); }); return; }
    lab.pending++; H.decodeImage(b?{bytes:lab.blobs[+b[1]]&&lab.blobs[+b[1]]._bytes()}:{url:v},(w,h,p)=>{ lab.pending--; done(w,h,p?new Uint8ClampedArray(p.buffer,p.byteOffset,p.length):null); }); }
  decode(){ if(this.complete) return Promise.resolve(); return new Promise(r=>{ this._res=r; }); } get currentSrc(){ return this._src; } }
class AudioEl extends El { constructor(src){ super('audio'); this.volume=1; this.currentTime=0; this.loop=false; this.paused=true; this.duration=1; this.muted=false; this.readyState=4; this.playbackRate=1; if(src) this.src=src; }
  set src(v){ this._src=v; addTimer(()=>{ for(const t of ['loadedmetadata','loadeddata','canplay','canplaythrough']) this.dispatchEvent(new Ev(t,{bubbles:false})); },0,false); } get src(){ return this._src||''; }
  play(){ this.paused=false; return Promise.resolve(); } pause(){ this.paused=true; } load(){} canPlayType(){ return 'probably'; } cloneNode(){ return new AudioEl(this._src); } fastSeek(){} }
// ---- document -----------------------------------------------------------------------------------
const doc=new EvT(); const win=new EvT(); lab.win=win; lab.doc=doc;
Object.assign(doc,{nodeType:9,readyState:'loading',hidden:false,visibilityState:'visible',title:'',cookie:'',referrer:'',pointerLockElement:null,fullscreenElement:null,currentScript:null,activeElement:null,URL:'http://127.0.0.1/game/index.html',characterSet:'UTF-8',
  createElement(t){ t=String(t).toLowerCase(); if(t==='canvas') return new Canvas(); if(t==='img') return new Img(); if(t==='audio'||t==='video') return new AudioEl(); return new El(t); },
  createElementNS(ns,t){ return doc.createElement(t); }, createTextNode(t){ return new TextNode(t); }, createDocumentFragment(){ return new El('#fragment'); }, createComment(){ return new TextNode(''); }, createEvent(){ return new Ev(''); }, createRange(){ return hole({createContextualFragment:h=>{ const f=new El('#fragment'); for(const n of parseFragment(h)) f.appendChild(n); return f; }}); },
  getElementById(id){ let r=null; doc.documentElement._walk(n=>{ if(n.id===id){ r=n; return false; } }); return r; },
  querySelector(s){ return doc.documentElement.matches(s)?doc.documentElement:doc.documentElement.querySelector(s); }, querySelectorAll(s){ return doc.documentElement.querySelectorAll(s); },
  getElementsByTagName(t){ t=String(t).toLowerCase(); if(t==='html') return [doc.documentElement]; return doc.documentElement.querySelectorAll(t); }, getElementsByClassName(c){ return doc.documentElement.getElementsByClassName(c); }, getElementsByName(){ return []; },
  hasFocus(){ return true; }, exitPointerLock(){ doc.pointerLockElement=null; }, exitFullscreen(){ return Promise.resolve(); }, write(h){ for(const n of parseFragment(String(h))) doc.body.appendChild(n); }, writeln(h){ doc.write(h); }, open(){}, close(){},
  elementFromPoint(x,y){ return lab.hit(x,y); }, execCommand(){ return false; }, getSelection(){ return hole(); }, adoptNode(n){ return n; }, importNode(n,d){ return n.cloneNode(d); },
  fonts:{ready:Promise.resolve(),load:()=>Promise.resolve([]),check:()=>true,add(){},delete(){},forEach(){},status:'loaded',addEventListener(){}}, styleSheets:[], scripts:[], images:[], forms:[], location:null, defaultView:G, implementation:hole() });
doc.documentElement=new El('html'); doc.head=new El('head'); doc.body=new El('body'); doc.documentElement.appendChild(doc.head); doc.documentElement.appendChild(doc.body); doc.activeElement=doc.body; doc.scrollingElement=doc.documentElement;
// ---- html parser --------------------------------------------------------------------------------
const VOID=new Set(['area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr']);
const ENT={amp:'&',lt:'<',gt:'>',quot:'"',apos:"'",nbsp:' ',copy:'(c)',times:'x',middot:'.',hellip:'...',rarr:'->',larr:'<-',uarr:'^',darr:'v',bull:'*'};
function decodeEnt(s){ return s.replace(/&(#x?[0-9a-f]+|\w+);/gi,(m,e)=>{ if(e[0]==='#'){ const n=e[1]==='x'||e[1]==='X'?parseInt(e.slice(2),16):parseInt(e.slice(1),10); return n<127&&n>31?String.fromCharCode(n):'?'; } return ENT[e]!==undefined?ENT[e]:m; }); }
function parseInto(html,root,onScript){ const stack=[root]; let i=0; const n=html.length; const top=()=>stack[stack.length-1];
  const tagRe=/<!--[\s\S]*?-->|<![^>]*>|<\/([a-zA-Z][\w-]*)\s*>|<([a-zA-Z][\w-]*)((?:\s+[^\s"'<>\/=]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'<>]+))?|\s*\/(?!>))*)\s*(\/?)>/g;
  while(i<n){ tagRe.lastIndex=i; const m=tagRe.exec(html); const end=m?m.index:n; if(end>i){ const t=html.slice(i,end); if(t.trim()){ const tn=new TextNode(decodeEnt(t.replace(/\s+/g,' '))); let p=top(); if(p===doc.documentElement) p=doc.body; tn.parentNode=p; p.childNodes.push(tn); } }
    if(!m) break; i=tagRe.lastIndex;
    if(m[1]){ const t=m[1].toUpperCase(); for(let k=stack.length-1;k>0;k--) if(stack[k].tagName===t){ stack.length=k; break; } continue; }
    if(!m[2]) continue; const tag=m[2].toLowerCase(); let el;
    if(tag==='html') el=doc.documentElement; else if(tag==='head') el=doc.head; else if(tag==='body') el=doc.body; else el=doc.createElement(tag);
    const ar=/([^\s"'<>\/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'<>]+)))?/g; let a; const attrs=[]; while((a=ar.exec(m[3]||''))) attrs.push([a[1],decodeEnt(a[2]!==undefined?a[2]:a[3]!==undefined?a[3]:a[4]!==undefined?a[4]:'')]);
    if(tag==='script'||tag==='style'){ const close=html.toLowerCase().indexOf('</'+tag,i); const body=html.slice(i,close<0?n:close); i=close<0?n:html.indexOf('>',close)+1; const at={}; for(const [k,v] of attrs) at[k.toLowerCase()]=v;
      if(tag==='style') addCSS(body); else { const se=new El('script'); for(const k in at) se._attrs[k]=at[k]; se.src=at.src||''; se.type=at.type||''; let p=top(); if(p===doc.documentElement) p=doc.head; se.parentNode=p; p.childNodes.push(se); if(onScript) onScript(at,body); } continue; }
    for(const [k,v] of attrs) el.setAttribute(k,v);
    if(tag==='link'&&/stylesheet/i.test(el._attrs.rel||'')&&el._attrs.href){ const t=H.readText(el._attrs.href); if(t) addCSS(t); }
    if(tag!=='html'&&tag!=='head'&&tag!=='body'){ let p=top(); if(p===doc.documentElement) p=doc.body; el.parentNode=p; p.childNodes.push(el); }
    if(!VOID.has(tag)&&!m[4]&&tag!=='html'&&tag!=='head') { if(tag==='body') stack.length=1; stack.push(el); } } }
function parseFragment(html){ const f=new El('#fragment'); parseInto(html,f,null); const c=f.childNodes.slice(); for(const x of c) x.parentNode=null; f.childNodes=[]; return c; }
lab.loadHTML=function(html){ parseInto(html,doc.documentElement,(at,body)=>{ lab.scripts.push({src:at.src||null,code:body,module:at.type==='module',skip:!!(at.type&&!/javascript|module|^$/.test(at.type))}); });
  doc.documentElement._walk(n=>{ if(n.id&&/^[A-Za-z_$][\w$]*$/.test(n.id)&&!(n.id in G)){ const id=n.id; Object.defineProperty(G,id,{configurable:true,get(){ return doc.getElementById(id); },set(v){ Object.defineProperty(G,id,{configurable:true,writable:true,enumerable:true,value:v}); }}); } }); };
lab.dynScript=function(el){ const src=el.src||el._attrs.src; if(!src) { if(el.textContent.trim()) H.runScript(null,el.textContent); return; } lab.pending++; addTimer(()=>{ lab.pending--; const ok=H.runScript(src,null); el.dispatchEvent(new Ev(ok?'load':'error',{bubbles:false})); },0,false); };
// ---- window globals -----------------------------------------------------------------------------
function Storage(){} G.Storage=Storage;
const store=()=>{ const m={}; return new Proxy({getItem:k=>(k in m?m[k]:null),setItem(k,v){ m[k]=String(v); },removeItem(k){ delete m[k]; },clear(){ for(const k in m) delete m[k]; },key:i=>Object.keys(m)[i]||null,get length(){ return Object.keys(m).length; }},
  { get(t,k){ return k in t?t[k]:(k in m?m[k]:Storage.prototype[k]); }, set(t,k,v){ m[k]=String(v); return true; }, has(t,k){ return k in m||k in t; }, deleteProperty(t,k){ delete m[k]; return true; }, ownKeys(){ return Object.keys(m); }, getOwnPropertyDescriptor(t,k){ return k in m?{value:m[k],enumerable:true,configurable:true,writable:true}:undefined; } }); };
const loc={href:'http://127.0.0.1/game/index.html',protocol:'http:',host:'127.0.0.1',hostname:'127.0.0.1',port:'',pathname:'/game/index.html',search:'',hash:'',origin:'http://127.0.0.1',reload(){ lab.navigated=true; },assign(){ lab.navigated=true; },replace(){ lab.navigated=true; },toString(){ return this.href; }};
doc.location=loc;
class AC { constructor(){ this.sampleRate=44100; this.state='running'; this.destination=hole(); this.listener=hole(); } get currentTime(){ return lab.vt/1000; }
  createBuffer(ch,len,rate){ len=Math.max(1,len|0); const d=[]; for(let i=0;i<Math.max(1,ch);i++) d.push(new Float32Array(Math.min(len,1<<22))); return {length:len,sampleRate:rate,duration:len/(rate||44100),numberOfChannels:ch,getChannelData:c=>d[c]||d[0],copyToChannel(){},copyFromChannel(){}}; }
  decodeAudioData(b,ok){ const r=this.createBuffer(1,1,44100); if(ok) addTimer(()=>ok(r),0,false); return Promise.resolve(r); } resume(){ return Promise.resolve(); } suspend(){ return Promise.resolve(); } close(){ return Promise.resolve(); }
  addEventListener(){} removeEventListener(){} get audioWorklet(){ return hole({addModule:()=>Promise.resolve()}); } }
for(const k of ['createGain','createOscillator','createBufferSource','createBiquadFilter','createDynamicsCompressor','createDelay','createConvolver','createAnalyser','createStereoPanner','createPanner','createWaveShaper','createScriptProcessor','createMediaElementSource','createChannelMerger','createChannelSplitter','createConstantSource','createPeriodicWave','createMediaStreamDestination','createIIRFilter'])
  AC.prototype[k]=function(){ return hole({connect:function(x){ return x; },start(){},stop(){},disconnect(){},frequencyBinCount:128,getByteFrequencyData(){},getByteTimeDomainData(){},getFloatFrequencyData(){}}); };
lab.blobs=[];
class BlobS { constructor(parts,o){ this.parts=parts||[]; this.type=(o&&o.type)||''; this.size=0; } _bytes(){ const bufs=this.parts.map(p=>typeof p==='string'?H.encode(p):(p instanceof ArrayBuffer?new Uint8Array(p):(p.buffer?new Uint8Array(p.buffer,p.byteOffset,p.byteLength):(p._bytes?p._bytes():new Uint8Array(0))))); let n=0; for(const b of bufs) n+=b.length; const o=new Uint8Array(n); let k=0; for(const b of bufs){ o.set(b,k); k+=b.length; } return o; }
  text(){ return Promise.resolve(H.decode(this._bytes())); } arrayBuffer(){ return Promise.resolve(this._bytes().buffer); } slice(){ return this; } }
function resp(url){ let bytes=null; const b=String(url).match(/^blob:lab\/(\d+)/); try{ bytes=b?lab.blobs[+b[1]]._bytes():H.readBytes(String(url)); }catch(e){} const ok=!!bytes;
  return {ok,status:ok?200:404,statusText:ok?'OK':'Not Found',url:String(url),headers:{get:()=>null,has:()=>false},text:()=>Promise.resolve(ok?H.decode(bytes):''),json:()=>Promise.resolve(ok?H.decode(bytes):'null').then(JSON.parse),
    arrayBuffer:()=>Promise.resolve(ok?bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength):new ArrayBuffer(0)),blob:()=>Promise.resolve(new BlobS(ok?[bytes]:[])),clone(){ return this; }}; }
class XHR extends EvT { constructor(){ super(); this.readyState=0; this.status=0; this.responseType=''; this.response=null; this.responseText=''; this.upload=hole(); } open(m,u){ this._u=u; this.readyState=1; } setRequestHeader(){} overrideMimeType(){} abort(){} getResponseHeader(){ return null; } getAllResponseHeaders(){ return ''; }
  send(){ lab.pending++; addTimer(()=>{ lab.pending--; const r=resp(this._u); this.status=r.status; this.readyState=4; if(r.ok){ const by=H.readBytes(String(this._u)); const t=H.decode(by); this.responseText=t; try{ this.response=this.responseType==='json'?JSON.parse(t):this.responseType==='arraybuffer'?by.buffer.slice(by.byteOffset,by.byteOffset+by.byteLength):t; }catch(e){ this.response=null; } }
    this.dispatchEvent(new Ev('readystatechange',{bubbles:false})); this.dispatchEvent(new Ev(r.ok?'load':'error',{bubbles:false})); this.dispatchEvent(new Ev('loadend',{bubbles:false})); },0,false); } }
const obs=class { constructor(){} observe(){} unobserve(){} disconnect(){} takeRecords(){ return []; } };
Object.assign(G,{window:G,self:G,top:G,parent:G,frames:G,document:doc,location:loc,innerWidth:VW,innerHeight:VH,outerWidth:VW,outerHeight:VH,devicePixelRatio:1,screenX:0,screenY:0,scrollX:0,scrollY:0,pageXOffset:0,pageYOffset:0,name:'',origin:loc.origin,closed:false,isSecureContext:true,
  screen:{width:VW,height:VH,availWidth:VW,availHeight:VH,colorDepth:24,pixelDepth:24,orientation:{type:'landscape-primary',angle:0,addEventListener(){},lock:()=>Promise.resolve()}},
  navigator:{userAgent:'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36',platform:'Linux x86_64',language:'en-US',languages:['en-US'],vendor:'Google Inc.',appVersion:'5.0',appName:'Netscape',maxTouchPoints:0,onLine:true,hardwareConcurrency:4,cookieEnabled:true,
    getGamepads:()=>[],vibrate(){},mediaDevices:hole(),clipboard:hole(),userActivation:{hasBeenActive:true,isActive:true},keyboard:hole(),wakeLock:hole(),serviceWorker:hole({register:()=>Promise.resolve(hole())}),storage:hole(),mediaSession:hole(),permissions:hole(),sendBeacon(){ return true; }},
  localStorage:store(),sessionStorage:store(),history:{pushState(){},replaceState(){},back(){},forward(){},go(){},state:null,length:1},
  addEventListener:(t,f,o)=>win.addEventListener(t,f,o),removeEventListener:(t,f)=>win.removeEventListener(t,f),dispatchEvent:e=>win.dispatchEvent(e),
  alert(){},confirm(){ return true; },prompt(){ return null; },open(){ return null; },close(){},focus(){},blur(){},scrollTo(){},scroll(){},scrollBy(){},print(){},stop(){},resizeTo(){},moveTo(){},
  postMessage(d){ addTimer(()=>win.dispatchEvent(new Ev('message',{data:d,origin:loc.origin,source:G})),0,false); },
  getComputedStyle(el){ return new Proxy({getPropertyValue:k=>css(el,camel(k))},{get(t,k){ if(k in t) return t[k]; if(typeof k!=='string') return undefined; if(k==='width'||k==='height'){ const r=lab.rectOf(el); return (k==='width'?r.w:r.h)+'px'; } return css(el,camel(k)); }}); },
  matchMedia(q){ return {matches:/landscape|min-width|hover: hover|pointer: fine/.test(q)&&!/max-width/.test(q),media:q,addListener(){},removeListener(){},addEventListener(){},removeEventListener(){},onchange:null}; },
  getSelection(){ return hole(); },fetch(u){ return Promise.resolve(resp(typeof u==='string'?u:(u&&u.url)||String(u))); },XMLHttpRequest:XHR,
  Image:Img,Audio:AudioEl,AudioContext:AC,webkitAudioContext:AC,OfflineAudioContext:AC,Path2D:C2D.Path2D,CanvasRenderingContext2D:C2D.Ctx,CanvasGradient:C2D.Gradient,CanvasPattern:C2D.Pattern,
  OffscreenCanvas:class extends Canvas{ constructor(w,h){ super(); this.width=w; this.height=h; } },
  ImageData:class{ constructor(a,b,c){ if(typeof a==='number'){ this.width=a; this.height=b; this.data=new Uint8ClampedArray(a*b*4); } else { this.data=a; this.width=b; this.height=c||a.length/4/b; } } },
  createImageBitmap(s){ if(s&&s.data) return Promise.resolve({_px:new Uint8ClampedArray(s.data),_w:s.width,_h:s.height,width:s.width,height:s.height,close(){}}); if(s&&s._px) return Promise.resolve({_px:s._px.slice(),_w:s._w,_h:s._h,width:s._w,height:s._h,close(){}}); return Promise.reject(new Error('createImageBitmap')); },
  FontFace:class{ constructor(f){ this.family=f; this.status='loaded'; this.loaded=Promise.resolve(this); } load(){ return Promise.resolve(this); } },
  DOMMatrix:class{ constructor(){ this.a=1; this.b=0; this.c=0; this.d=1; this.e=0; this.f=0; } },
  HTMLElement:El,Element:El,Node:El,HTMLCanvasElement:Canvas,HTMLImageElement:Img,HTMLAudioElement:AudioEl,HTMLVideoElement:AudioEl,HTMLDivElement:El,HTMLInputElement:El,HTMLButtonElement:El,SVGElement:El,Text:TextNode,DocumentFragment:El,Document:EvT,Window:EvT,
  ResizeObserver:obs,MutationObserver:obs,IntersectionObserver:obs,PerformanceObserver:obs,Blob:BlobS,File:BlobS,
  FileReader:class extends EvT{ readAsArrayBuffer(b){ addTimer(()=>{ this.result=b._bytes().buffer; this.dispatchEvent(new Ev('load',{bubbles:false})); },0,false); } readAsText(b){ addTimer(()=>{ this.result=H.decode(b._bytes()); this.dispatchEvent(new Ev('load',{bubbles:false})); },0,false); } readAsDataURL(b){ addTimer(()=>{ this.result='data:;base64,'; this.dispatchEvent(new Ev('load',{bubbles:false})); },0,false); } },
  Worker:function(){ return hole({postMessage(){},terminate(){},addEventListener(){}}); },WebSocket:function(){ return hole({send(){},close(){},addEventListener(){}}); },Notification:hole(),speechSynthesis:hole({getVoices:()=>[],speak(){},cancel(){}}),SpeechSynthesisUtterance:function(){ return hole(); },
  DOMParser:class{ parseFromString(h){ const d=new El('html'); for(const n of parseFragment(h)) d.appendChild(n); d.documentElement=d; return d; } },XMLSerializer:class{ serializeToString(n){ return n.outerHTML||''; } },
  structuredClone:v=>JSON.parse(JSON.stringify(v)),reportError(e){ err(e,'reportError'); },GamepadEvent:Ev,FocusEvent:Ev,InputEvent:Ev,TouchEvent:undefined,
  console:{log(){},info(){},debug(){},warn(){},trace(){},group(){},groupEnd(){},groupCollapsed(){},table(){},time(){},timeEnd(){},timeLog(){},count(){},assert(){},dir(){},clear(){},error(...a){ if(lab.errors.length<40) lab.errors.push('console.error: '+a.map(x=>x&&x.stack?x.stack.split('\n')[0]:String(x)).join(' ').slice(0,300)); }} });
G.URL=H.URL; G.URL.createObjectURL=b=>{ lab.blobs.push(b); return 'blob:lab/'+(lab.blobs.length-1); }; G.URL.revokeObjectURL=()=>{};
G.TextEncoder=H.TextEncoder; G.TextDecoder=H.TextDecoder; G.atob=H.atob; G.btoa=H.btoa; G.crypto=H.crypto; G.URLSearchParams=H.URLSearchParams;
// ---- layout, hit test, render -------------------------------------------------------------------
let L=null; lab.dirty=true; let panelCv=null, panelKey='';
function vis(el){ let n=el; while(n instanceof El){ if(hidden(n)) return false; n=n.parentNode; } return true; }
function layout(){ if(L&&L.frame===lab.frame&&!lab.dirty) return L; lab.dirty=false; const cvs=[]; doc.body._walk(n=>{ if(n instanceof Canvas&&n._w>1&&n._h>1&&vis(n)) cvs.push(n); });
  const rects=new Map(); let main=null, mainA=0;
  for(const c of cvs){ let w=px(css(c,'width'),VW,0), h=px(css(c,'height'),VH,0); if(w&&!h) h=w*c._h/c._w; else if(h&&!w) w=h*c._w/c._h; else if(!w&&!h){ w=c._w; h=c._h; }
    const mw=px(css(c,'maxWidth'),VW,0), mh=px(css(c,'maxHeight'),VH,0); if(mw&&w>mw){ h*=mw/w; w=mw; } if(mh&&h>mh){ w*=mh/h; h=mh; }
    if(w>VW||h>VH){ const kk=Math.min(VW/w,VH/h); w*=kk; h*=kk; }
    w=Math.max(1,Math.round(w)); h=Math.max(1,Math.round(h)); rects.set(c,{x:0,y:0,w,h}); if(w*h>mainA){ mainA=w*h; main=c; } }
  let sy=4; const mr=main?rects.get(main):{x:0,y:0,w:VW,h:VH};
  for(const c of cvs){ const r=rects.get(c); if(Math.abs(r.w-mr.w)<=2&&Math.abs(r.h-mr.h)<=2){ r.x=Math.round((VW-r.w)/2); r.y=Math.round((VH-r.h)/2); } else { r.x=4; r.y=sy; sy+=r.h+4; } }
  const items=[]; const walk=(n,click)=>{ for(const c of n.childNodes){ if(c.nodeType!==1||c instanceof Canvas||c.tagName==='SCRIPT'||c.tagName==='STYLE'||c.tagName==='SVG'||c.tagName==='AUDIO') continue; if(hidden(c)) continue;
      const ck=click||c.tagName==='BUTTON'||c.tagName==='A'||c.tagName==='INPUT'||c.tagName==='SELECT'||typeof c.onclick==='function'||typeof c.onmousedown==='function'||typeof c.onmouseup==='function'||typeof c.onpointerdown==='function'||!!(c._l.click||c._l.mousedown||c._l.mouseup||c._l.pointerdown||c._l.pointerup||c._l.touchstart);
      let own=c.childNodes.filter(x=>x.nodeType===3).map(x=>x.data).join(' ').replace(/\s+/g,' ').trim(); if(c.tagName==='INPUT') own=c.value||c._attrs.value||c._attrs.placeholder||'[input]'; if(c.tagName==='IMG'&&ck) own='[img '+(c.id||c._attrs.alt||'')+']';
      if(!own&&ck&&!c.children.length) own='['+(c.id||c.className||c.tagName.toLowerCase())+']';
      if(own&&items.length<60) items.push({el:c,text:own.slice(0,70),click:ck}); walk(c,ck); } };
  walk(doc.body,false);
  const free=mr.x>=200; const pw=free?mr.x-8:Math.min(420,VW-8), rowH=22; const px0=4, py0=sy; items.forEach((it,i)=>{ it.r={x:px0,y:py0+i*rowH,w:pw,h:rowH-2}; });
  L={frame:lab.frame,cvs,rects,items,main,panel:{x:px0,y:py0,w:pw,h:items.length*rowH}}; return L; }
lab.rectOf=function(el){ const l=layout(); const r=l.rects.get(el); if(r) return r; const it=l.items.find(i=>i.el===el); if(it) return it.r; if(el instanceof Canvas||el instanceof Img) return {x:0,y:0,w:el.width,h:el.height};
  if(el===doc.body||el===doc.documentElement) return {x:0,y:0,w:VW,h:VH}; let c=null; if(el._walk) el._walk(n=>{ if(l.rects.get(n)){ c=l.rects.get(n); return false; } }); if(c) return c;
  const w=px(css(el,'width'),VW,VW), h=px(css(el,'height'),VH,VH); return {x:0,y:0,w,h}; };
lab.hit=function(x,y){ const l=layout(); for(const it of l.items){ const r=it.r; if(it.click&&x>=r.x&&x<r.x+r.w&&y>=r.y&&y<r.y+r.h) return it.el; }
  for(let i=l.cvs.length-1;i>=0;i--){ const r=l.rects.get(l.cvs[i]); if(x>=r.x&&x<r.x+r.w&&y>=r.y&&y<r.y+r.h&&css(l.cvs[i],'pointerEvents')!=='none') return l.cvs[i]; } return doc.body; };
const out=new Uint8Array(VW*VH*3);
lab.render=function(){ const l=layout(); const bg=C2D.parseColor(css(doc.body,'backgroundColor')||css(doc.documentElement,'backgroundColor')||'#fff'); const br=bg[3]?bg[0]:255, bgc=bg[3]?bg[1]:255, bb=bg[3]?bg[2]:255;
  if(br===bgc&&bgc===bb) out.fill(br); else for(let i=0;i<out.length;i+=3){ out[i]=br; out[i+1]=bgc; out[i+2]=bb; }
  const blit=(c,r)=>{ const s=c._px, sw=c._w, sh=c._h; const cb=css(c,'backgroundColor'); const cbg=cb?C2D.parseColor(cb):null; const kx=sw/r.w, ky=sh/r.h; const x0=Math.max(0,r.x), x1=Math.min(VW,r.x+r.w), y0=Math.max(0,r.y), y1=Math.min(VH,r.y+r.h);
    if(x1<=x0||y1<=y0) return; const xt=new Int32Array(x1-x0); for(let x=x0;x<x1;x++) xt[x-x0]=Math.min(sw-1,((x-r.x)*kx)|0)*4; const hasBg=!!(cbg&&cbg[3]);
    for(let y=y0;y<y1;y++){ const row=Math.min(sh-1,((y-r.y)*ky)|0)*sw*4; let o=(y*VW+x0)*3; const nx=x1-x0;
      for(let k=0;k<nx;k++,o+=3){ const j=row+xt[k]; const a=s[j+3];
        if(a===255){ out[o]=s[j]; out[o+1]=s[j+1]; out[o+2]=s[j+2]; } else { let R=out[o],Gc=out[o+1],B=out[o+2]; if(hasBg){ R=cbg[0]; Gc=cbg[1]; B=cbg[2]; } if(a===0){ if(hasBg){ out[o]=R; out[o+1]=Gc; out[o+2]=B; } continue; } const f=a/255; out[o]=R+(s[j]-R)*f; out[o+1]=Gc+(s[j+1]-Gc)*f; out[o+2]=B+(s[j+2]-B)*f; } } } };
  for(const c of l.cvs) blit(c,l.rects.get(c));
  if(l.items.length){ const key=l.items.map(i=>(i.click?'#':'')+i.text).join('\n')+l.panel.w; if(!panelCv){ panelCv=new Canvas(); }
    if(key!==panelKey){ panelKey=key; panelCv.width=l.panel.w; panelCv.height=Math.max(1,l.panel.h); const g=panelCv.getContext('2d'); g.fillStyle='rgba(16,18,28,0.82)'; g.fillRect(0,0,panelCv._w,panelCv._h); g.font='15px sans-serif'; g.textBaseline='middle';
      l.items.forEach((it,i)=>{ const y=i*22; if(it.click){ g.fillStyle='#2b4a78'; g.fillRect(1,y+1,Math.min(panelCv._w-2,g.measureText(it.text).width+16),19); } g.fillStyle=it.click?'#ffffff':'#d8d8d8'; g.fillText(it.text,8,y+11,panelCv._w-12); }); lab.dirty=false; }
    blit(panelCv,{x:l.panel.x,y:l.panel.y,w:panelCv._w,h:panelCv._h}); }
  return out; };
// ---- input --------------------------------------------------------------------------------------
const KEYS={ArrowLeft:[37,'ArrowLeft'],ArrowUp:[38,'ArrowUp'],ArrowRight:[39,'ArrowRight'],ArrowDown:[40,'ArrowDown'],Space:[32,'Space',' '],Enter:[13,'Enter'],Escape:[27,'Escape'],Tab:[9,'Tab'],Backspace:[8,'Backspace'],Shift:[16,'ShiftLeft'],Control:[17,'ControlLeft'],Alt:[18,'AltLeft'],Meta:[91,'MetaLeft'],
  ShiftLeft:[16,'ShiftLeft','Shift'],ShiftRight:[16,'ShiftRight','Shift'],ControlLeft:[17,'ControlLeft','Control'],ControlRight:[17,'ControlRight','Control'],AltLeft:[18,'AltLeft','Alt'],Delete:[46,'Delete'],Home:[36,'Home'],End:[35,'End'],PageUp:[33,'PageUp'],PageDown:[34,'PageDown'],Insert:[45,'Insert'],CapsLock:[20,'CapsLock'],
  ',':[188,'Comma'],'.':[190,'Period'],'/':[191,'Slash'],';':[186,'Semicolon'],"'":[222,'Quote'],'[':[219,'BracketLeft'],']':[221,'BracketRight'],'\\':[220,'Backslash'],'-':[189,'Minus'],'=':[187,'Equal'],'`':[192,'Backquote']};
const mods={shift:false,ctrl:false,alt:false,meta:false}; const ptr={x:0,y:0,buttons:0,target:null,downTarget:null};
function keyEv(type,name){ let key=name,code=name,kc=0; const K=KEYS[name];
  if(K){ kc=K[0]; code=K[1]; key=K[2]!==undefined?K[2]:name; } else if(/^F\d+$/.test(name)){ kc=111+parseInt(name.slice(1)); } else if(name.length===1){ const ch=name; if(/[a-z]/i.test(ch)){ code='Key'+ch.toUpperCase(); kc=ch.toUpperCase().charCodeAt(0); key=mods.shift?ch.toUpperCase():ch.toLowerCase(); } else if(/[0-9]/.test(ch)){ code='Digit'+ch; kc=ch.charCodeAt(0); } else kc=ch.charCodeAt(0); }
  return new Ev(type,{key,code,keyCode:kc,which:kc,charCode:type==='keypress'?key.charCodeAt(0):0,repeat:false,location:0,shiftKey:mods.shift,ctrlKey:mods.ctrl,altKey:mods.alt,metaKey:mods.meta,view:G}); }
function mouseEv(type,target,extra){ const r=target instanceof El?lab.rectOf(target):{x:0,y:0}; return new Ev(type,Object.assign({clientX:ptr.x,clientY:ptr.y,pageX:ptr.x,pageY:ptr.y,screenX:ptr.x,screenY:ptr.y,x:ptr.x,y:ptr.y,offsetX:ptr.x-r.x,offsetY:ptr.y-r.y,layerX:ptr.x-r.x,layerY:ptr.y-r.y,movementX:0,movementY:0,button:0,buttons:ptr.buttons,
  shiftKey:mods.shift,ctrlKey:mods.ctrl,altKey:mods.alt,metaKey:mods.meta,pointerId:1,pointerType:'mouse',isPrimary:true,pressure:ptr.buttons?0.5:0,width:1,height:1,detail:type==='click'||type==='mousedown'||type==='mouseup'?1:0,view:G,relatedTarget:null,target},extra)); }
lab.click=function(el,e){ el.dispatchEvent(mouseEv('click',el,e)); const a=el.tagName==='A'?el:(el.closest?el.closest('a'):null); if(a){ const h=a._attrs.href||a.href; if(h&&!/^(#|javascript:)/i.test(h)) lab.navigated=true; } };
const BTN={left:0,middle:1,right:2}, BM={left:1,right:2,middle:4};
lab.input=function(evs){ for(const e of evs){ try{
  if(e.t==='kd'||e.t==='ku'){ const nm=e.key; const down=e.t==='kd'; if(/^Shift/.test(nm)) mods.shift=down; else if(/^Control/.test(nm)) mods.ctrl=down; else if(/^Alt/.test(nm)) mods.alt=down; else if(/^Meta/.test(nm)) mods.meta=down;
    const tg=doc.activeElement&&doc.activeElement._inDoc&&doc.activeElement._inDoc()?doc.activeElement:doc.body; const ev=keyEv(down?'keydown':'keyup',nm); tg.dispatchEvent(ev);
    if(down&&!ev.defaultPrevented&&(ev.key.length===1||nm==='Enter')) tg.dispatchEvent(keyEv('keypress',nm)); }
  else if(e.t==='mm'){ const mx=e.x-ptr.x, my=e.y-ptr.y; ptr.x=e.x; ptr.y=e.y; const tg=lab.hit(e.x,e.y); if(tg!==ptr.target){ if(ptr.target){ ptr.target.dispatchEvent(mouseEv('mouseout',ptr.target)); ptr.target.dispatchEvent(mouseEv('mouseleave',ptr.target,{bubbles:false})); } ptr.target=tg; tg.dispatchEvent(mouseEv('mouseover',tg)); tg.dispatchEvent(mouseEv('mouseenter',tg,{bubbles:false})); tg.dispatchEvent(mouseEv('pointerenter',tg,{bubbles:false})); }
    tg.dispatchEvent(mouseEv('pointermove',tg,{movementX:mx,movementY:my})); tg.dispatchEvent(mouseEv('mousemove',tg,{movementX:mx,movementY:my})); }
  else if(e.t==='md'){ const tg=lab.hit(ptr.x,ptr.y); ptr.target=tg; ptr.buttons|=BM[e.b]; ptr.downTarget=tg; const x={button:BTN[e.b]}; tg.dispatchEvent(mouseEv('pointerdown',tg,x)); tg.dispatchEvent(mouseEv('mousedown',tg,x)); if(tg.tabIndex>=0||tg.tagName==='INPUT') doc.activeElement=tg; if(e.b==='right') tg.dispatchEvent(mouseEv('contextmenu',tg,x)); }
  else if(e.t==='mu'){ const tg=lab.hit(ptr.x,ptr.y); ptr.buttons&=~BM[e.b]; const x={button:BTN[e.b]}; tg.dispatchEvent(mouseEv('pointerup',tg,x)); tg.dispatchEvent(mouseEv('mouseup',tg,x)); if(e.b==='left'&&(tg===ptr.downTarget||(ptr.downTarget&&ptr.downTarget.contains&&ptr.downTarget.contains(tg)))) lab.click(tg,x); else if(e.b==='middle') tg.dispatchEvent(mouseEv('auxclick',tg,x)); }
  else if(e.t==='wh'){ const tg=lab.hit(ptr.x,ptr.y); tg.dispatchEvent(mouseEv('wheel',tg,{deltaX:e.dx,deltaY:e.dy,deltaZ:0,deltaMode:0,wheelDelta:-e.dy,wheelDeltaY:-e.dy,wheelDeltaX:-e.dx})); }
  }catch(x){ err(x,'input'); } } };
lab.loaded=function(){ doc.readyState='interactive'; doc.dispatchEvent(new Ev('readystatechange',{bubbles:false})); doc.dispatchEvent(new Ev('DOMContentLoaded')); doc.readyState='complete'; doc.dispatchEvent(new Ev('readystatechange',{bubbles:false}));
  const ev=new Ev('load',{bubbles:false}); ev.target=doc; win._fire(ev); if(typeof doc.body.onload==='function'&&doc.body.onload!==G.onload) safe(doc.body.onload,G,[ev],'body.onload'); win.dispatchEvent(new Ev('pageshow',{bubbles:false})); win.dispatchEvent(new Ev('focus',{bubbles:false})); };
})();
