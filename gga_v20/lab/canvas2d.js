'use strict';
// Software Canvas 2D for the browserless lab. RGBA, non-premultiplied, no anti-aliasing (images: nearest).
const NAMED = {black:'#000',white:'#fff',red:'#f00',green:'#008000',blue:'#00f',yellow:'#ff0',orange:'#ffa500',purple:'#800080',
  gray:'#808080',grey:'#808080',cyan:'#0ff',aqua:'#0ff',magenta:'#f0f',fuchsia:'#f0f',lime:'#0f0',pink:'#ffc0cb',brown:'#a52a2a',
  silver:'#c0c0c0',gold:'#ffd700',navy:'#000080',teal:'#008080',maroon:'#800000',olive:'#808000',darkgray:'#a9a9a9',darkgrey:'#a9a9a9',
  lightgray:'#d3d3d3',lightgrey:'#d3d3d3',darkred:'#8b0000',darkgreen:'#006400',darkblue:'#00008b',lightblue:'#add8e6',
  lightgreen:'#90ee90',skyblue:'#87ceeb',violet:'#ee82ee',indigo:'#4b0082',crimson:'#dc143c',coral:'#ff7f50',salmon:'#fa8072',
  khaki:'#f0e68c',tan:'#d2b48c',beige:'#f5f5dc',ivory:'#fffff0',dimgray:'#696969',dimgrey:'#696969',slategray:'#708090',
  tomato:'#ff6347',orangered:'#ff4500',hotpink:'#ff69b4',deeppink:'#ff1493',turquoise:'#40e0d0',limegreen:'#32cd32',
  forestgreen:'#228b22',seagreen:'#2e8b57',royalblue:'#4169e1',steelblue:'#4682b4',dodgerblue:'#1e90ff',deepskyblue:'#00bfff',
  midnightblue:'#191970',firebrick:'#b22222',chocolate:'#d2691e',sienna:'#a0522d',peru:'#cd853f',goldenrod:'#daa520',
  darkorange:'#ff8c00',lightyellow:'#ffffe0',whitesmoke:'#f5f5f5',gainsboro:'#dcdcdc',lavender:'#e6e6fa',plum:'#dda0dd',
  orchid:'#da70d6',darkviolet:'#9400d3',darkmagenta:'#8b008b',darkcyan:'#008b8b',lightcyan:'#e0ffff',aquamarine:'#7fffd4',
  springgreen:'#00ff7f',chartreuse:'#7fff00',greenyellow:'#adff2f',yellowgreen:'#9acd32',olivedrab:'#6b8e23',darkslategray:'#2f4f4f',
  darkslategrey:'#2f4f4f',lightslategray:'#778899',cornflowerblue:'#6495ed',mediumblue:'#0000cd',slateblue:'#6a5acd',
  mediumpurple:'#9370db',rebeccapurple:'#663399',wheat:'#f5deb3',snow:'#fffafa',mintcream:'#f5fffa',azure:'#f0ffff',
  lightpink:'#ffb6c1',lightcoral:'#f08080',indianred:'#cd5c5c',darksalmon:'#e9967a',lightsalmon:'#ffa07a',sandybrown:'#f4a460',
  burlywood:'#deb887',rosybrown:'#bc8f8f',saddlebrown:'#8b4513',darkkhaki:'#bdb76b',palegreen:'#98fb98',lightseagreen:'#20b2aa',
  cadetblue:'#5f9ea0',powderblue:'#b0e0e6',lightskyblue:'#87cefa',thistle:'#d8bfd8',mediumvioletred:'#c71585',transparent:'rgba(0,0,0,0)'};
const ccache = new Map();
function hue(p,q,t){ if(t<0)t+=1; if(t>1)t-=1; if(t<1/6)return p+(q-p)*6*t; if(t<1/2)return q; if(t<2/3)return p+(q-p)*(2/3-t)*6; return p; }
function parseColor(s){
  if (typeof s !== 'string') return [0,0,0,255];
  let c = ccache.get(s); if (c) return c;
  let t = s.trim().toLowerCase(), r=0,g=0,b=0,a=255;
  if (NAMED[t]) t = NAMED[t];
  if (t[0]==='#'){
    const h=t.slice(1);
    if (h.length===3||h.length===4){ r=parseInt(h[0]+h[0],16); g=parseInt(h[1]+h[1],16); b=parseInt(h[2]+h[2],16); if(h.length===4)a=parseInt(h[3]+h[3],16); }
    else { r=parseInt(h.slice(0,2),16); g=parseInt(h.slice(2,4),16); b=parseInt(h.slice(4,6),16); if(h.length>=8)a=parseInt(h.slice(6,8),16); }
  } else {
    const m=t.match(/^(rgba?|hsla?)\(([^)]*)\)/);
    if (m){
      const p=m[2].split(/[\s,\/]+/).filter(x=>x.length);
      const num=(x,sc)=>x.endsWith('%')?parseFloat(x)/100*sc:parseFloat(x);
      if (m[1][0]==='r'){ r=num(p[0],255); g=num(p[1],255); b=num(p[2],255); }
      else { let hh=((parseFloat(p[0])%360)+360)%360/360, ss=num(p[1],1), ll=num(p[2],1); if(ss>1)ss/=100; if(ll>1)ll/=100;
        if(ss===0){ r=g=b=ll*255; } else { const q=ll<.5?ll*(1+ss):ll+ss-ll*ss, pp=2*ll-q; r=hue(pp,q,hh+1/3)*255; g=hue(pp,q,hh)*255; b=hue(pp,q,hh-1/3)*255; } }
      if (p.length>3) a=num(p[3],1)*255;
    }
  }
  c=[(r||0)&255|0,(g||0)&255|0,(b||0)&255|0,Math.max(0,Math.min(255,Math.round(isNaN(a)?255:a)))];
  c[0]=Math.max(0,Math.min(255,Math.round(r||0))); c[1]=Math.max(0,Math.min(255,Math.round(g||0))); c[2]=Math.max(0,Math.min(255,Math.round(b||0)));
  if (ccache.size<5000) ccache.set(s,c);
  return c;
}
class Gradient { constructor(kind,a){ this.kind=kind; this.a=a; this.stops=[]; this.lut=null; }
  addColorStop(o,c){ this.stops.push([Math.max(0,Math.min(1,+o||0)),parseColor(c)]); this.lut=null; }
  build(){ if(this.lut) return this.lut; const L=new Uint8Array(1024); const s=this.stops.slice().sort((x,y)=>x[0]-y[0]);
    if(!s.length) s.push([0,[0,0,0,0]]);
    for(let i=0;i<256;i++){ const t=i/255; let j=0; while(j<s.length-1&&s[j+1][0]<t) j++; const A=s[j], B=s[Math.min(j+1,s.length-1)];
      let f=B[0]>A[0]?(t-A[0])/(B[0]-A[0]):0; f=Math.max(0,Math.min(1,f)); if(t<=A[0]) f=0;
      for(let k=0;k<4;k++) L[i*4+k]=A[1][k]+(B[1][k]-A[1][k])*f; }
    return this.lut=L; } }
class Pattern { constructor(img,rep){ this.img=img; this.rep=rep; } setTransform(){} }
let ATLAS=null;
function setAtlas(a){ ATLAS=a; }
class Path2D { constructor(d){ this.ops=[]; if(d instanceof Path2D) this.ops=d.ops.slice(); else if(typeof d==='string') svgPath(d,this); }
  addPath(p){ this.ops.push(...p.ops); } }
for (const n of ['moveTo','lineTo','closePath','rect','arc','arcTo','ellipse','quadraticCurveTo','bezierCurveTo','roundRect'])
  Path2D.prototype[n]=function(...a){ this.ops.push([n,a]); };
function svgPath(d,p){ const tk=d.match(/[a-zA-Z]|-?\d*\.?\d+(?:e[-+]?\d+)?/g)||[]; let i=0,cx=0,cy=0,sx=0,sy=0,cmd='';
  const n=()=>parseFloat(tk[i++]);
  while(i<tk.length){ if(/[a-zA-Z]/.test(tk[i])) cmd=tk[i++]; const rel=cmd===cmd.toLowerCase(), C=cmd.toUpperCase();
    if(C==='M'){ let x=n(),y=n(); if(rel){x+=cx;y+=cy;} p.moveTo(x,y); cx=sx=x; cy=sy=y; cmd=rel?'l':'L'; }
    else if(C==='L'){ let x=n(),y=n(); if(rel){x+=cx;y+=cy;} p.lineTo(x,y); cx=x; cy=y; }
    else if(C==='H'){ let x=n(); if(rel)x+=cx; p.lineTo(x,cy); cx=x; }
    else if(C==='V'){ let y=n(); if(rel)y+=cy; p.lineTo(cx,y); cy=y; }
    else if(C==='C'){ let a=[n(),n(),n(),n(),n(),n()]; if(rel) for(let k=0;k<6;k++) a[k]+=k%2?cy:cx; p.bezierCurveTo(...a); cx=a[4]; cy=a[5]; }
    else if(C==='Q'){ let a=[n(),n(),n(),n()]; if(rel) for(let k=0;k<4;k++) a[k]+=k%2?cy:cx; p.quadraticCurveTo(...a); cx=a[2]; cy=a[3]; }
    else if(C==='A'){ n();n();n();n();n(); let x=n(),y=n(); if(rel){x+=cx;y+=cy;} p.lineTo(x,y); cx=x; cy=y; }
    else if(C==='Z'){ p.closePath(); cx=sx; cy=sy; }
    else { i++; } } }
class Ctx {
  constructor(cv){ this.canvas=cv; this._stack=[]; this._reset(); }
  _reset(){ this._m=[1,0,0,1,0,0]; this.fillStyle='#000'; this.strokeStyle='#000'; this.globalAlpha=1; this.lineWidth=1; this.font='10px sans-serif';
    this.textAlign='start'; this.textBaseline='alphabetic'; this.globalCompositeOperation='source-over'; this._clip=null; this._path=[]; this._cur=null;
    this.lineCap='butt'; this.lineJoin='miter'; this.miterLimit=10; this.shadowBlur=0; this.shadowColor='rgba(0,0,0,0)'; this.shadowOffsetX=0; this.shadowOffsetY=0;
    this.imageSmoothingEnabled=true; this.lineDashOffset=0; this._dash=[]; this.filter='none'; this.direction='ltr'; this.letterSpacing='0px'; }
  save(){ this._stack.push({m:this._m.slice(),f:this.fillStyle,s:this.strokeStyle,ga:this.globalAlpha,lw:this.lineWidth,font:this.font,ta:this.textAlign,
    tb:this.textBaseline,gco:this.globalCompositeOperation,clip:this._clip&&this._clip.slice(),lc:this.lineCap,lj:this.lineJoin,dash:this._dash}); }
  restore(){ const s=this._stack.pop(); if(!s) return; this._m=s.m; this.fillStyle=s.f; this.strokeStyle=s.s; this.globalAlpha=s.ga; this.lineWidth=s.lw; this.font=s.font;
    this.textAlign=s.ta; this.textBaseline=s.tb; this.globalCompositeOperation=s.gco; this._clip=s.clip; this.lineCap=s.lc; this.lineJoin=s.lj; this._dash=s.dash; }
  setTransform(a,b,c,d,e,f){ if(a&&typeof a==='object'){ this._m=[a.a,a.b,a.c,a.d,a.e,a.f]; } else if(a===undefined) this._m=[1,0,0,1,0,0]; else this._m=[+a,+b,+c,+d,+e,+f]; }
  resetTransform(){ this._m=[1,0,0,1,0,0]; }
  getTransform(){ const m=this._m; return {a:m[0],b:m[1],c:m[2],d:m[3],e:m[4],f:m[5],is2D:true}; }
  transform(a,b,c,d,e,f){ const m=this._m; this._m=[m[0]*a+m[2]*b,m[1]*a+m[3]*b,m[0]*c+m[2]*d,m[1]*c+m[3]*d,m[0]*e+m[2]*f+m[4],m[1]*e+m[3]*f+m[5]]; }
  translate(x,y){ this.transform(1,0,0,1,+x||0,+y||0); }
  scale(x,y){ this.transform(+x,0,0,y===undefined?+x:+y,0,0); }
  rotate(r){ const c=Math.cos(r),s=Math.sin(r); this.transform(c,s,-s,c,0,0); }
  _pt(x,y){ const m=this._m; return [m[0]*x+m[2]*y+m[4],m[1]*x+m[3]*y+m[5]]; }
  _sc(){ const m=this._m; return Math.sqrt(Math.abs(m[0]*m[3]-m[1]*m[2]))||1; }
  setLineDash(d){ this._dash=d||[]; } getLineDash(){ return this._dash; }
  beginPath(){ this._path=[]; this._cur=null; }
  moveTo(x,y){ const p=this._pt(+x,+y); this._cur={pts:[p],closed:false}; this._path.push(this._cur); }
  lineTo(x,y){ if(!this._cur) return this.moveTo(x,y); this._cur.pts.push(this._pt(+x,+y)); }
  closePath(){ if(this._cur&&this._cur.pts.length){ this._cur.closed=true; const p=this._cur.pts[0]; this._cur={pts:[p.slice()],closed:false}; this._path.push(this._cur); } }
  rect(x,y,w,h){ this.moveTo(x,y); this.lineTo(x+w,y); this.lineTo(x+w,y+h); this.lineTo(x,y+h); this.closePath(); }
  roundRect(x,y,w,h){ this.rect(x,y,w,h); }
  arc(x,y,r,a0,a1,ccw){ this.ellipse(x,y,r,r,0,a0,a1,ccw); }
  ellipse(x,y,rx,ry,rot,a0,a1,ccw){ x=+x;y=+y;rx=Math.abs(+rx);ry=Math.abs(+ry); if(!isFinite(x+y+rx+ry+a0+a1)) return;
    let d=a1-a0; const T=2*Math.PI;
    if(!ccw){ if(d<0) d=((d%T)+T)%T; else if(d>T) d=T; } else { if(d>0) d=((d%T)-T)%T; else if(d<-T) d=-T; }
    const n=Math.max(6,Math.min(72,Math.ceil(Math.abs(d)/T*Math.max(12,Math.sqrt(Math.max(rx,ry)*this._sc())*6))));
    const cr=Math.cos(rot||0), sr=Math.sin(rot||0);
    for(let i=0;i<=n;i++){ const a=a0+d*i/n, px=rx*Math.cos(a), py=ry*Math.sin(a); this.lineTo(x+px*cr-py*sr,y+px*sr+py*cr); } }
  arcTo(x1,y1,x2,y2,r){ this.lineTo(x1,y1); }
  _inv(px,py){ const m=this._m, det=m[0]*m[3]-m[1]*m[2]||1; const x=px-m[4], y=py-m[5]; return [(m[3]*x-m[2]*y)/det,(-m[1]*x+m[0]*y)/det]; }
  quadraticCurveTo(cx,cy,x,y){ if(!this._cur) this.moveTo(cx,cy); const p0=this._cur.pts[this._cur.pts.length-1], c=this._pt(cx,cy), p=this._pt(x,y);
    for(let i=1;i<=10;i++){ const t=i/10,u=1-t; this._cur.pts.push([u*u*p0[0]+2*u*t*c[0]+t*t*p[0],u*u*p0[1]+2*u*t*c[1]+t*t*p[1]]); } }
  bezierCurveTo(ax,ay,bx,by,x,y){ if(!this._cur) this.moveTo(ax,ay); const p0=this._cur.pts[this._cur.pts.length-1], a=this._pt(ax,ay), b=this._pt(bx,by), p=this._pt(x,y);
    for(let i=1;i<=14;i++){ const t=i/14,u=1-t; this._cur.pts.push([u*u*u*p0[0]+3*u*u*t*a[0]+3*u*t*t*b[0]+t*t*t*p[0],u*u*u*p0[1]+3*u*u*t*a[1]+3*u*t*t*b[1]+t*t*t*p[1]]); } }
  _usePath(p){ if(p instanceof Path2D){ this.beginPath(); for(const [n,a] of p.ops) this[n](...a); } }
  // ---- painting -------------------------------------------------------------------------------
  _paint(style){
    if (style instanceof Gradient){ const L=style.build(), g=style, self=this, m=this._m.slice(), det=m[0]*m[3]-m[1]*m[2]||1;
      const a=g.a; let f;
      if (g.kind==='l'){ const dx=a[2]-a[0], dy=a[3]-a[1], dd=dx*dx+dy*dy||1; f=(ux,uy)=>((ux-a[0])*dx+(uy-a[1])*dy)/dd; }
      else if (g.kind==='r'){ const dr=(a[5]-a[2])||1; f=(ux,uy)=>(Math.hypot(ux-a[3],uy-a[4])-a[2])/dr; }
      else f=(ux,uy)=>((Math.atan2(uy-a[2],ux-a[1])-a[0])/(2*Math.PI)%1+1)%1;
      return {fn:(px,py,out)=>{ const x=px+.5-m[4], y=py+.5-m[5]; let t=f((m[3]*x-m[2]*y)/det,(-m[1]*x+m[0]*y)/det);
        t=t<0?0:t>1?1:t; const i=(t*255|0)*4; out[0]=L[i]; out[1]=L[i+1]; out[2]=L[i+2]; out[3]=L[i+3]; }}; }
    if (style instanceof Pattern){ const im=style.img, px=im&&im._px, w=im&&im._w, h=im&&im._h; if(!px||!w||!h) return {c:[0,0,0,0]};
      const m=this._m.slice(), det=m[0]*m[3]-m[1]*m[2]||1;
      return {fn:(X,Y,out)=>{ const x=X+.5-m[4], y=Y+.5-m[5]; let u=Math.floor((m[3]*x-m[2]*y)/det)%w, v=Math.floor((-m[1]*x+m[0]*y)/det)%h; if(u<0)u+=w; if(v<0)v+=h;
        const i=(v*w+u)*4; out[0]=px[i]; out[1]=px[i+1]; out[2]=px[i+2]; out[3]=px[i+3]; }}; }
    return {c:parseColor(style)};
  }
  _span(y,x0,x1,P){ // fill pixels [x0,x1) on row y
    const cv=this.canvas, W=cv._w, H=cv._h; if(y<0||y>=H) return; let c0=0,c1=W; const cl=this._clip;
    if(cl){ if(y<cl[1]||y>=cl[3]) return; c0=cl[0]; c1=cl[2]; }
    if(x0<c0)x0=c0; if(x1>c1)x1=c1; if(x0<0)x0=0; if(x1>W)x1=W; if(x1<=x0) return;
    const d=cv._px, ga=this.globalAlpha, op=this.globalCompositeOperation; let i=(y*W+x0)*4;
    if (P.c){ const c=P.c; const sa=c[3]*ga/255; if(sa<=0&&op!=='copy') return;
      if (op==='source-over'){
        if (sa>=0.999){ const u=cv._u32, v=(255<<24|c[2]<<16|c[1]<<8|c[0])>>>0; u.fill(v,y*W+x0,y*W+x1); return; }
        const r=c[0],g=c[1],b=c[2];
        for(let x=x0;x<x1;x++,i+=4){ const da=d[i+3]; if(da===255){ d[i]+=(r-d[i])*sa; d[i+1]+=(g-d[i+1])*sa; d[i+2]+=(b-d[i+2])*sa; }
          else { const dA=da/255, oa=sa+dA*(1-sa); if(oa>0){ d[i]=(r*sa+d[i]*dA*(1-sa))/oa; d[i+1]=(g*sa+d[i+1]*dA*(1-sa))/oa; d[i+2]=(b*sa+d[i+2]*dA*(1-sa))/oa; } d[i+3]=oa*255; } }
        return; }
      for(let x=x0;x<x1;x++,i+=4) this._blend(d,i,c[0],c[1],c[2],sa,op);
      return; }
    const o=[0,0,0,0];
    if(op==='source-over'){ for(let x=x0;x<x1;x++,i+=4){ P.fn(x,y,o); const sa=o[3]*ga/255; if(sa<=0) continue; if(d[i+3]===255){ d[i]+=(o[0]-d[i])*sa; d[i+1]+=(o[1]-d[i+1])*sa; d[i+2]+=(o[2]-d[i+2])*sa; } else this._blend(d,i,o[0],o[1],o[2],sa,op); } return; }
    for(let x=x0;x<x1;x++,i+=4){ P.fn(x,y,o); const sa=o[3]*ga/255; if(sa>0||op==='copy') this._blend(d,i,o[0],o[1],o[2],sa,op); }
  }
  _blend(d,i,r,g,b,sa,op){ const dA=d[i+3]/255;
    switch(op){
      case 'lighter': case 'screen': case 'color-dodge': case 'lighten': d[i]+=r*sa; d[i+1]+=g*sa; d[i+2]+=b*sa; d[i+3]=Math.min(255,d[i+3]+sa*255); return;
      case 'destination-out': d[i+3]=dA*(1-sa)*255; return;
      case 'destination-in': d[i+3]=dA*sa*255; return;
      case 'destination-over': { const oa=dA+sa*(1-dA); if(oa>0){ d[i]=(d[i]*dA+r*sa*(1-dA))/oa; d[i+1]=(d[i+1]*dA+g*sa*(1-dA))/oa; d[i+2]=(d[i+2]*dA+b*sa*(1-dA))/oa; } d[i+3]=oa*255; return; }
      case 'source-atop': case 'source-in': if(dA<=0) return; d[i]+=(r-d[i])*sa; d[i+1]+=(g-d[i+1])*sa; d[i+2]+=(b-d[i+2])*sa; return;
      case 'copy': d[i]=r; d[i+1]=g; d[i+2]=b; d[i+3]=sa*255; return;
      case 'multiply': case 'darken': d[i]=d[i]*(1-sa)+d[i]*r/255*sa; d[i+1]=d[i+1]*(1-sa)+d[i+1]*g/255*sa; d[i+2]=d[i+2]*(1-sa)+d[i+2]*b/255*sa; return;
      default: { if(dA>=1){ d[i]+=(r-d[i])*sa; d[i+1]+=(g-d[i+1])*sa; d[i+2]+=(b-d[i+2])*sa; return; }
        const oa=sa+dA*(1-sa); if(oa>0){ d[i]=(r*sa+d[i]*dA*(1-sa))/oa; d[i+1]=(g*sa+d[i+1]*dA*(1-sa))/oa; d[i+2]=(b*sa+d[i+2]*dA*(1-sa))/oa; } d[i+3]=oa*255; }
    } }
  _fillPolys(polys,P,evenodd){ // polys: arrays of [x,y] device points, implicitly closed; union by winding
    let y0=1e9,y1=-1e9,ne=0; let E=this._E; if(!E) E=this._E=new Float64Array(4096);
    for(const p of polys){ const n=p.length; if(n<3) continue;
      for(let i=0;i<n;i++){ const a=p[i], b=p[i+1===n?0:i+1]; const ax=a[0],ay=a[1],bx=b[0],by=b[1]; if(ay===by||!(ax-ax===0&&ay-ay===0&&bx-bx===0&&by-by===0)) continue;
        if(ne*5+5>E.length){ const t=new Float64Array(E.length*2); t.set(E); E=this._E=t; }
        const k=ne*5; if(ay<by){ E[k]=ax; E[k+1]=ay; E[k+2]=bx; E[k+3]=by; E[k+4]=1; } else { E[k]=bx; E[k+1]=by; E[k+2]=ax; E[k+3]=ay; E[k+4]=-1; } ne++;
        if(ay<y0)y0=ay; if(ay>y1)y1=ay; if(by<y0)y0=by; if(by>y1)y1=by; } }
    if(!ne) return; const H=this.canvas._h; let ys=Math.max(0,Math.floor(y0)), ye=Math.min(H-1,Math.ceil(y1));
    if(this._clip){ ys=Math.max(ys,this._clip[1]); ye=Math.min(ye,this._clip[3]-1); } if(ye<ys) return;
    let ord=this._ord; if(!ord||ord.length<ne) ord=this._ord=new Int32Array(Math.max(1024,ne*2)); for(let i=0;i<ne;i++) ord[i]=i;
    if(ne>1){ const o=ord.subarray(0,ne); if(ne<24){ for(let i=1;i<ne;i++){ const v=o[i], kv=E[v*5+1]; let j=i-1; while(j>=0&&E[o[j]*5+1]>kv){ o[j+1]=o[j]; j--; } o[j+1]=v; } } else o.sort((a,b)=>E[a*5+1]-E[b*5+1]); }
    let act=this._act; if(!act||act.length<ne) act=this._act=new Int32Array(Math.max(1024,ne*2)); let na=0, next=0;
    let xs=this._xs, ws=this._ws; if(!xs||xs.length<ne){ xs=this._xs=new Float64Array(Math.max(1024,ne*2)); ws=this._ws=new Int8Array(Math.max(1024,ne*2)); }
    for(let y=ys;y<=ye;y++){ const yc=y+0.5;
      while(next<ne&&E[ord[next]*5+1]<=yc) act[na++]=ord[next++];
      let m=0, c=0; for(let i=0;i<na;i++){ const k=act[i]*5; if(E[k+3]>yc){ act[m++]=act[i]; const x=E[k]+(yc-E[k+1])*(E[k+2]-E[k])/(E[k+3]-E[k+1]); let j=c-1; while(j>=0&&xs[j]>x){ xs[j+1]=xs[j]; ws[j+1]=ws[j]; j--; } xs[j+1]=x; ws[j+1]=E[k+4]; c++; } } na=m;
      if(c<2){ if(next>=ne&&na===0) break; continue; }
      let w=0; for(let k=0;k<c-1;k++){ w+=ws[k]; if(evenodd?((k+1)&1):(w!==0)){ const a=Math.round(xs[k]), b=Math.round(xs[k+1]); if(b>a) this._span(y,a,b,P); } } }
  }
  fill(a,b){ let rule=a; if(a instanceof Path2D){ this._usePath(a); rule=b; } this._fillPolys(this._path.map(s=>s.pts),this._paint(this.fillStyle),rule==='evenodd'); }
  stroke(p){ if(p instanceof Path2D) this._usePath(p); this._strokePath(this._path,this._paint(this.strokeStyle)); }
  _strokePath(path,P){ const hw=Math.max(0.5,this.lineWidth*this._sc()/2), polys=[];
    const round=hw>1.2&&(this.lineJoin==='round'||this.lineCap==='round'||hw>2.5);
    for(const s of path){ const pts=s.pts, n=pts.length; if(n<1) continue; const m=s.closed?n:n-1;
      if(n===1) continue;
      for(let i=0;i<m;i++){ const a=pts[i], b=pts[(i+1)%n]; let dx=b[0]-a[0], dy=b[1]-a[1]; const L=Math.hypot(dx,dy); if(!(L>1e-9)) continue;
        if((dx===0||dy===0)&&!round){ const xa=Math.round(Math.min(a[0],b[0])-hw), xb=Math.max(xa+1,Math.round(Math.max(a[0],b[0])+hw)), ya=Math.max(0,Math.round(Math.min(a[1],b[1])-hw)), yb=Math.min(this.canvas._h,Math.max(ya+1,Math.round(Math.max(a[1],b[1])+hw))); for(let yy=ya;yy<yb;yy++) this._span(yy,xa,xb,P); continue; }
        dx=dx/L*hw; dy=dy/L*hw;
        const ext=this.lineCap==='square'?1:0;
        polys.push([[a[0]-dy-dx*ext,a[1]+dx-dy*ext],[b[0]-dy+dx*ext,b[1]+dx+dy*ext],[b[0]+dy+dx*ext,b[1]-dx+dy*ext],[a[0]+dy-dx*ext,a[1]-dx-dy*ext]]);
        if(round||(hw>1.2&&i>0)){ const q=[]; for(let k=0;k<8;k++){ const t=-k*Math.PI/4; q.push([a[0]+hw*Math.cos(t),a[1]+hw*Math.sin(t)]); } polys.push(q); } } 
      if(round&&!s.closed){ const a=pts[n-1], q=[]; for(let k=0;k<8;k++){ const t=-k*Math.PI/4; q.push([a[0]+hw*Math.cos(t),a[1]+hw*Math.sin(t)]); } polys.push(q); } }
    this._fillPolys(polys,P,false); }
  clip(a){ if(a instanceof Path2D) this._usePath(a); let x0=1e9,y0=1e9,x1=-1e9,y1=-1e9; for(const s of this._path) for(const p of s.pts){ if(p[0]<x0)x0=p[0]; if(p[0]>x1)x1=p[0]; if(p[1]<y0)y0=p[1]; if(p[1]>y1)y1=p[1]; }
    if(x1<x0) return; const c=[Math.max(0,Math.round(x0)),Math.max(0,Math.round(y0)),Math.min(this.canvas._w,Math.round(x1)),Math.min(this.canvas._h,Math.round(y1))];
    if(this._clip){ c[0]=Math.max(c[0],this._clip[0]); c[1]=Math.max(c[1],this._clip[1]); c[2]=Math.min(c[2],this._clip[2]); c[3]=Math.min(c[3],this._clip[3]); } this._clip=c; }
  isPointInPath(a,b,c){ let x=a,y=b; if(a instanceof Path2D){ this._usePath(a); x=b; y=c; } let w=0; for(const s of this._path){ const p=s.pts,n=p.length; for(let i=0;i<n;i++){ const A=p[i],B=p[(i+1)%n];
      if((A[1]<=y)!==(B[1]<=y)){ const xi=A[0]+(y-A[1])*(B[0]-A[0])/(B[1]-A[1]); if(xi>x) w+=A[1]<B[1]?1:-1; } } } return w!==0; }
  isPointInStroke(){ return false; }
  _axis(){ const m=this._m; return m[1]===0&&m[2]===0; }
  fillRect(x,y,w,h){ x=+x;y=+y;w=+w;h=+h; if(!isFinite(x+y+w+h)) return; const P=this._paint(this.fillStyle);
    if(this._axis()){ const m=this._m; let X0=m[0]*x+m[4], X1=m[0]*(x+w)+m[4], Y0=m[3]*y+m[5], Y1=m[3]*(y+h)+m[5]; if(X1<X0){const t=X0;X0=X1;X1=t;} if(Y1<Y0){const t=Y0;Y0=Y1;Y1=t;}
      const xa=Math.round(X0), xb=Math.round(X1), ya=Math.max(0,Math.round(Y0)), yb=Math.min(this.canvas._h,Math.round(Y1)); for(let yy=ya;yy<yb;yy++) this._span(yy,xa,xb,P); return; }
    this._fillPolys([[this._pt(x,y),this._pt(x+w,y),this._pt(x+w,y+h),this._pt(x,y+h)]],P,false); }
  strokeRect(x,y,w,h){ const sp=this._path, sc=this._cur; this._path=[]; this._cur=null; this.rect(x,y,w,h); this._strokePath(this._path,this._paint(this.strokeStyle)); this._path=sp; this._cur=sc; }
  clearRect(x,y,w,h){ const op=this.globalCompositeOperation, ga=this.globalAlpha, fs=this.fillStyle; this.globalCompositeOperation='copy'; this.globalAlpha=1; this.fillStyle='rgba(0,0,0,0)';
    this.fillRect(x,y,w,h); this.globalCompositeOperation=op; this.globalAlpha=ga; this.fillStyle=fs; }
  // ---- images ---------------------------------------------------------------------------------
  _blit(src,sw,sh,mask,sx,sy,sW,sH,dx,dy,dW,dH,P){ // map source rect -> user rect (dx,dy,dW,dH) -> device
    if(!src||!(sW>0)||!(sH>0)||!dW||!dH) return; const m=this._m, cv=this.canvas, W=cv._w, H=cv._h, d=cv._px, ga=this.globalAlpha, op=this.globalCompositeOperation;
    let cx0=0,cy0=0,cx1=W,cy1=H; if(this._clip){ cx0=this._clip[0]; cy0=this._clip[1]; cx1=this._clip[2]; cy1=this._clip[3]; }
    const col=P&&P.c, o=[0,0,0,0], fast=op==='source-over';
    if(m[1]===0&&m[2]===0&&m[0]!==0&&m[3]!==0){ // axis-aligned: per-column/row source tables
      const X0=m[0]*dx+m[4], X1=m[0]*(dx+dW)+m[4], Y0=m[3]*dy+m[5], Y1=m[3]*(dy+dH)+m[5];
      let x0=Math.max(cx0,Math.round(Math.min(X0,X1))), x1=Math.min(cx1,Math.round(Math.max(X0,X1))), y0=Math.max(cy0,Math.round(Math.min(Y0,Y1))), y1=Math.min(cy1,Math.round(Math.max(Y0,Y1)));
      if(x1<=x0||y1<=y0) return; const nx=x1-x0; let ut=this._ut; if(!ut||ut.length<nx) ut=this._ut=new Int32Array(Math.max(2048,nx));
      const kx=sW/(X1-X0), ky=sH/(Y1-Y0); const sxe=Math.min(sw,sx+sW), sye=Math.min(sh,sy+sH), sxs=Math.max(0,sx), sys=Math.max(0,sy);
      for(let k=0;k<nx;k++){ const u=Math.floor(sx+(x0+k+.5-X0)*kx); ut[k]=(u<sxs||u>=sxe)?-1:u; }
      for(let y=y0;y<y1;y++){ const v=Math.floor(sy+(y+.5-Y0)*ky); if(v<sys||v>=sye) continue; const row=v*sw; let i=(y*W+x0)*4;
        if(mask){ for(let k=0;k<nx;k++,i+=4){ const u=ut[k]; if(u<0) continue; let a=src[row+u]; if(!a) continue; let r,g,b; if(col){ r=col[0]; g=col[1]; b=col[2]; a=a*col[3]/255; } else { P.fn(x0+k,y,o); r=o[0]; g=o[1]; b=o[2]; a=a*o[3]/255; }
            const sa=a*ga/255; if(fast&&d[i+3]===255){ if(sa>=0.999){ d[i]=r; d[i+1]=g; d[i+2]=b; } else { d[i]+=(r-d[i])*sa; d[i+1]+=(g-d[i+1])*sa; d[i+2]+=(b-d[i+2])*sa; } } else this._blend(d,i,r,g,b,sa,op); } }
        else if(fast&&ga>=0.999){ for(let k=0;k<nx;k++,i+=4){ const u=ut[k]; if(u<0) continue; const j=(row+u)*4, a=src[j+3]; if(a===0) continue;
            if(a===255){ d[i]=src[j]; d[i+1]=src[j+1]; d[i+2]=src[j+2]; d[i+3]=255; } else if(d[i+3]===255){ const sa=a/255; d[i]+=(src[j]-d[i])*sa; d[i+1]+=(src[j+1]-d[i+1])*sa; d[i+2]+=(src[j+2]-d[i+2])*sa; } else this._blend(d,i,src[j],src[j+1],src[j+2],a/255,op); } }
        else { for(let k=0;k<nx;k++,i+=4){ const u=ut[k]; if(u<0) continue; const j=(row+u)*4, a=src[j+3]; if(a===0) continue; const sa=a*ga/255;
            if(fast&&d[i+3]===255){ d[i]+=(src[j]-d[i])*sa; d[i+1]+=(src[j+1]-d[i+1])*sa; d[i+2]+=(src[j+2]-d[i+2])*sa; } else this._blend(d,i,src[j],src[j+1],src[j+2],sa,op); } } }
      return; }
    const c=[this._pt(dx,dy),this._pt(dx+dW,dy),this._pt(dx+dW,dy+dH),this._pt(dx,dy+dH)];
    let x0=Math.floor(Math.min(c[0][0],c[1][0],c[2][0],c[3][0])), x1=Math.ceil(Math.max(c[0][0],c[1][0],c[2][0],c[3][0])), y0=Math.floor(Math.min(c[0][1],c[1][1],c[2][1],c[3][1])), y1=Math.ceil(Math.max(c[0][1],c[1][1],c[2][1],c[3][1]));
    x0=Math.max(x0,cx0); y0=Math.max(y0,cy0); x1=Math.min(x1,cx1); y1=Math.min(y1,cy1); if(x1<=x0||y1<=y0) return;
    const det=m[0]*m[3]-m[1]*m[2]; if(!det) return; const ia=m[3]/det, ib=-m[1]/det, ic=-m[2]/det, id=m[0]/det; const kx=sW/dW, ky=sH/dH;
    for(let y=y0;y<y1;y++){ const py=y+.5-m[5]; let i=(y*W+x0)*4;
      for(let x=x0;x<x1;x++,i+=4){ const px=x+.5-m[4]; const ux=ia*px+ic*py, uy=ib*px+id*py; const u=Math.floor(sx+(ux-dx)*kx), v=Math.floor(sy+(uy-dy)*ky);
        if(u<sx||v<sy||u>=sx+sW||v>=sy+sH||u<0||v<0||u>=sw||v>=sh) continue;
        let r,g,b,a;
        if(mask){ a=src[v*sw+u]; if(!a) continue; if(col){ r=col[0]; g=col[1]; b=col[2]; a=a*col[3]/255; } else { P.fn(x,y,o); r=o[0]; g=o[1]; b=o[2]; a=a*o[3]/255; } }
        else { const j=(v*sw+u)*4; a=src[j+3]; if(!a) continue; r=src[j]; g=src[j+1]; b=src[j+2]; }
        const sa=a*ga/255;
        if(fast&&d[i+3]===255){ if(sa>=0.999){ d[i]=r; d[i+1]=g; d[i+2]=b; } else { d[i]+=(r-d[i])*sa; d[i+1]+=(g-d[i+1])*sa; d[i+2]+=(b-d[i+2])*sa; } }
        else this._blend(d,i,r,g,b,sa,op); } } }
  drawImage(im,a,b,c,d,e,f,g,h){ if(!im) return; if(im._sync) im._sync(); const px=im._px, w=im._w, hh=im._h; if(!px||!w||!hh) return;
    if(c===undefined) this._blit(px,w,hh,false,0,0,w,hh,a,b,im.width||w,im.height||hh);
    else if(e===undefined) this._blit(px,w,hh,false,0,0,w,hh,a,b,c,d);
    else { const kx=w/(im.width||w), ky=hh/(im.height||hh); this._blit(px,w,hh,false,a*kx,b*ky,c*kx,d*ky,e,f,g,h); } }
  // ---- text -----------------------------------------------------------------------------------
  _font(){ const f=String(this.font||''); const m=f.match(/(\d+(?:\.\d+)?)\s*(px|pt|em|rem|vw|vh)/); let s=m?parseFloat(m[1]):10; if(m){ if(m[2]==='pt') s*=1.333; else if(m[2]==='em'||m[2]==='rem') s*=16; else if(m[2]==='vw'||m[2]==='vh') s*=10; }
    return {size:s,bold:/bold|[6-9]00|black|heavy/i.test(f),mono:/mono|courier|consol/i.test(f)}; }
  measureText(t){ t=String(t); const F=this._font(); let w=0; if(ATLAS){ const A=F.bold?ATLAS.bold:ATLAS.regular, k=F.size/ATLAS.size; for(const ch of t){ const g=A.glyphs[ch]||A.glyphs['?']; w+=(F.mono?ATLAS.size*0.6:g.adv)*k; } } else w=t.length*F.size*0.55;
    return {width:w,actualBoundingBoxAscent:F.size*0.75,actualBoundingBoxDescent:F.size*0.2,fontBoundingBoxAscent:F.size*0.9,fontBoundingBoxDescent:F.size*0.25,actualBoundingBoxLeft:0,actualBoundingBoxRight:w,emHeightAscent:F.size*0.8,emHeightDescent:F.size*0.2}; }
  _text(t,x,y,style,maxW){ if(!ATLAS) return; t=String(t); const F=this._font(), A=F.bold?ATLAS.bold:ATLAS.regular; let k=F.size/ATLAS.size; let w=this.measureText(t).width; let kx=k; if(maxW&&w>maxW){ kx=k*maxW/w; w=maxW; }
    const al=this.textAlign; if(al==='center') x-=w/2; else if(al==='right'||al==='end') x-=w;
    const bl=this.textBaseline, S=F.size; if(bl==='top'||bl==='hanging') y+=S*0.8; else if(bl==='middle') y+=S*0.3; else if(bl==='bottom'||bl==='ideographic') y-=S*0.2;
    const P=this._paint(style);
    for(const ch of t){ const g=A.glyphs[ch]||A.glyphs['?']; if(g.w>0) this._blit(A.px,A.w,A.h,true,g.x,0,g.w,A.h,x+g.ox*kx,y-ATLAS.base*k,g.w*kx,A.h*k,P); x+=(F.mono?ATLAS.size*0.6:g.adv)*kx; } }
  fillText(t,x,y,mw){ this._text(t,+x,+y,this.fillStyle,mw); }
  strokeText(t,x,y,mw){ this._text(t,+x,+y,this.strokeStyle,mw); }
  // ---- misc -----------------------------------------------------------------------------------
  createLinearGradient(a,b,c,d){ return new Gradient('l',[+a,+b,+c,+d]); }
  createRadialGradient(x0,y0,r0,x1,y1,r1){ return new Gradient('r',[x0,y0,+r0,+x1,+y1,+r1]); }
  createConicGradient(a,x,y){ return new Gradient('c',[+a,+x,+y]); }
  createPattern(im,rep){ if(im&&im._sync) im._sync(); return new Pattern(im,rep); }
  createImageData(w,h){ if(typeof w==='object'){ h=w.height; w=w.width; } w=Math.abs(w|0)||1; h=Math.abs(h|0)||1; return {width:w,height:h,data:new Uint8ClampedArray(w*h*4)}; }
  getImageData(x,y,w,h){ x|=0;y|=0;w|=0;h|=0; const o=this.createImageData(w,h), cv=this.canvas, d=cv._px; for(let yy=0;yy<h;yy++){ const Y=y+yy; if(Y<0||Y>=cv._h) continue; for(let xx=0;xx<w;xx++){ const X=x+xx; if(X<0||X>=cv._w) continue;
      const i=(Y*cv._w+X)*4, j=(yy*w+xx)*4; o.data[j]=d[i]; o.data[j+1]=d[i+1]; o.data[j+2]=d[i+2]; o.data[j+3]=d[i+3]; } } return o; }
  putImageData(im,x,y){ x|=0;y|=0; const cv=this.canvas, d=cv._px, w=im.width, h=im.height, s=im.data; for(let yy=0;yy<h;yy++){ const Y=y+yy; if(Y<0||Y>=cv._h) continue; for(let xx=0;xx<w;xx++){ const X=x+xx; if(X<0||X>=cv._w) continue;
      const i=(Y*cv._w+X)*4, j=(yy*w+xx)*4; d[i]=s[j]; d[i+1]=s[j+1]; d[i+2]=s[j+2]; d[i+3]=s[j+3]; } } }
  drawFocusIfNeeded(){} getContextAttributes(){ return {alpha:true}; } reset(){ this._reset(); }
}
module.exports = { Ctx, Path2D, Gradient, Pattern, parseColor, setAtlas };
