/* Dependency-free Node checks for viewer parsing, draw gating and stable buffers.
   No DOM layout, real browser decode, hardware or performance claims. */
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync(path.join(__dirname,"../viewer.html"),"utf8");
assert(html.indexOf('aria-label="System metrics"')<html.indexOf('aria-label="Live camera"'));
assert(html.indexOf('id="diagnostics"')<html.indexOf('aria-label="Live camera"'));
assert(html.indexOf('aria-label="Live camera"')<html.indexOf('aria-label="Per-face observations"'));
const script=html.split("<script>")[1].split("</script>")[0].replace(/video\(\);telemetry\(\);heatLoop\(\);\s*$/,"");
class Context{
 constructor(){this.ops=[]}
 createImageData(w,h){return {data:new Uint8ClampedArray(w*h*4),width:w,height:h}}
 measureText(s){return {width:s.length*6}}
}
for(const k of ["clearRect","drawImage","putImageData","beginPath","moveTo","lineTo","arc","stroke","fill","fillRect","fillText"]){
 Context.prototype[k]=function(...args){this.ops.push([k,...args])};
}
class Element{
 constructor(){this.textContent="";this.style={};this.dataset={};this.hidden=true;this.open=false;this.children=[]}
 setAttribute(k,v){this[k]=v}
 addEventListener(){}
 append(...items){for(const item of items){item.remove();item.parent=this;this.children.push(item)}}
 remove(){if(this.parent){this.parent.children=this.parent.children.filter(x=>x!==this);this.parent=null}}
 replaceChildren(...items){for(const c of this.children)c.parent=null;this.children=[];this.append(...items)}
}
class Canvas extends Element{
 constructor(w=300,h=150){super();this._w=w;this._h=h;this.resizes=0;this.ctx=new Context()}
 set width(n){this._w=n;this.resizes++}get width(){return this._w}
 set height(n){this._h=n;this.resizes++}get height(){return this._h}
 getContext(){return this.ctx}
}
const els={};
const el=id=>els[id]??=(id==="view"||id==="overlay"?new Canvas(1280,720):new Element());
const doc={getElementById:el,createElement:tag=>tag==="canvas"?new Canvas():new Element(),addEventListener(){},hidden:false};
const context=vm.createContext({document:doc,TextDecoder,Uint8Array,Uint8ClampedArray,DataView,Blob,performance,setTimeout,console});
vm.runInContext(script,context);
const run=src=>vm.runInContext(src,context);
const ops=()=>el("overlay").ctx.ops;
const count=name=>ops().filter(x=>x[0]===name).length;
function packet(data){
 const hdr=Buffer.from(JSON.stringify(data)),buf=Buffer.alloc(4+hdr.length+3);
 buf.writeUInt32LE(hdr.length);hdr.copy(buf,4);buf.set([1,2,3],4+hdr.length);
 context.buf=buf.buffer.slice(buf.byteOffset,buf.byteOffset+buf.byteLength);
 return run("parsePacket(buf)");
}
let res=packet({frame_id:1,sensor_ns:123,analysis:{frame_id:1,sensor_ns:123}});
assert.equal(res.header.analysis.frame_id,1);
assert.deepEqual([...res.jpeg],[1,2,3]);
res=packet({frame_id:1,sensor_ns:123,analysis:{frame_id:2,sensor_ns:123}});
assert.equal(res.header.analysis,null);
res=packet({frame_id:1,sensor_ns:123,analysis:{frame_id:1,sensor_ns:999}});
assert.equal(res.header.analysis,null);
context.buf=new ArrayBuffer(4);assert.throws(()=>run("parsePacket(buf)"),/short packet/);
assert.throws(()=>packet({frame_id:-1}),/invalid frame/);
run("resizeIfNeeded(1280,720);resizeIfNeeded(1280,720)");
assert.equal(el("view").resizes,0);assert.equal(el("overlay").resizes,0);
run("resizeIfNeeded(640,360);resizeIfNeeded(640,360)");
assert.equal(el("view").resizes,2);assert.equal(el("overlay").resizes,2);
run(`
 lastHeader={frame_id:20,analysis:{poses:[{box:[.15,.1,.85,.9],points:Array.from({length:17},(_,i)=>[.2+i*.025,.3+i*.02,.9])}],
  faces:[{track_id:1,box:[.2,.1,.5,.4],points:[[.2,.2,.9]],mesh_status:"ok",mesh:Array.from({length:468},(_,i)=>[.3+(i%18)*.004,.2+Math.floor(i/18)*.003,0]),
        activity:{motion_pct_eye_distance_s:12,eye_opening_pct:22,mouth_opening_pct:8,history:[[600,7,20,7],[400,null,null,null],[200,12,22,8],[0,11,22,8]]}}]}};
 drawOverlay()
`);
assert(count("lineTo")>10);assert(count("arc")===17);assert(count("fillRect")===469);assert(count("fillText")===1);
assert.equal(el("view").ctx.ops.length,0,"overlay changes must not touch video");
run("renderCards(lastHeader,true)");
assert.equal(el("faceCards").children.length,1);assert.equal(el("faceCount").textContent,"1 detected");
const card=run("faceCards.get(1)");
assert.equal(card.val.textContent,"12.0%/s");assert.equal(card.eye.textContent,"22.0%");
assert.equal(card.thumbCtx.ops.filter(x=>x[0]==="drawImage").length,1);
assert.equal(card.thumb.width,192);assert.equal(card.thumb.height,192);
const crop=card.thumbCtx.ops.find(x=>x[0]==="drawImage");
assert(crop[6]>=0&&crop[7]>=0&&crop[6]+crop[8]<=192.0001&&crop[7]+crop[9]<=192.0001);
assert(Math.abs(crop[4]/crop[5]-crop[8]/crop[9])<1e-6,"crop must preserve aspect ratio");
assert(card.chartCtx.ops.filter(x=>x[0]==="moveTo").length>=4,"missing value breaks chart path");
run(`lastHeader.sensor_ns=2_000_000_000;status.expression_enabled=true;status.expression={state:"running",labels:expressionLabels,results:{"1":{frame_id:19,sensor_ns:1_500_000_000,scores:[.1,0,0,.1,.7,.1,0]}}};renderCards(lastHeader,true)`);
assert.equal(card.exp.hidden,false);assert.equal(card.expBars.hidden,false);assert.equal(card.expTop.textContent,"Neutral");
assert.equal(card.expRows[4].score.textContent,"70%");
// Colors follow category, never the changing winning score.
const palette=[...html.matchAll(/\.expression-row\[data-category="([^"]+)"\]\{--category-color:(#[0-9a-f]{6})\}/g)];
assert.deepEqual(palette.map(m=>m[1]),Array.from(card.expRows,r=>r.row.dataset.category));
assert.equal(palette.length,7);assert.equal(new Set(palette.map(m=>m[2])).size,7);
assert(html.includes('background:var(--category-color,#8995a4)'));
assert.equal(card.expRows[4].row.dataset.top,"true");
run("status.expression.results['1'].scores=[.6,0,0,.1,.2,.1,0];renderCards(lastHeader,true)");
assert.equal(card.expRows[0].row.dataset.top,"true");
assert.equal(card.expRows[4].row.dataset.top,"false");
assert.equal(card.expRows[4].row.dataset.category,"Neutral");
assert.equal(card.expRows[0].row.dataset.category,"Angry");
run("status.expression.results['1'].frame_id=21;renderCards(lastHeader,true)");
assert.equal(card.expBars.hidden,true,"never show result from future frame");
run("status.expression.results['1'].frame_id=19;status.expression.results['1'].sensor_ns=0;lastHeader.sensor_ns=3_000_000_000;renderCards(lastHeader,true)");
assert.equal(card.expBars.hidden,true,"never show expired score");
run("status.expression_enabled=false;renderCards(lastHeader,true)");
assert.equal(card.exp.hidden,true);
run("renderCards(lastHeader,true)");assert.equal(run("faceCards.get(1)"),card,"reuse existing keyed card");
run("lastHeader.analysis.faces.push({track_id:2,box:[.6,.2,.7,.4],mesh_status:'small',activity:{history:[]}});renderCards(lastHeader,true)");
assert.equal(el("faceCards").children.length,2);
assert.equal(run("faceCards.get(2).val.textContent"),"—");
run("lastHeader.analysis.faces.shift();renderCards(lastHeader,true)");
assert.equal(el("faceCards").children.length,1);assert.equal(run("faceCards.has(1)"),false);
el("pose").onclick();el("face").onclick();el("mesh").onclick();
el("overlay").ctx.ops=[];run("drawOverlay()");
assert.equal(count("stroke"),0);assert.equal(count("fillRect"),0);
run(`layers.heat=true;motion={frame_id:18,grid:[[0,.2],[.4,.1]]};heatFetchedAt=performance.now();prepareHeat(motion);drawOverlay()`);
assert.equal(count("drawImage"),1);assert.equal(el("legend").hidden,false);
assert(run("heatPixels.data[3]===0&&heatPixels.data[7]>0&&heatPixels.data[11]>heatPixels.data[7]"));
el("overlay").ctx.ops=[];run("lastHeader.frame_id=32;drawOverlay()");
assert.equal(count("drawImage"),0);assert.equal(el("legend").hidden,true);
run("connected=false;lastPacketAt=performance.now()-3000;health()");
assert.equal(run("lastHeader"),null);assert.equal(el("state").dataset.state,"wait");assert.equal(el("faceCards").children.length,0);
console.log("Viewer checks passed: exact packet identity, resize-on-change, layers, per-track cards, missing-value chart breaks, heat and stale-frame gating.");
