/* Dependency-free Node checks for viewer parsing, draw gating and stable buffers.
   No DOM layout, real browser decode, hardware or performance claims. */
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const assert=require("node:assert/strict");
const script=fs.readFileSync(path.join(__dirname,"../viewer.html"),"utf8").split("<script>")[1].split("</script>")[0].replace(/video\(\);telemetry\(\);heatLoop\(\);\s*$/,"");
class Context{
 constructor(){this.ops=[]}
 createImageData(w,h){return {data:new Uint8ClampedArray(w*h*4),width:w,height:h}}
}
for(const k of ["clearRect","drawImage","putImageData","beginPath","moveTo","lineTo","arc","stroke","fill","fillRect"]){
 Context.prototype[k]=function(...args){this.ops.push([k,...args])};
}
class Canvas{
 constructor(w=300,h=150){this._w=w;this._h=h;this.resizes=0;this.ctx=new Context()}
 set width(n){this._w=n;this.resizes++}get width(){return this._w}
 set height(n){this._h=n;this.resizes++}get height(){return this._h}
 getContext(){return this.ctx}
}
const els={};
const el=id=>els[id]??=(id==="view"||id==="overlay"?new Canvas(1280,720):{textContent:"",style:{},dataset:{},hidden:true,open:false,setAttribute(){},addEventListener(){}});
const doc={getElementById:el,createElement:tag=>tag==="canvas"?new Canvas():el(tag),addEventListener(){},hidden:false};
const context=vm.createContext({document:doc,TextDecoder,Uint8Array,Uint8ClampedArray,DataView,Blob,performance,setTimeout,console});
vm.runInContext(script,context);
const run=src=>vm.runInContext(src,context);
const ops=()=>el("overlay").ctx.ops;
const count=name=>ops().filter(x=>x[0]===name).length;
function packet(data){
 const hdr=Buffer.from(JSON.stringify(data)), buf=Buffer.alloc(4+hdr.length+3);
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
  faces:[{box:[.2,.1,.5,.4],points:[[.2,.2,.9]],mesh_status:"ok",mesh:Array.from({length:468},(_,i)=>[.3+(i%18)*.004,.2+Math.floor(i/18)*.003,0])}]}};
 drawOverlay()
`);
assert(count("lineTo")>10);assert(count("arc")===17);assert(count("fillRect")===468);
assert.equal(el("view").ctx.ops.length,0,"overlay changes must not touch video");
el("pose").onclick();el("face").onclick();el("mesh").onclick();
el("overlay").ctx.ops=[];run("drawOverlay()");
assert.equal(count("stroke"),0);assert.equal(count("fillRect"),0);
run(`layers.heat=true;motion={frame_id:18,grid:[[0,.2],[.4,.1]]};heatFetchedAt=performance.now();prepareHeat(motion);drawOverlay()`);
assert.equal(count("drawImage"),1);assert.equal(el("legend").hidden,false);
assert(run("heatPixels.data[3]===0&&heatPixels.data[7]>0&&heatPixels.data[11]>heatPixels.data[7]"));
el("overlay").ctx.ops=[];run("lastHeader.frame_id=32;drawOverlay()");
assert.equal(count("drawImage"),0);assert.equal(el("legend").hidden,true);
run("connected=false;lastPacketAt=performance.now()-3000;health()");
assert.equal(run("lastHeader"),null);assert.equal(el("state").dataset.state,"wait");
console.log("Viewer checks passed: exact packet identity, resize-on-change, layers, heat, stale frame gating.");
