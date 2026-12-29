const fs=require('node:fs');
const wasm=new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(process.argv[2]))).exports;
new Uint8Array(wasm.memory.buffer,wasm.weights(),467920).set(fs.readFileSync(process.argv[5] || '24.bin').subarray(8));
const bytes=fs.readFileSync(process.argv[3]),ref=fs.readFileSync(process.argv[4],'utf8').trim().split('\n');
let miss=0,err=0;
for(let i=0;i<ref.length;i++){
 new Uint8Array(wasm.memory.buffer,wasm.pixels(),27648).set(bytes.subarray(i*27648,(i+1)*27648));
 const z=Array.from(new Float32Array(wasm.memory.buffer,wasm.infer(),4)),m=Math.max(...z),e=z.map(v=>Math.exp(v-m)),s=e.reduce((a,b)=>a+b);
 const r=ref[i].split(' ').map(Number);
 if(z.indexOf(m)!==r[0])miss++;
 err=Math.max(err,...e.map((v,j)=>Math.abs(v/s-r[3+j])));
}
console.log(ref.length,miss,err);if(miss||!(err<0.0001))process.exit(1);
