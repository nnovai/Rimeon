"""Build an offline visualizer from native predictions on the four demo images."""
from infer32 import infer
from pathlib import Path
import base64,json
rows=list(infer(['park.png','walker.png','car.png','bike.png'],True))
for row in rows:
    row['src']='data:image/png;base64,'+base64.b64encode(Path(row['path']).read_bytes()).decode()
page="""<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rimeon Vision 0.32 • Retina</title>
<style>
*{box-sizing:border-box}body{background:#10171b;color:#f4f2ea;margin:0 auto;max-width:1040px;padding:4vw;font:16px system-ui}
header,nav,section{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header{justify-content:space-between;border-bottom:1px solid #455359;padding-bottom:18px}
b,small{letter-spacing:.09em}small{color:#91decc}h1{font-size:clamp(26px,4vw,46px);margin:24px 0 12px}
p{color:#bacacf;line-height:1.55}button{border:1px solid #52656b;background:transparent;padding:10px 14px;color:white;border-radius:8px;font:inherit;cursor:pointer}
button[aria-pressed=true]{background:#98ead8;color:#10211e;border-color:#98ead8}button:hover{border-color:#98ead8}
main{display:grid;grid-template-columns: minmax(0,1.8fr) minmax(225px,1fr);gap:24px;margin-top:22px}
figure{position:relative;margin:0;align-self:start}img{width:100%;display:block}#map{display:grid;grid-template-columns:repeat(7,1fr);position:absolute;inset:0}
i{border:1px solid #ffffff2c;display:grid;place-items:center}i.peak{outline:3px solid white;outline-offset:-3px}
i.peak:after{content:'';width:8px;height:8px;background:white;border-radius:50%;box-shadow:0 0 6px black}
aside{background:#19252a;padding:20px;border-radius:12px}h2{font-size:24px;margin:6px 0 18px}aside button{width:100%;display:flex;justify-content:space-between;margin:6px 0}
input{accent-color:#91decc;width:100%}footer{font-size:14px;color:#b0c0c4;border-top:1px solid #455359;padding-top:14px}
@media(max-width:700px){main{grid-template-columns:1fr}}
</style><header><b>RIMEON VISION</b><small>0.32 &nbsp; / &nbsp; RETİNA</small></header>
<h1>Model nereye odaklanıyor?</h1><p>Bir örnek ve sınıf seç. Turuncu hücreler daha yüksek yerel skoru, beyaz çerçeve en güçlü hücreyi gösterir.</p>
<nav id="photos"></nav><main><figure><img id="sample" alt="Seçili örnek"><div id="map"></div></figure>
<aside><small>ANA TAHMİN</small><h2 id="label"></h2><small>SINIF SKORLARI</small><div id="scores"></div><p id="present"></p>
<label>Harita yoğunluğu<input id="opacity" type="range" min="0" max="100" value="68"></label><p id="location"></p></aside></main>
<p>Harita seçili sınıf için her zaman bir tepe noktası üretir. Düşük skorlu bir sınıfın tepe noktası o nesnenin bulunduğu anlamına gelmez.</p>
<footer>Dört örnek proje demosundan gelir ve test sonuçlarına dahil değildir. Skorlar kesin olasılık değildir. Bu sayfa kayıtlı model çıktılarını gösterir.</footer>
<script>
const rows=DATA,names={background:'Arka plan',person:'İnsan',car:'Araba',bicycle:'Bisiklet'},el=id=>document.getElementById(id);
let index=1,cls='person';
function button(parent,text,chosen,fn){
 let b=document.createElement('button');b.textContent=text;b.setAttribute('aria-pressed',chosen);b.onclick=fn;el(parent).append(b);return b
}
function render(){
 let row=rows[index];el('photos').replaceChildren();el('scores').replaceChildren();el('map').replaceChildren();
 ['Park','Yaya','Otomobil','Bisiklet'].forEach((n,i)=>button('photos',n,i===index,()=>{index=i;cls=rows[i].label==='background'?'person':rows[i].label;render()}));
 el('sample').src=row.src;el('label').textContent=names[row.label];
 for(let c in row.scores){
 let b=button('scores',names[c],cls===c,()=>{cls=c;render()});let s=document.createElement('span');s.textContent=row.scores[c].toFixed(3);b.append(s)}
 el('present').textContent='Seçilen etiketler · '+(row.presence.map(c=>names[c]).join(', ')||'Yok');
 let [x,y]=row.focus[cls];let values=row.maps[cls].flat();
 values.forEach((v,i)=>{let cell=document.createElement('i');cell.title=v.toFixed(4);
 cell.style.backgroundColor='rgba(255,109,21,'+v*el('opacity').value/100+')';
 if(i===y*7+x&&el('opacity').value>0)cell.className='peak';
 if(el('opacity').value==0)cell.style.border='none';el('map').append(cell)});
 el('location').textContent='Tepe noktası · '+(x+1)+'. sütun, '+(y+1)+'. satır';
}
el('opacity').oninput=render;render()
</script></html>"""
Path('Retina32.html').write_text(page.replace('DATA',json.dumps(rows)))
