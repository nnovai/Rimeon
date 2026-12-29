"""Generate a self-contained Turkish report from the measured label pairs."""
from pathlib import Path
import numpy as np
from test27 import read,main

main()
names=['Arka plan','İnsan','Araba','Bisiklet']
def pct(v):
    return ('%'+format(100*v,'.2f')).replace('.',',')
def figure(y,p):
    return np.bincount(np.array(y)*4+np.array(p),minlength=16).reshape(4,4)
def row(label,cm):
    return '<tr><td>'+label+'</td><td>'+str(cm.trace())+'/'+str(cm.sum())+'</td><td><b>'+pct(cm.trace()/cm.sum())+'</b></td><td>'+str(cm[1,1])+'/'+str(cm[1].sum())+'</td><td>'+str(cm[:,1].sum()-cm[1,1])+'</td></tr>'
def block(label,subtitle,entries):
    s='<section><h2>'+label+'</h2><p>'+subtitle+'</p>'
    s+='<div><table><thead><tr><th>Model</th><th>Doğru</th><th>Doğruluk</th><th>İnsan yakalama</th><th>Yanlış insan alarmı</th></tr></thead>'
    s+=''.join(row(l,c) for l,c in entries)+'</table></div>'
    s+='<details><summary>Sınıfa göre yakalama oranları</summary><div><table><tr><th>Model</th>'+''.join('<th>'+n+'</th>' for n in names)+'</tr>'
    for l,c in entries:
        s+='<tr><td>'+l+'</td>'+''.join('<td>'+pct(v)+'</td>' for v in c.diagonal()/c.sum(1))+'</tr>'
    s+='</table></div></details></section>'
    return s

log=read('train27')
best=min(log,key=lambda r:r['score'])
results=read('scores27')
whole=read('whole27')
def group(start,end):
    return [(model+' · '+desc,figure(results['truth'][start:end],results[code+'_'+mode][start:end]))
            for mode,desc in [('fast','Hızlı'),('detail','Ayrıntılı')]
            for code,model in [('24','0.26.1'),('27','0.27')]]
old=group(0,194)
voc=group(194,None)
full=[(label,figure([r[1] for r in whole],[r[i] for r in whole])) for i,label in [(2,'0.26.1 · Hızlı'),(3,'0.27 · Hızlı')]]
html="""<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Rimeon Vision · 0.27 eğitim raporu</title>
<style>
*{box-sizing:border-box}body{background:#0f1b18;color:#f4edda;max-width:970px;margin:auto;padding:6vw 4vw;font:16px/1.54 system-ui}h1,h2{font:normal clamp(28px,5vw,56px)/1.1 Georgia;margin:18px 0}h2{font-size:29px}p{color:#bccac1}small,summary,b,a{color:#ebcc91}small{letter-spacing:2px}section{margin:24px 0;padding:clamp(14px,3vw,28px);border:1px solid #344d41;background:#162621;border-radius:14px}section>div,details div{overflow:auto}table{width:100%;border-collapse:collapse;font:14px/1.6 system-ui;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{text-align:right;padding:10px;border-bottom:1px solid #385044}th{color:#a7c2b3}td:first-child,th:first-child{text-align:left;padding-left:0}summary{cursor:pointer;margin-top:16px}i{display:block;background:#9cc5ad;border-radius:3px;height:7px;margin:5px 0 14px}em{font-style:normal;color:#c4d0c6;font-size:14px}details{font-size:14px}@media print{body,section{background:white;color:black}small,summary,b,a,p,em,th{color:#333}section{break-inside:avoid}}
</style>
<small>RIMEON VISION &nbsp; / &nbsp; 0.27</small><h1>855’ten 3.937 fotoğrafa</h1><p>Aynı küçük CNN’i 3.082 yeni gerçek fotoğrafla eğitmeye devam ettik. Her kaynak fotoğraftan bir örnek aldık. Eğitim sırasında yapılan dönüşümler bu sayıya dahil değil.</p>
<section><h2>Eğitim kümesi</h2>"""
for name,prev,n in zip(names,[249,183,192,231],[1449,1383,705,400]):
    html+=f'<em>{name} &nbsp; {prev} → <b>{n}</b></em><i style="width:{100*n/1449:.2f}%"></i>'
html+='''<p>Hızlı mod yalnızca Rimeon CNN’i kullanır. Ayrıntılı modun puanında Rimeon’un payı üçte bir, MobileNetV2’nin payı üçte ikidir. İkinci modelin ağırlıkları değişmedi.</p></section>'''
html+=f'''<section><h2>Görüntü alanı neden önemli?</h2>
<p>Yeni hızlı model, insanın bulunduğu bölge verildiğinde 300 örneğin <b>{voc[1][1][1,1]}</b> tanesini doğru sınıflandırdı. Tüm kare verildiğinde, ayrı değerlendirilen alt kümede 288 insan fotoğrafının yalnızca <b>{full[1][1][1,1]}</b> tanesini buldu. Alt kümelerin kapsamı farklı olduğu için bu iki sayıyı doğrudan karşılaştırmamak gerekir.</p>
<p>Yeni bölge testinde hızlı model önde. Eski 194 fotoğrafta ayrıntılı mod daha başarılı. Veri artışı her tür fotoğrafta aynı sonucu vermedi.</p></section>'''
html+=block('Yeni test · 1.107 fotoğraf','PASCAL VOC 2007 test bölümünden. İnsan, araba ve bisiklet için etiketli bölgeyi kenar payıyla kestik. Arka plan örneklerinde üç hedef sınıf da yok. Bu ölçümde model nesneyi aramıyor.',voc)
html+=block('Kırpmadan · '+str(len(whole))+' fotoğraf','Aynı testin tek hedef sınıf içeren fotoğrafları ve arka planları. Hızlı modele tüm kare verildi. Bu alt küme ek bağımsız veri değildir.',full)
html+=block('Önceki test · 194 fotoğraf','Önceki sürümlerde de kullanılmış fotoğraflar. Bu tablo, yeni eğitimin eski görevdeki etkisini gösterir.',old)
html+='''<section><h2>Eğitim günlüğü</h2><p>0. tur önceki modeldir. 10 tur boyunca seçim ölçütü eski doğrulama kaybının %25’i ve yeni doğrulama kaybının %75’i oldu. 32 eski ve 378 yeni fotoğraf kullanıldı. En düşük kayıp <b>'''+str(best['epoch'])+'''. turda</b> ölçüldü.</p><div><table><tr><th>Tur</th><th>Eski doğrulama</th><th>Yeni doğrulama</th><th>Seçim kaybı</th></tr>'''
for e in log:
    html+=f'<tr><td>{e["epoch"]}</td><td>{pct(e["old"][1])}</td><td>{pct(e["voc"][1])}</td><td>{e["score"]:.4f}</td></tr>'
html+='''</table></div></section><h2>Ölçüm sınırları</h2>
<p>Girişler OpenCV ile 96 × 96 piksele indirildi. İki sürüm aynı C++ motoruyla çalıştırıldı. Tarayıcı farklı ölçekleme yapabildiğinden sonuçlar HTML’de bir miktar değişebilir. Etiketler tek sınıflı. “Yanlış insan alarmı” diğer üç sınıftan birine aitken insan denilen örneklerin sayısıdır.</p>
<p>Kaynak dosya özetleri, Flickr kimlikleri ve görsel benzerlik kontrol edildi. Benzer sahneler veya önceki ön eğitimle örtüşme tamamen dışlanamaz. Bu test kişilerin kimliğini, sahnede nerede olduklarını veya video takibini değerlendirmez.</p>
<p>Kaynak · M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, A. Zisserman, <a href="https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/">The PASCAL Visual Object Classes Challenge 2007</a>.</p></html>'''
Path('Rimeon-0.27.html').write_text(html)
