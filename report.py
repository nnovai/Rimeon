import json,numpy as np
rows=json.load(open('data.json'))
assert len(rows)==len(set(h for p,h,y,t in rows))
names=['Arka plan','İnsan','Araba','Bisiklet']
def stats(ab):
 a,b=[json.load(open(i+'.json')) for i in ab]
 assert a['pred']==b['pred'] and a['y']==b['y']==[r[2] for r in rows if r[3]==3]
 y=np.array(a['y']);p=np.array(a['pred'])
 m=np.zeros((4,4),int);np.add.at(m,(y,p),1)
 assert m.tolist()==a['cm']==b['cm']
 t=np.array(a['ms']+b['ms'])
 return m,np.percentile(t,[50,95]),np.mean([a['rss'],b['rss']]),p==y
A,B=stats('ad'),stats('bc')
n=len(A[3])
def pct(x):return ('%.2f%%'%(100*x)).replace('.',',')
def acc(z):return z[3].mean()
print(n,A[:3],B[:3],acc(A),acc(B))
s=f'''<!doctype html><html lang=tr><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Rimeon 0.23 | Bağımsız test</title>
<style>body{{max-width:920px;margin:5% auto;padding:0 4%;font:16px/1.6 system-ui;color:#15293c;background:#f2f5f7}}section,header{{padding:4%;margin:18px 0;background:white;border-radius:18px;overflow:auto}}header{{background:#112a40;color:white}}h1{{font-size:clamp(32px,6vw,58px);line-height:1.1;letter-spacing:-.04em}}b,small{{color:#0a816c}}header small{{color:#71e1c9;letter-spacing:2px}}table{{border-collapse:collapse;width:100%;text-align:right}}td,th{{padding:10px;border-bottom:1px solid #dde6ee}}td:first-child,th:first-child{{text-align:left}}i{{display:block;height:12px;border-radius:9px;margin:6px 0 18px}}</style>
<header><small>Rimeon • 0.23 / 25 ARALIK 2026</small><h1>{pct(acc(A))} → {pct(acc(B))}</h1>{n} yeni fotoğraf · {B[3].sum()} doğru · {n-B[3].sum()} hata<br>Hedef &gt; %90 · {'Aşıldı' if acc(B)>.90 else 'Aşılamadı'}</header>
<section><h2>Aynı girdilerde iki sürüm</h2><table><tr><th>Ölçüm<th>0.22<th>0.23'''
for label,fn in [('Doğruluk',lambda z:pct(acc(z))),('Sınıf ortalaması',lambda z:pct((z[0].diagonal()/z[0].sum(1)).mean())),('Medyan ms',lambda z:f'{z[1][0]:.3f}'),('P95 ms',lambda z:f'{z[1][1]:.3f}'),('Tepe RSS (MiB)',lambda z:f'{z[2]:.2f}')]:
 s+=f'<tr><td>{label}<td>{fn(A)}<td>{fn(B)}'
s+=f"""</table><p>0.23, önceki hataların {(~A[3]&B[3]).sum()} tanesini düzeltti. Önceden doğru bilinen {(A[3]&~B[3]).sum()} fotoğrafta yanıldı.</p></section><section><h2>Sınıf bazında yakalama oranı</h2>"""
for j,name in enumerate(names):
 s+=f'<h3>{name}</h3>'
 for v,z,color in [('0.22',A,'#91a3b9'),('0.23',B,'#09846f')]:
  m=z[0];d=m[j].sum();r=m[j,j]/d
  s+=f'{v} · {m[j,j]}/{d} · {pct(r)}<i style="background:{color};width:{100*r}%"></i>'
s+='</section>'
for v,z in [('0.23',B),('0.22',A)]:
 s+=f'<section><h2>{v} · Karışıklık matrisi</h2>Satırlar gerçek sınıfı, sütunlar tahmini gösteriyor.<table><tr><th>Gerçek ↓'+''.join('<th>'+name for name in names)
 for j,row in enumerate(z[0]):
  s+='<tr><td>'+names[j]+''.join(f'<td style="background:{"#d5f3ea" if i==j else "#ffe6da" if val else "white"}">{val}' for i,val in enumerate(row))
 s+='</table></section>'
s+='''<section><h2>Deney nasıl yapıldı?</h2>
<p>0.22 ağırlıklarıyla başlanan 8 ek tur. Her iki CNN 117.300 parametreli, 96×96 BGR girişli. Eğitim 598 → 855 fotoğraf. 249 arka plan, 183 insan, 192 araba, 231 bisiklet. En düşük log kaybı eski 32 doğrulama görüntüsünde seçildi. Eski 60 test görüntüsü bu puana dahil edilmedi.</p>
<p>Yeni arama sorguları ve küçük önizlemelerden elle eleme kullanıldı. 24×24 gri ve ortalaması çıkarılmış görüntülerde mutlak fark kontrolü ve aynalı karşılaştırma yapıldı. Dosya özetleri benzersiz. Web kaynakları ortak olabilir. Etiketler tek kişi tarafından bağımsız olarak doğrulanmadı. Bu test kamera veya kaynak bağımsızlığını garanti etmez. Fotoğraf başına tek baskın etiket var. Bir görüntüdeki nesnelerin yerlerini bulma ölçülmedi.</p>
<p>Xeon Platinum 8573C, Linux, PyTorch CPU, tek iş parçacığı. Ayrı süreçlerde sürüm başına iki koşu. 20 ısınma sonrası beş geçiş. Her fotoğraf orijinal ve aynalanmış biçimde, önceden hazırlanmış tensörden işlendi. Ölçüm ileri geçişleri ve karar hesabını içerir. Dosya okuma, boyutlama ve yükleme süreleri hariç. P95, sürelerin %95’inin altında kaldığı sınır. RAM iki sürecin tepe RSS ortalaması, çalışma ortamı ve test verisi dahil. Küçük farklar sistem yükünden etkilenebilir. Telefonda veya Raspberry Pi üzerinde ölçüm yapılmadı.</p></section></html>'''
open('Rimeon-0.23.html','w').write(s)
test=[(p,y) for p,h,y,t in rows if t==3]
sub='<section><h2>Arka planı yakından inceleyelim</h2>Arama sorgusuna göre alt gruplar. Park görüntüleri ağaçlar da içerebilir.<table><tr><th>Grup<th>0.22<th>0.23'
for title,ids in [('Orman ve patika',[20,21]),('Boş sokak',[22,24]),('Park yolu',[23])]:
 mask=np.array([y==0 and int(p.split('_')[1]) in ids for p,y in test])
 sub+='<tr><td>'+title+''.join(f'<td>{z[3][mask].sum()}/{mask.sum()}' for z in (A,B))
sub+='</table></section>'
s=s.replace('<section><h2>Deney nasıl',sub+'<section><h2>Deney nasıl')
open('Rimeon-0.23.html','w').write(s)
print(sub)
