from review24 import stats, clips, Path

names = {
    "torch23": "0.23 · PyTorch",
    "native": "0.24 · C++",
    "memory": "0.24 · C++ + hafıza",
    "HOG": "HOG + LR",
    "MobileNetV2": "MobileNetV2 + LR",
}
rows = bars = ""
for k, title in names.items():
    p, v, avg, med, p95, ram, hits, delta, c = stats(k)
    rows += f"<tr><th>{title}</th><td>{p}/194 · %{p/1.94:.2f}</td><td>{v}/45 · %{v/.45:.1f}</td><td>{avg:.3f}</td><td>{med:.3f}</td><td>{p95:.3f}</td><td>{ram:.2f}</td></tr>"
    bars += f'<p>{title} · {avg:.2f} ms</p><div><i style="width:{avg*5}%"></i></div>'
film = ""
for name, r in zip(["Otopark", "Koridor", "Açık alan", "Yaya yolu"], clips):
    n = r["memory"]["hits"]
    film += f'<p>{name} · {n}/96 kare</p><div><i style="width:{100*n/96}%"></i></div>'
Path("Rimeon-0.24.html").write_text(
    f"""<!doctype html><html lang=tr><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Rimeon 0.24 · CPU deneyi</title>
<style>body{{background:#141f1c;color:#eee6d4;margin:6vw auto;padding:0 5vw;max-width:1080px;font:17px/1.55 system-ui}}h1,h2{{font:normal clamp(28px,4vw,50px) Georgia;color:#f3d9a8;margin-bottom:14px}}h2{{font-size:29px}}strong,small{{color:#edc892}}small{{letter-spacing:3px}}section{{overflow:auto}}table{{width:100%;white-space:nowrap;border-collapse:collapse;font-size:15px;text-align:right}}td,th{{padding:11px;border-bottom:1px solid #486056}}th:first-child{{text-align:left}}tr:nth-child(4){{background:#304439}}article{{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:6%}}div,i{{display:block;height:7px;background:#36453e}}i{{background:#c4b17c}}aside{{border-left:3px solid #d8a875;padding:13px 20px;background:#26342e;margin:30px 0}}footer{{color:#bdc9bf;font-size:15px}}</style>
<small>RIMEON &nbsp; / &nbsp; 0.24 &nbsp; · &nbsp; CPU</small><h1>Aynı kararlar, daha az hesaplama</h1>
<p>0.23 ağırlıklarıyla C++ motoru, hafıza açıkken kare başına ortalama <strong>1,99 ms</strong> sürdü. PyTorch ile 4,67 ms ölçüldü. 384 karede 110 ağ çağrısı atlandı. 194 fotoğraf ve 384 kare boyunca hiçbir sınıf kararı değişmedi.</p>
<aside><strong>Asıl sınır geniş kamera görüntüleri.</strong> Elle kontrol edilen 45 karede Rimeon 13 boş sahnenin tamamını, insan bulunan 28 karenin yalnızca 2’sini ve 4 araba karesinin hiçbirini doğru sınıflandırdı. Bu örneklerde bisiklet yok. Güvenilir yaya tespiti için uygun değil.</aside>
<h2>Beş yöntemin karşılaştırması</h2><section><table><tr><th>Yöntem</th><th>Fotoğraf</th><th>Video örneği</th><th>Ort. ms</th><th>Medyan ms</th><th>P95 ms</th><th>Tepe MiB</th></tr>{rows}</table></section>
<article><main><h2>Kare başına süre</h2>{bars}</main><main><h2>Hafızadan karşılanan</h2>{film}<p>Hareketli yaya yolunda hiçbir kare atlanmadı.</p></main></article>
<h2>Ölçümü nasıl okumalı?</h2>
<p>Her yöntem aynı 96×96 BGR girdisinden tek sınıf seçiyor. Konum bulma veya takip yok. HOG en hızlı, ImageNet ön eğitimli MobileNetV2 fotoğrafta en başarılı. İki rakibin lojistik regresyon katmanı aynı 855 eğitim fotoğrafında öğrenildi. MobileNet, 96 piksel girdiyi 224’e büyütüyor ve ONNX çıktısını özellik olarak kullanıyor.</p>
<p>Intel Xeon Platinum 8573C, Linux, tek çekirdek. Her yöntem ve kayıt için ayrı süreç, tek geçiş, ilk çıkarım dahil. Süre ve RAM yalnızca videolara ait. Model yükleme, video çözme, ortak ölçekleme ve dosya işlemleri süre dışında. Tepe RSS çalışma ortamını içerir. Python ve C++ farkı model boyutuna indirgenemez. Paylaşımlı işlemci yükü süreleri etkileyebilir.</p>
<footer>Intel IoT sample-videos koleksiyonundan car-detection, people-detection, person-bicycle-car-detection ve OpenCV vtest kayıtlarının ilk 96’şar karesi. Her sekizinci kare incelendi. Kenarda çok az görünen üç örnek dışarıda bırakıldı. Etiketler tek kişi tarafından verildi, kör değerlendirme yapılmadı. Ardışık kareler bağımsız değil. Fotoğraf testi önceki sürümde de kullanılan 194 web görselinden oluşuyor. Telefon, Raspberry Pi ve güç tüketimi ölçülmedi. Kaynaklar ve ham ölçümler için repodaki BENCH24.md ve results24.json dosyalarına bakın.</footer></html>"""
)
