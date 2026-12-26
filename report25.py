from review25 import *

titles = ["0.24 + hafıza", "0.25 Retina", "HOG + LR", "MobileNetV2 + LR"]
films = ["Otopark", "Koridor", "Açık alan", "Yaya yolu"]
raw = [json.loads(Path(k + "25.json").read_text()) for k in methods]
assert all(len(d["pred"]) == 368 for ds in raw for d in ds)


def table(start, end):
    rows = ""
    for k, t in zip(methods, titles):
        a, b, c, d, r, p, acc, avg, med, tail, ram = metrics(k, start, end)
        rows += f"<tr><th>{t}</th><td>{a}/{a+b} · %{r:.1f}</td><td>{c}/{c+d}</td><td>%{p:.1f}</td><td>%{acc:.1f}</td><td>{avg:.3f}</td><td>{tail:.2f}</td><td>{ram:.2f}</td></tr>"
    return (
        "<div><table><tr><th>Motor</th><th>Yaya yakalama</th><th>Yanlış alarm</th><th>Kesinlik</th><th>Doğruluk</th><th>Ort. ms</th><th>P95 ms</th><th>MiB¹</th></tr>"
        + rows
        + "</table></div>"
    )


lines = ""
for i, name in enumerate(films):
    lines += f"<h3>{name}</h3>"
    for ds, title in zip(raw, titles):
        lines += f"<section><span>{title}</span>"
        for j in range(0, 368, 8):
            y = truth(i, j)
            v = ds[i]["pred"][j]
            z = (
                "Hariç"
                if y < 0
                else (
                    ("Yaya bulundu" if v else "Doğru negatif")
                    if y == v
                    else "Yanlış alarm" if v else "Kaçırıldı"
                )
            )
            lines += (
                f'<i title="{name} · {title} · Kare {j} · {z}" style="background:'
                + {
                    "Hariç": "#262523",
                    "Yaya bulundu": "#8ec9ae",
                    "Doğru negatif": "#586a70",
                    "Yanlış alarm": "#e9ba64",
                    "Kaçırıldı": "#d46349",
                }[z]
                + '"></i>'
            )
        lines += "</section>"
calls = sum(b[-1] >= 0 for r in raw[1] for b in r["boxes"])
a, b, c, d, r, p, acc, avg, med, tail, ram = metrics("retina")
Path("Rimeon-0.25.html").write_text(
    f"""<!DOCTYPE html><html lang=tr><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Rimeon 0.25 • Yapay retina</title>
<style>body{{background:#121e1c;color:#e7e5d8;max-width:1120px;margin:auto;padding:5vw;font:16px/1.6 system-ui}}h1,h2,b,small{{color:#e6c592}}h1,h2{{font:normal 32px Georgia}}h1{{font-size:clamp(36px,6vw,68px)}}h2{{margin-top:44px}}div{{overflow:auto}}table{{width:100%;white-space:nowrap;text-align:right;border-collapse:collapse;font-size:14px}}th,td{{padding:12px 9px;border-bottom:1px solid #46534b}}th:first-child{{text-align:left}}tr:nth-child(3){{background:#29473c}}section{{display:grid;grid-template-columns:145px repeat(46,1fr);gap:2px;min-width:640px;margin-bottom:3px;font-size:13px}}i:nth-child(38){{border-left:2px solid white}}aside{{background:#21342d;border-left:3px solid #dcb680;padding:18px;margin:24px 0}}small{{letter-spacing:.18em}}h3{{font-size:15px}}</style>
<small>RIMEON / 0.25 &nbsp; · &nbsp; CPU DENEYİ</small><h1>Hareketin olduğu yere bakmak</h1>
<p>4 sabit kamera · 1.472 kare · 178 elle etiketlenmiş örnek · tek işlemci çekirdeği</p>
<aside>0.25, yaya görülen 73 örneğin <b>{a} tanesini yakaladı</b>. Yaya olmayan 105 örneğin {c} tanesinde yanlış alarm verdi. Ortalama {avg:.3f} ms/kare. Ağ {calls} karede çalıştı. Diğer karelerde hareket analizi ve kısa süreli hafıza kullanıldı.</aside>
<h2>Ayarlar sabitlendikten sonraki bölüm</h2><p>Her kaydın son test aralığı (288–367). 13 yaya pozitif ve 26 negatif örnek var. Kayıtlar kesintisiz işlendi. Bu bölümler aynı kameralardan geldiği için yeni kamera başarısını göstermiyor.</p>{table(288,368)}
<aside>Son bölümde yaya yolunda 10/10, koridorda 1/3 pozitif kare yakalandı. Diğer iki kayıtta bu aralıkta yaya yoktu. Toplam oran kalabalık yaya yolunun etkisini taşıyor.</aside><h2>Tüm kayıtlar</h2><p>İlk 288 karelik geliştirme bölümü dahil. Sonuçlar karede en az bir yaya bulunmasıyla ilgili. Her kişiyi sayma, kutu doğruluğu veya dört sınıflı fotoğraf başarısı ölçülmedi.</p>{table(0,368)}
<h2>Hatalar nerede?</h2><p><b style="color:#8ec9ae">Yeşil</b> yakalanan yaya · <b style="color:#d46349">Kırmızı</b> kaçırılan yaya · <b>Sarı</b> yanlış alarm · Gri doğru negatif · Siyah değerlendirme dışı. Beyaz çizgi son bölümü ayırır. Kare numarası için hücreye gel.</p><div>{lines}</div>
<h2>Yöntem ve sınırlar</h2>
<p>0.25, 256×144 görüntüde üç kare önceye göre parlaklık değişimini 4×4 bloklarda birleştiriyor. En uygun hareketli bölgeyi kırpıp 0.23 ağında değerlendiriyor. Dikey şekil kuralı düşük insan puanında bile olumlu karar verebilir. Kısa hafıza kararı dört ek kareye kadar tutar. Sabit duran insan, kamera hareketi ve bisikletli hata kaynağı olabilir.</p>
<p>0.24 ve rakipler aynı sahnenin 96×96 tam görüntüsünde insan sınıfını seçerse pozitif sayıldı. MobileNetV2 bu girdiyi 224’e büyütür. HOG ve MobileNetV2 önceki sürümün lojistik sınıflandırıcılarını kullanır. Bunlar özel yaya dedektörleri değil. Girdi çözünürlüğü ve karar kuralları farklı olduğundan sonuç tüm sistemleri karşılaştırır.</p>
<p>Her sekizinci kare incelendi. Altı belirsiz kenar görüntüsü çıkarıldı. Bisiklet üzerindeki kişi yaya sayılmadı. Etiketler tek gözlemciye ait. Ardışık kareler ilişkili. İlk bölüm ayar geliştirmede kullanıldı.</p>
<p>¹ Linux VmHWM, dört sürecin en yüksek değeri. Alt bölüm tablosunda da tüm koşunun belleği gösterilir. Xeon Platinum 8573C, tek geçiş, çekirdek 1. Video çözme, ilk boyutlandırma, model yükleme ve dosya işlemleri hariç. P95 karelerin %95’inin altında kaldığı süredir. Telefon ve Raspberry Pi ölçülmedi.</p>
<p>Kaynaklar · Intel IoT sample-videos (car-detection, people-detection, person-bicycle-car-detection) ve OpenCV vtest. Kaynak pakette kare kararları, süreler ve etiketleme kodu bulunur.</p></html>"""
)
