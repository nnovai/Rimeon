from review26 import *

data = {k: load(k) for k in methods}


def score(k, ids):
    return metrics(data[k], ids)


def fmt(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def table(ids):
    rows = ""
    for k, title in methods.items():
        if ids == old and k not in ["retina", "tracker"]:
            continue
        m = score(k, ids)
        a, b, c, d = [m[x] for x in ["tp", "fn", "fp", "tn"]]
        rows += f'<tr class="{k}"><th>{title}</th><td>%{fmt(m["acc"])}</td><td>{a}/{a+b} · %{fmt(m["rec"])}</td><td>{c}/{c+d}</td><td>%{fmt(m["prec"])}</td><td>{fmt(m["avg"],3)}</td><td>{fmt(m["p95"],3)}</td><td>{fmt(m["ram"])}</td></tr>'
    return (
        "<div><table><tr><th>Yöntem</th><th>Doğruluk</th><th>Yaya yakalama</th><th>Yanlış alarm</th><th>Kesinlik</th><th>Ort. ms</th><th>P95 ms</th><th>MiB</th></tr>"
        + rows
        + "</table></div>"
    )


lines = ""
for i in allnew:
    lines += "<h3>" + names[i] + "</h3>"
    for k in ["retina", "tracker"]:
        d = data[k][0][str(i)]
        m = score(k, [i])
        lines += f"<section><span>{methods[k]}</span>"
        for j in range(0, len(d["pred"]), 8):
            y = label(i, j)
            p = d["pred"][j]
            z = (
                "Hariç"
                if y < 0
                else (
                    ("Yaya bulundu" if p else "Doğru negatif")
                    if y == p
                    else "Yanlış alarm" if p else "Kaçırıldı"
                )
            )
            col = {
                "Hariç": "#171916",
                "Yaya bulundu": "#85c8a4",
                "Doğru negatif": "#566e74",
                "Yanlış alarm": "#efba60",
                "Kaçırıldı": "#eb7657",
            }[z]
            lines += f'<i title="Kare {j+(320 if i>=9 else 0)} · {z}" style="background:{col}"></i>'
        lines += f'<span>{m["tp"]+m["tn"]}/{sum(m[x] for x in ["tp","tn","fp","fn"])} doğru</span></section>'
a, b = score("retina", allnew), score("tracker", allnew)


def reps(m):
    return " / ".join(fmt(v, 3) for v in m["reps"])


Path("Rimeon-0.26.html").write_text(
    f"""<!doctype html><html lang=tr><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Rimeon 0.26 · Nesne hafızası</title>
<style>body{{background:#111d1b;color:#eee9da;font:16px/1.6 system-ui;margin:5vw auto;padding:0 5vw;max-width:1160px}}h1,h2,b,small,summary{{color:#e9c995}}h1,h2{{font:normal 32px Georgia;margin:1.2em 0 .45em}}h1{{font-size:clamp(36px,5vw,63px);margin-top:.55em}}div{{overflow:auto}}table{{width:100%;white-space:nowrap;text-align:right;border-collapse:collapse;font-size:14px}}th,td{{padding:12px 9px;border-bottom:1px solid #46534b}}th:first-child{{text-align:left}}.tracker{{background:#29473c}}aside{{background:#21342d;border-left:3px solid #dcb680;padding:18px;margin:24px 0}}small{{letter-spacing:.16em}}h3{{font-size:15px;margin-bottom:6px}}section{{display:flex;align-items:center;gap:3px;min-width:590px;margin-bottom:4px;font-size:13px}}i{{flex:1;height:18px}}span{{width:105px}}summary{{cursor:pointer}}footer{{color:#bdc9bf;font-size:14px}}article{{display:flex;flex-wrap:wrap;gap:15px}}strong{{flex:1;min-width:175px;font:32px Georgia;background:#223a32;padding:22px}}em{{display:block;font:14px system-ui;color:#bccebd;margin-top:10px}}</style>
<small>RIMEON / 0.26 &nbsp; • &nbsp; C++ / CPU</small>
<h1>Hareketi tahmin edip nesneyi hatırlamak</h1>
<p>5 yeni kayıt · 2.240 kare · 271 elle etiketli örnek · 3 tekrarlı Rimeon ölçümü</p>
<article><strong>{fmt(b['avg'],3)} ms<em>Ortalama işlem süresi</em></strong><strong>%{fmt(b['acc'])}<em>Yaya var mı? Doğru karar oranı</em></strong><strong>{b['calls']} / 2.240<em>Sinir ağının çalıştığı kareler</em></strong><strong>{fmt(b['ram'])} MiB<em>Tepe süreç belleği</em></strong></article>
<aside>0,70 ms ortalama hedefi sağlandı. Karelerin %95’i {fmt(b['p95'],3)} ms veya daha kısa sürede işlendi. 0.25 ile karşılaştırıldığında ağ çağrıları {a['calls']}’den {b['calls']}’ye düştü. Hız kazancı kamera sahnesine bağlı.</aside>
<h2>Yeni videoların tamamı</h2>{table(allnew)}
<p>İlk bölümlerdeki hatalar incelendikten sonra hafıza kuralı düzeltildi. Bu nedenle bu tablo geliştirmede kullanılan verileri de kapsıyor. Üç koşudaki ortalamalar 0.25 için {reps(a)} ms, 0.26 için {reps(b)} ms.</p>
<h2>Ayarlar sabitlendikten sonraki kontrol</h2>
<p>İlk dört yeni videonun 320–479. karelerinde motorlar sıfırdan başlatıldı. 75 örneğin 66’sında yaya var. Yalnızca 9 negatif örnek olduğu için yanlış alarm tahmini belirsiz.</p>{table(extra)}
<aside>0.26, 66 yaya karesinin 51’ini buldu. 0.25’e göre 7 ek doğru yaya kararı ve 2 ek yanlış alarm var. Masa sahnesindeki üç negatif örneğin tamamında yaya var dedi. MobileNetV2 bu bölümde toplam bir doğru karar önde. Bu test aynı kameralarda farklı zamanları kapsıyor.</aside>
<details><summary>İlk 320 kare · geliştirme sonuçları</summary>{table(new)}</details>
<details><summary>Önceki dört videoda geriye dönük kontrol</summary>{table(old)}<p>1.472 kare, 178 etiket. Eski sahnelerde iki sürüm de 73 yaya karesinin 68’ini yakaladı.</p></details>
<h2>Kamera başına hatalar</h2><p>Her hücre sekiz karede bir kontrol edilen örneği gösterir. Yeşil doğru yaya, gri doğru boş sahne, <b>sarı yanlış alarm</b>, <b style="color:#eb7657">kırmızı kaçırılan yaya</b>, siyah ise hariç tutulan belirsiz görüntü. Kare numarası için hücreye gel.</p>
<div>{lines}</div>
<h2>Motorun verdiği karar</h2>
<p>Son hareket kutusunun merkez hızından bir sonraki konum tahmin edilir. Konumu ve boyutu yakın bir hareket varsa geçici takip numarası korunur. Hareket durduğunda son güvenilir bölge ilk görüntüyle karşılaştırılır. Görünüm yeterince farklı kaldığı sürece hafıza son referanstan itibaren en fazla 120 kare tutulur. Hareket sürüyorsa 18 kare sonra yeniden ağ kontrolü yapılır.</p>
<p>Yeni CNN eğitilmedi. Şekil ve arka plan kuralları da değişti. Kazanç her değişikliğin toplam etkisi. Aynı anda tek bölge izlenir. Kimlik sürekliliği, kişi sayısı ve kutu konumu puanlanmadı.</p>
<footer><h2>Ölçüm notları</h2>
<p>Linux, Xeon Platinum 8573C. Her süreç tek CPU çekirdeğine sabitlendi. Rimeon çekirdek 3’te üç, rakipler çekirdek 1’de bir kez çalıştı. Bazı koşular ayrı çekirdeklerde çakıştı. Her bölüm ayrı süreç. İlk çıkarım dahil. Tepe bellek Linux VmHWM, çalışma zamanı ve kütüphaneler dahil. Ortak 256×144 BGR hazırlığı, video çözme, yükleme ve dosya işlemleri süre dışında. Yönteme özel boyutlandırmalar dahil. Telefon, Raspberry Pi ve enerji ölçülmedi.</p>
<p>OpenCV HOG + SVM, 512×288’e büyütülen görüntüde hazır insan dedektörüdür. HOG + LR ve MobileNetV2 + LR sırasıyla HOG ve ImageNet özelliklerinden yararlanan tam kare sınıflandırıcılarıdır. 0.24’ten gelen lojistik katmanlar kullanıldı. Küçük ve kısmen görünen kişiler bu ayarları zorlar. Karşılaştırma bu kurulumlarla sınırlı.</p>
<p>Intel IoT sample-videos ve simple_vehicle_counting kayıtları. Her sekizinci kare tek gözlemci tarafından etiketlendi. 280 örnekten dokuz belirsiz kenar görüntüsü çıkarıldı. Ardışık örnekler bağımsız değil. Etiketler, ham veriler ve kaynak adresleri ZIP içinde. Doğruluk tüm doğru kararların payını, kesinlik yaya denilen karelerin doğru çıkma oranını gösterir.</p></footer></html>"""
)
