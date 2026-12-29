# Rimeon Vision 0.32

Rimeon, 373.496 baytlık modelle CPU üzerinde çevrimdışı çalışır. Bir ana sınıf seçer ve insan, araba, bisiklet için ayrı varlık kararları verir. Her sınıfın 7×7 odak haritası vardır.

[Kurulum ve eğitim](START32.md) · [Test raporu](RAPOR32.md) · [İngilizce](README.md)

Linux, Python 3.12 ve g++ ile depo klasöründe aşağıdaki komutları çalıştırın.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy opencv-python-headless
python weights32.py
sh build32.sh
python infer32.py --maps walker.png
python test32.py
```

`weights32.py` depodaki metin kaydından 32.bin dosyasını çıkarır ve SHA-256 değerini doğrular. [Retina32.html](Retina32.html) dosyasını bilgisayarınızda açarak dört örneği inceleyebilirsiniz.

VOC 2007 tek etiket testinde 876 fotoğrafın 777’si doğru sınıflandırıldı. 0.31’e göre 32 ek doğru karar elde edilirken yanlış insan alarmı 9’dan 16’ya çıktı. Ryzen 7 2700X üzerinde hazır kare başına medyan süre 2,53 ms oldu.

## Önceki sürümler

[0.31 derleme ve kullanım](START31.md) · [VOC 2007 raporu](RAPOR31.md)

[0.30 kullanım ve eğitim](START30.md) · [Gerçek veri sonuçları](RAPOR30.md)

![Rimeon](rimeon.png)

## 0.29 · [Yapay retina V2](START29.md)

Otomatik yakın bakış, yalnızca odak haritası ve eşit ağırlıklı sınıflandırmayı karşılaştır. 468.740 baytlık model 0.28’e göre daha az yanlış insan alarmı verdi, fakat daha fazla insanı kaçırdı. [0.29 · TR](Rimeon-0.29.html)

## 0.28 · [Yapay retina](START28.md)

Yeni model 20.000 fotoğrafla eğitildi ve 468.188 bayt yer kaplıyor. Aynı fotoğrafta iki sürümü karşılaştırıp odak haritasını inceleyebilirsin. [0.28 · TR](Rimeon-0.28.html)

## 0.27 · [Fotoğraf eğitimi](START27.md)

Küçük CNN artık 3.937 kaynak fotoğrafla eğitildi. Eski ve yeni sürümü çevrimdışı fotoğraf testinde karşılaştırabilirsin. [Rapor](Rimeon-0.27.html)

## 0.26.1 · [Çevrimdışı fotoğraf testi](LAB.md)

Aynı fotoğrafta hızlı ve ayrıntılı modu karşılaştır. Kurulum adımları, ölçülen süreler ve testin sınırları bağlantıda.

## 0.26

[Kurulum ve testler](START26.md) · [Türkçe rapor](Rimeon-0.26.html)

Motor tek bir hareketli bölgenin konumunu tahmin eder ve hareket durduğunda bölgeyi kısa süre hatırlar. Ayrılan bölümde 66 yaya karesinin 51’ini yakaladı. 9 negatif karede 3 yanlış alarm verdi. Ölçüm yalnızca karede yaya varlığını değerlendirir.

## 0.25

[Kurulum ve testler](START25.md) · [Türkçe rapor](Rimeon-0.25.html)

C++ retina motoru sabit kamera görüntüsünde hareketli bölgeleri inceler. Son bölümde yaya bulunan 13 karenin 11’ini yakaladı. Yaya olmayan 26 karede 3 yanlış alarm verdi.

## 0.24

Deneysel C++ motoru · [Kurulum ve ölçümler](BENCH24.md) · [Türkçe rapor](Rimeon-0.24.html)

0.23 ile aynı 171/194 fotoğraf doğru sınıflandırıldı. Hafıza 384 karede 110 hesaplamayı atladı ve kararlar değişmedi. Elle incelenen 45 video karesinde yalnızca 15 doğru sonuç var. Yaya tespitine uygun değil.

[English](README.md) · [Deney yöntemi](BENCHMARK.md) · [Testler](test_rimeon.py)

Rimeon, tek fotoğrafa dört etiketten birini verir. İnsan, araba, bisiklet veya arka plan seçer. Fotoğrafta nesnelerin yerini göstermez. Başka bir nesne görse bile bu dört sınıftan birini seçer.

## Linux üzerinde dene

Python 3.12 ile test edildi. Hazır ağırlıklar depoda bulunuyor.

```bash
git clone https://github.com/nnovai/Rimeon-Vision.git
cd Rimeon-Vision
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python infer.py park.png walker.png car.png bike.png
python -m unittest -v
python report.py
```

| ![Park](park.png) | ![Yaya](walker.png) | ![Araba](car.png) | ![Bisiklet](bike.png) |
|---|---|---|---|
| Arka plan %95,93 | İnsan %99,79 | Araba %89,48 | Bisiklet %99,97 |

Bu puanlar yapay zekâyla üretilen dört örneğe aittir. Örnekler 194 fotoğraflık teste dahil edilmedi. Kendi fotoğrafını denemek için `python infer.py fotograf.jpg` çalıştır.

## 194 gerçek fotoğrafta karşılaştırma

![Sınıflara göre yakalama oranları](recall.png)

0.22 sürümü 152, 0.23 sürümü 171 doğru tahmin yaptı. Doğruluk %78,35’ten %88,14’e yükseldi. İnsan yakalama oranı %80’den %77,5’e geriledi. %90 genel doğruluk hedefi henüz aşılmadı.

Tek Xeon çekirdeğinde 0.23 için ortanca süre 2,171 ms, tüm sürecin ortalama tepe belleği 293,26 MiB. Telefon ve Raspberry Pi testleri henüz yapılmadı. Web etiketlerinde hatalar olabilir. Kaynak görüntüler pakete dahil olmadığı için ölçüm kayıtlarından raporu oluşturabilir, ancak aynı fotoğraflarla eğitimi tekrarlayamazsın.

[HTML raporunu](Rimeon-0.23.html) indirip tarayıcıda açabilirsin.
