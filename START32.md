# Rimeon Vision 0.32 · Retina

[Sonuçlar](RAPOR32.md) · [Ham ölçümler](results32.json) · [Çevrimdışı örnekler](Retina32.html)

## Çalıştırma

ZIP'i çıkarıp 32.bin dosyasının olduğu klasörde çalışın. Linux, C++17, Python 3.12, NumPy ve OpenCV gerekir. Çıkarımda PyTorch veya internet gerekmez.

```sh
python3 weights32.py
sh build32.sh
python3 infer32.py walker.png bike.png
python3 infer32.py --maps car.png
python3 test32.py
```

`label` tek sınıfı, `presence` bağımsız etiketleri verir. `focus` her sınıfın tepe hücresidir. [x,y] sıfırdan başlar, sol üst [0,0], sağ alt [6,6]. Hücre merkezi normalize koordinatlarda ((x+0,5)/7, (y+0,5)/7) konumundadır. --maps ile üç adet 7×7 skor matrisi alınır. Skorlar kalibre edilmiş olasılıklar değildir. Bir sınıf yokken de haritanın bir tepe değeri vardır. Retina32.html sadece dört kayıtlı demo örneğini gösterir.

C++ programı 224×224 BGR ham baytlarını standart girdiden okur. Çıktı sırası tek sınıf indeksi, üç varlık kararı, yedi logit, üç tepe indeksi, --maps kullanıldıysa 147 yerel logit (HWC), mikrosaniye cinsinden süredir. Model küçük uçlu IEEE 754 düzenindedir. Uyumlu işlemcide AVX2/FMA, diğerlerinde genel C++ yolu kullanılır.

## Eğitim

0.31’in ImageNet başlangıçlı ShuffleNet V2 x0.5 tabanı stage4 sonuna kadar sabittir. 7×7×192 özelliklerden üç yerel harita öğrenildi. Sınıflar arasındaki en yüksek yerel skor, son katmanın uzamsal ortalamasını ağırlıklandırır. Son evrişim, odak katmanı ve iki sınıflandırma çıktısı birlikte altı tur eğitildi. En düşük doğrulama kaybı dördüncü turda elde edildi.

4.491 VOC 2007 ve 11.315 VOC 2012 eğitim fotoğrafı kullanıldı. VOC 2012 dosyaları manifest28 kayıtlarıyla doğrulandı, birebir kopyalar ve doğrulama veya test örneklerine beş bit veya daha yakın fark karması veren görüntüler elendi. Çok küçük hedefler ve belirsiz etiketler için kaynak kodundaki filtreler geçerlidir. 500 doğrulama fotoğrafının 377'sinde tek etiket vardır. Sıkıştırmadan sonra 345/377 doğru karar alındı. Haritalar ve kararlar Python ile C++ arasında doğrulandı.

## Yeniden eğitim

Ayrı kopyada [0.31 hazırlık ve eğitimini](START31.md) transfer31.py dahil tamamlayın. build31/best.pt ile aynı veri sırasındaki train, val, test BGR dosyaları gerekir. 0.31 test görüntülerini `python3 prep31.py test` ile hazırlayın. Bu işlem önceki sürümün testini tekrar çalıştırmayı gerektirmez. CPU PyTorch, NumPy 2.5.5, OpenCV 5.1.0 ve GNU time kullanıldı.

```sh
curl -fL https://data.brainchip.com/dataset-mirror/voc/VOCtrainval_11-May-2012.tar -o ../voc12.tar
python3 prep32.py
python3 cache32.py train val voc
python3 train32.py
python3 export32.py
sh build32.sh
python3 bench32.py
python3 test32.py
python3 viewer32.py
```

VOC 2012 arşivinin MD5 değeri 6cd6e144f989b92b3379bac3b3de84fd. Eğitim aynı ortamda bile küçük sayısal farklılıklar üretebilir. Hazır modelin SHA-256 değeri 32.json içinde kayıtlıdır.
