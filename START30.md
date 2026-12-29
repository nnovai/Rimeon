# Rimeon Vision 0.30 · Deneysel çok etiketli sınıflandırma

## Fotoğraf denemesi

Linux, g++ (C++17), Python 3.12, NumPy ve OpenCV gerekir. ZIP içindeki 29.bin ve head30.bin doğrudan kullanılabilir. Git kopyasında önce `python3 weights30.py` çalıştırın.

```sh
sh build30.sh
python3 infer30.py --mode dual walker.png car.png
python3 infer30.py --mode coarse bike.png
python3 infer30.py --mode legacy park.png
python3 test30.py
python3 tools/check_module.py
```

`dual` varsayılan çift ölçekli moddur. `coarse` sadece 6×6 haritayı kullanır. `legacy` orijinal 0.29 otomatik yakınlaştırmasını çalıştırır. Boş liste üç hedef sınıftan hiçbirinin seçilmediğini gösterir. Hücreler sıfırdan başlayan [x, y, ızgara boyutu] biçimindedir. Bunlar nesne kutusu vermez. Skorlar kalibre edilmiş güven yüzdesi değildir. Örnek PNG dosyaları ve sentetik modül kontrolleri gerçek veri sonuçlarına dahil edilmedi.

## Eğitim ve tekrar üretim

```sh
curl -fL https://data.brainchip.com/dataset-mirror/voc/VOCtrainval_06-Nov-2007.tar -o ../train.tar
curl -fL https://data.brainchip.com/dataset-mirror/voc/VOCtest_06-Nov-2007.tar -o ../test.tar
sh build30.sh
sh train30.sh
python3 bench30.py
```

Eğitim head30.bin ve training30.json dosyalarını yeniler. Ölçüm /usr/bin/time kullanır. Yayınlanan ağırlıkların metin kopyası weights30.txt içinde kalır. Arşiv SHA-256 değerleri results30.json içindedir. Çalıştırılan ortam NumPy 2.5.5 ve OpenCV 5.1.0 kullandı.

VOC 2007 trainval görüntülerinde sayısal kimliği 10'a bölünenler doğrulama için ayrıldı. Eski manifest28.json ile çelişen veya yinelenen SHA-256 kayıtları çıkarıldı. Kümeler arasında 64 bit fark karmasında en çok dört bit ayrılan görüntüler test, doğrulama, eğitim önceliğiyle elendi. Bu yöntem eski ağın gördüğü tüm yakın kopyaları dışlamayı garanti etmez. Testteki 4.784 görüntüden 4.639'unda üç sınıfın da etiketi kesin. Zor nesneler ilgili sınıf için maskelendi. Eşikler sadece 500 doğrulama fotoğrafında her sınıfın F1 değerine göre belirlendi.

0.29 ağırlıkları sabit tutuldu. BGR96 INTER_AREA girdisinden altıncı katmanda 12×12×48, son iki katmanın birleşiminden 6×6×128 özellikleri alındı. 4.491 fotoğrafta iki doğrusal katman 20 tur, sınıf ağırlıklı ikili çapraz entropi ve Adam ile eğitildi. Her sınıfın en yüksek hücre skoru kendi eşiğiyle karşılaştırıldı. Çift ölçek aynı görüntüyü tek geçişte işler. Yüksek çözünürlüklü ikinci bakış yalnızca legacy modunda bulunur.

## Sonuçlar

[Ölçüm raporu](RAPOR30.md) · [Test verileri](results30.json) · [Doğrulama eşikleri](training30.json)

Tek etiket gerekiyorsa `--mode legacy` seçin. Çok etiket gerekiyorsa bu testte `--mode coarse` daha yüksek makro F1 verdi. Bu sürüm deneysel kalıyor.
