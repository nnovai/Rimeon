# Rimeon Vision 0.31 · VOC 2007 test raporu

**745/876 doğru (%85,05).** İnsan olmayan 588 görüntünün 9'unda insan kararı verildi (%1,53). 31.bin dosyası 372.896 bayt. 500.000 bayt sınırının 127.104 bayt altında.

## Aynı 876 fotoğrafta tek etiket

| Sürüm | Doğru | Doğruluk | Yanlış insan alarmı | Dosya boyutu |
|---|---:|---:|---:|---:|
| 0.29 yakınlaştırma | 570 | %65,07 | 78 | 468.740 B |
| 0.30 tek ölçek | 498 | %56,85 | 267 | 470.916 B |
| 0.30 çift ölçek | 481 | %54,91 | 283 | 470.916 B |
| **0.31** | **745** | **%85,05** | **9** | **372.896 B** |

0.30'da tek etiket için eşiğini en fazla aşan sınıf kullanıldı. 0.31 doğrudan dört sınıf arasında seçim yapar. 0.31'in aşağıdaki tablosunda satırlar gerçek sınıfı, sütunlar tahmini gösterir.

| Gerçek / tahmin | Arka plan | İnsan | Araba | Bisiklet |
|---|---:|---:|---:|---:|
| Arka plan | 264 | 9 | 17 | 10 |
| İnsan | 42 | 230 | 6 | 10 |
| Araba | 24 | 0 | 180 | 0 |
| Bisiklet | 11 | 0 | 2 | 71 |

## Çok etiketli değerlendirme

4.784 test fotoğrafının 4.639'unda üç etiket de kesin. Bunların 3.569'unda tüm etiketler doğru (%76,93). Üç sınıfın ortalama F1 değeri %73,05. 0.30 tek ölçekte bu iki sonuç %48,93 ve %52,10 idi. 876 fotoğraflık test bu büyük kümenin içindedir.

| Sınıf | Kesinlik | Duyarlılık | Yanlış alarm | Kaçan |
|---|---:|---:|---:|---:|
| İnsan | %85,88 | %78,97 | 250 | 405 |
| Araba | %72,63 | %76,51 | 205 | 167 |
| Bisiklet | %58,67 | %66,53 | 112 | 80 |

0.30 tek ölçekte 1.494 yanlış insan alarmı ve 305 kaçırılan insan görüntüsü vardı. 0.31 yanlış alarmları azaltırken 100 ek insan görüntüsünü kaçırdı. Çok etiketli insan duyarlılığı %84,16'dan %78,97'ye indi.

## Kaynak kullanımı ve kapsam

AMD Ryzen 7 2700X işlemcide tek C++ akışıyla 4.784 görüntü ölçüldü. Medyan süre 8,34 ms, p95 9,89 ms, işlem tepe belleği 7.924 KiB. Önceki tek ölçekli sürüm 4,19 ms medyan süreyle daha hızlıydı. JPEG çözme ve boyutlandırma süreleri dahil değil.

0.31, orijinal sekiz katmanlı ağın yeniden eğitildiği deneydeki %66,84 doğrulama başarısını aşan alternatif modeli kullanır. ImageNet ön eğitimli ShuffleNet V2 x0.5 tabanının tüm katmanları yeniden eğitildi. Girdi 96×96'dan 224×224'e çıktı. Bu nedenle artışı yalnızca yeniden eğitime bağlayamayız. 500 doğrulama görüntüsünde sıkıştırılmış Python ve C++ kararları aynı çıktı. Eski odak hücresi çıktısı bulunmuyor. COCO ve video ölçülmedi.

Model SHA-256 `e434f5aebd90604cd80db0cfb846a4134755a684ccf0e3c4087190bcf35e2837`
