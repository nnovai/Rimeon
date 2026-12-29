# Rimeon Vision 0.30 · VOC 2007 sonuçları

4.491 eğitim, 500 doğrulama, 4.784 test fotoğrafı. 0.29 ağırlıkları 468.740 bayt, ek katmanlar 2.176 bayt. İki dosya toplam 470.916 bayt.

## Çok etiketli sınıflandırma

Tam eşleşme, etiketi kesin olan 4.639 fotoğrafta tüm sınıfların doğru seçilmesini gerektirir. Makro F1, üç sınıfın F1 ortalamasıdır. 0.29 her görüntüde en fazla bir hedef seçebilir.

| Mod | Tam eşleşme | Makro F1 | Birden fazla etiket verilen fotoğraf |
|---|---:|---:|---:|
| 0.29 yakınlaştırma | 2769/4639 (%59,69) | %51,70 | 0 |
| 0.30 tek ölçek | 2270/4639 (%48,93) | %52,10 | 600 |
| 0.30 çift ölçek | 2243/4639 (%48,35) | %48,79 | 559 |

| Mod | Sınıf | Kesinlik | Duyarlılık | Yanlış alarm | Kaçan |
|---|---|---:|---:|---:|---:|
| 0.29 yakınlaştırma | İnsan | %68,72 | %50,31 | 441 | 957 |
| 0.29 yakınlaştırma | Araba | %64,18 | %54,43 | 216 | 324 |
| 0.29 yakınlaştırma | Bisiklet | %37,35 | %38,91 | 156 | 146 |
| 0.30 tek ölçek | İnsan | %52,04 | %84,16 | 1494 | 305 |
| 0.30 tek ölçek | Araba | %54,49 | %53,73 | 319 | 329 |
| 0.30 tek ölçek | Bisiklet | %33,55 | %43,51 | 206 | 135 |
| 0.30 çift ölçek | İnsan | %50,82 | %84,06 | 1567 | 307 |
| 0.30 çift ölçek | Araba | %54,05 | %47,82 | 289 | 371 |
| 0.30 çift ölçek | Bisiklet | %32,35 | %32,22 | 161 | 162 |

## Eski 876 fotoğraflık tek etiket testi

0.30 için eşik geçenler arasından skoru eşiğini en çok aşan sınıf seçildi. Hiçbiri geçmezse arka plan seçildi. Bu dönüşüm 0.30'un çok etiketli kullanımından farklıdır.

| Mod | Doğru | Doğruluk | Yanlış insan alarmı / 588 |
|---|---:|---:|---:|
| 0.29 yakınlaştırma | 570 | %65,07 | 78 |
| 0.30 tek ölçek | 498 | %56,85 | 267 |
| 0.30 çift ölçek | 481 | %54,91 | 283 |

## CPU ölçümü

AMD Ryzen 7 2700X üzerinde tek akışta her mod için 4.784 kare. Süreler hazır BGR girdisinden karar üretimine kadar geçen süreyi içerir. JPEG açma, yeniden boyutlandırma ve dosya aktarımı hariçtir. Tek koşu olduğu için küçük süre farkları değişebilir.

| Mod | Medyan (ms) | p95 (ms) | Tepe bellek (KiB) |
|---|---:|---:|---:|
| 0.29 yakınlaştırma | 5.607 | 16.589 | 4980 |
| 0.30 tek ölçek | 4.186 | 5.067 | 4836 |
| 0.30 çift ölçek | 4.223 | 5.074 | 4836 |

0.29 arşivindeki kararlarla eşleşme 876/876. Her iki 0.30 modunda Python ve C++ sınıf kararları eşleşti. En yüksek mutlak skor farkı 3.3e-07.

Tek etiketli kullanımda 0.29 daha başarılı. 0.30 insanları daha sık yakalarken yanlış alarm sayısını artırdı. İki yeni mod içinde tek ölçek daha yüksek makro F1 verdi. Bir sonraki deneyde insan sınıfının eşiği için doğrulama kümesinde yanlış alarm sınırı belirlenebilir. Bu test sonuçları VOC 2007 içindir. COCO ve canlı video ölçülmedi.
