# Rimeon Vision 0.32 · VOC 2007

**777/876 doğru (%88,70).** 0.31’e göre 32 ek doğru karar, %90 için gereken 789 karardan 12 eksik. Model 373.496 bayt. CPU medyan süresi 2,53 ms.

| Ölçüm | 0.31 | 0.32 |
|---|---:|---:|
| Tek etiket doğruluğu | %85,05 | %88,70 |
| İnsan olmayan 588 fotoğrafta insan alarmı | 9 | 16 |
| 288 insan fotoğrafında doğru sınıflandırma | 230 | 254 |
| Tüm etiketlerin doğru olduğu görüntüler | 3.569/4.639 | 3.720/4.639 |
| Çok etiketli makro F1 | %73,05 | %77,43 |
| Medyan CPU süresi | 8,34 ms | 2,53 ms |
| p95 CPU süresi | 9,89 ms | 2,63 ms |
| Model boyutu | 372.896 B | 373.496 B |

## Odak haritası

576 pozitif fotoğrafta, gerçek sınıfa ait 7×7 haritanın en güçlü hücresinin merkezi 537 kez (%93,23) o sınıfın bir nesne kutusuna düştü. Görüntünün merkezini seçmek 438 isabet verdi. Gerçek sınıf yalnız değerlendirme için harita seçiminde kullanıldı. Bu ölçüm sınıflandırmadan ayrıdır ve kutu tespit doğruluğu vermez.

## Tek etiket testi

Satırlar gerçek sınıfı, sütunlar modelin seçimini gösterir.

| Gerçek / Tahmin | Arka plan | İnsan | Araba | Bisiklet |
|---|---:|---:|---:|---:|
| Arka plan | 266 | 15 | 9 | 10 |
| İnsan | 23 | 254 | 5 | 6 |
| Araba | 21 | 0 | 182 | 1 |
| Bisiklet | 8 | 1 | 0 | 75 |

## Çok etiketli test

4.784 görüntüde her sınıf bağımsız değerlendirildi. Belirsiz etiketler ilgili sınıf için dışlandı. Üç sınıfın da bilindiği 4.639 fotoğrafta tam eşleşme %80,19. Tek etiketli 876 fotoğraf bu kümenin test arşivinden gelir.

| Sınıf | Kesinlik | Duyarlılık | Yanlış alarm | Kaçan |
|---|---:|---:|---:|---:|
| İnsan | %86,34 | %82,71 | 252 | 333 |
| Araba | %83,41 | %75,67 | 107 | 173 |
| Bisiklet | %63,03 | %74,90 | 105 | 60 |

## Ölçüm koşulları

Ryzen 7 2700X, tek C++ akışı, 4.784 hazır BGR224 görüntü, AVX2/FMA. Süreye ağ, odak haritaları ve tepe seçimi dahil. Dosya okuma, JPEG çözme, boyutlandırma ve çıktı yazma hariç. İşlem tepe belleği 7.872 KiB. 500 KB sınırı dağıtılan ağırlık ve eşik dosyasına uygulandı. 0.31 süreleri önceki koşudan alınmıştır.

Model seçimi ve eşikler doğrulama kümesinde belirlendi. VOC 2007 testi önceki sürümlerde de kullanıldı. ImageNet ön eğitimiyle olası veri örtüşmesi denetlenmedi. Canlı video ve COCO ölçülmedi.
