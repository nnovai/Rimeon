"""Generate Turkish benchmark tables from the stored native runs."""
import json
from pathlib import Path
d=json.loads(Path('results30.json').read_text())
modes={'on':'0.29 yakınlaştırma','coarse':'0.30 tek ölçek','dual':'0.30 çift ölçek'}
def pct(f):return f'{100*f:.2f}'.replace('.',',')
print('''# Rimeon Vision 0.30 · VOC 2007 sonuçları

4.491 eğitim, 500 doğrulama, 4.784 test fotoğrafı. 0.29 ağırlıkları 468.740 bayt, ek katmanlar 2.176 bayt. İki dosya toplam 470.916 bayt.

## Çok etiketli sınıflandırma

Tam eşleşme, etiketi kesin olan 4.639 fotoğrafta tüm sınıfların doğru seçilmesini gerektirir. Makro F1, üç sınıfın F1 ortalamasıdır. 0.29 her görüntüde en fazla bir hedef seçebilir.

| Mod | Tam eşleşme | Makro F1 | Birden fazla etiket verilen fotoğraf |
|---|---:|---:|---:|''')
for k,name in modes.items():
    r=d[k]
    print(f"| {name} | {r['exact']}/4639 (%{pct(r['exact']/4639)}) | %{pct(r['macro_f1'])} | {r['multi_predictions']} |")
print('''
| Mod | Sınıf | Kesinlik | Duyarlılık | Yanlış alarm | Kaçan |
|---|---|---:|---:|---:|---:|''')
for k,name in modes.items():
    for c,r in zip(['İnsan','Araba','Bisiklet'],d[k]['classes']):
        print(f"| {name} | {c} | %{pct(r['precision'])} | %{pct(r['recall'])} | {r['fp']} | {r['fn']} |")
print('''
## Eski 876 fotoğraflık tek etiket testi

0.30 için eşik geçenler arasından skoru eşiğini en çok aşan sınıf seçildi. Hiçbiri geçmezse arka plan seçildi. Bu dönüşüm 0.30'un çok etiketli kullanımından farklıdır.

| Mod | Doğru | Doğruluk | Yanlış insan alarmı / 588 |
|---|---:|---:|---:|''')
for k,name in modes.items():
    r=d[k]
    print(f"| {name} | {r['legacy_correct']} | %{pct(r['legacy_correct']/876)} | {r['legacy_person_fp']} |")
print('''
## CPU ölçümü

AMD Ryzen 7 2700X üzerinde tek akışta her mod için 4.784 kare. Süreler hazır BGR girdisinden karar üretimine kadar geçen süreyi içerir. JPEG açma, yeniden boyutlandırma ve dosya aktarımı hariçtir. Tek koşu olduğu için küçük süre farkları değişebilir.

| Mod | Medyan (ms) | p95 (ms) | Tepe bellek (KiB) |
|---|---:|---:|---:|''')
for k,name in modes.items():
    r=d[k]
    print(f"| {name} | {r['median_us']/1000:.3f} | {r['p95_us']/1000:.3f} | {r['peak_kib']} |")
print(f"""
0.29 arşivindeki kararlarla eşleşme {d['on']['matches_archive']}/876. Her iki 0.30 modunda Python ve C++ sınıf kararları eşleşti. En yüksek mutlak skor farkı {max(d[k]['max_error'] for k in ['dual','coarse']):.2g}.

Tek etiketli kullanımda 0.29 daha başarılı. 0.30 insanları daha sık yakalarken yanlış alarm sayısını artırdı. İki yeni mod içinde tek ölçek daha yüksek makro F1 verdi. Bir sonraki deneyde insan sınıfının eşiği için doğrulama kümesinde yanlış alarm sınırı belirlenebilir. Bu test sonuçları VOC 2007 içindir. COCO ve canlı video ölçülmedi.""")
