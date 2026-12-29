# Rimeon Vision 0.31

## Yerel kullanım

Linux üzerinde g++ (C++17), Python 3.12, NumPy ve OpenCV gerekir. ZIP içinde eğitilmiş 31.bin bulunur. Çıkarımda PyTorch, ağ bağlantısı veya eski model dosyaları gerekmez.

```sh
python3 weights31.py
sh build31.sh
python3 infer31.py park.png walker.png car.png bike.png
python3 test31.py
```

Başka bir resmi denemek için `python3 infer31.py foto.jpg` çalıştırın. `label` tek sınıf seçer. `presence` insan, araba ve bisikleti ayrı ayrı değerlendirir. İki çıktı farklı eğitim hedefleri kullandığından ayrışabilir. `scores` sigmoid skorlarıdır. Bunlar kalibre edilmiş olasılık veya konum değildir. Bu sürümde 0.30'un odak hücreleri bulunmaz.

C++ programı standart girdiden ardışık 224×224 BGR baytlarını okur. Satır başına ana sınıf indeksi (arka plan, insan, araba, bisiklet), üç varlık kararı, dört ayarlı ana logit, üç varlık logiti ve mikrosaniye süresi verir. Model küçük uçlu IEEE 754 biçimindedir. 500.000 bayt sınırı eşiklerle birlikte tek ağırlık dosyasına uygulanır. Çalışma belleği, kod ve test verileri bu ölçüme girmez.

## Eğitim

0.30'da kullanılan 0.29 tabanının sekiz evrişim katmanını da güncelledik. Sekiz turda en iyi tek etiketli doğrulama sonucu 252/377 oldu. İkinci aday, [PyTorch ShuffleNet V2 x0.5](https://download.pytorch.org/models/shufflenetv2_x0.5-f707e7126e.pth) ImageNet başlangıç ağırlıklarını kullanır. Son sınıflandırıcıyı dört ana sınıf ve üç bağımsız varlık çıktısıyla değiştirdik. Önce yalnız çıkış katmanını on tur, sonra bütün ağı üç tur eğittik. En düşük doğrulama kaybı son turda elde edildi. Kaynak model dosyası dağıtıma dahil edilmedi. Bu sürüm C++ katmanlarını yerel olarak uygular.

VOC 2007 eğitim tarafındaki 4.491 fotoğrafın hepsi varlık kaybına katıldı. Bunlardan 3.082'si ana sınıf etiketine de sahipti. 500 doğrulama fotoğrafının 377'sinin ana sınıfı vardı. Kesin olmayan nesneler varlık kaybında maskelendi. 0.30 ile aynı SHA-256 ve yakın kopya kontrolleri uygulandı. ImageNet ön eğitimi ile olası görüntü örtüşmesi denetlenmedi.

BatchNorm katsayıları evrişimlere katıldı. Ağırlıklar her çıkış kanalı için ayrı ölçekle işaretli 8 bite indirildi. C++ başlatılırken açılır ve hesaplama float32 yapılır. Sıkıştırma sonrası doğrulama kümesinde insan logitine −0,25 eklendi. Tek sınıfta yanlış insan alarmı için %8, çok etikette %10 üst sınırı hedeflendi. Test sonuçları bu ayarlara dahil edilmedi.

## Tekrar üretim

[0.30](START30.md) veri komutlarıyla ../train.tar ve ../test.tar dosyalarını indirin. NumPy, OpenCV, CPU PyTorch ve GNU time gerekir. Deney Python 3.12, NumPy 2.5.5, OpenCV 5.1.0 ve CPU PyTorch 2.16.0 ile yapıldı. Farklı ortamlarda eğitilen ağırlıklar değişebilir. Paketle gelen 31.bin ve 31.json dosyalarını korumak için ayrı kopyada çalışın.

```sh
python3 weights30.py
sh build30.sh
python3 prepare30.py
python3 prep31.py train
python3 train31.py
curl -fL https://download.pytorch.org/models/shufflenetv2_x0.5-f707e7126e.pth -o build31/shuffle.pth
python3 transfer31.py
python3 export31.py best.pt 31.bin
sh build31.sh
python3 prep31.py test
python3 bench31.py
python3 test31.py
```

[Ölçüm raporu](RAPOR31.md) · [Ham sonuçlar](results31.json) · [Kaydedilen kararlar](predictions31.json)
