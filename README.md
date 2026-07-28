# Neural Style Transfer (Derin Öğrenme ile Sanatsal Stil Transferi)

Bu proje, PyTorch kütüphanesi ve evrişimli sinir ağları (Convolutional Neural Networks - CNN) kullanılarak gerçekleştirilmiş bir **Neural Style Transfer (Gatys et al.)** uygulamasıdır.

Uygulama, girdi olarak verilen bir **içerik görselinin (Content Image)** anlamsal yapısını ve nesne dizilimini korurken; referans alınan bir **stil görselinin (Style Image)** fırça darbelerini, renk paletini, dokusal desenlerini ve sanatsal ruhunu bu içeriğe aktararak tamamen yeni ve özgün bir görsel sentezler.

---

## İçindekiler

1. [Projenin Çalışma Mantığı ve Teorik Arka Plan](#-projenin-çalışma-mantığı-ve-teorik-arka-plan)
2. [VGG-19 Mimarisi ve Katman Seçimleri](#-vgg-19-mimarisi-ve-katman-seçimleri)
3. [Kayip (Loss) Fonksiyonları ve Matematiksel Altyapı](#-kayip-loss-fonksiyonları-ve-matematiksel-altyapı)
4. [Teknolojik Altyapı (Tech Stack)](#-teknolojik-altyapı-tech-stack)
5. [Proje Dizin Yapısı](#-proje-dizin-yapısı)
6. [Kurulum ve Çalıştırma Rehberi](#-kurulum-ve-çalıştırma-rehberi)
7. [Hiperparametreler ve Özelleştirme](#-hiperparametreler-ve-özelleştirme)
8. [Klasik Derin Öğrenme Modellerinden Temel Farklar](#-klasik-derin-öğrenme-modellerinden-temel-farklar)

---

## Projenin Çalışma Mantığı ve Teorik Arka Plan

Klasik derin öğrenme görevlerinde (örneğin görüntü sınıflandırma) modelin ağırlıkları eğitilir ve görsel girdi sabittir. **Neural Style Transfer'de ise tam tersi bir yaklaşım izlenir:**

1. **Model Ağırlıkları Sabittir:** ImageNet üzerinde eğitilmiş VGG-19 modelinin ağırlıkları dondurulur (`requires_grad = False`). Model yalnızca bir _özellik çıkarıcı (feature extractor)_ ve _ölçüm aracı_ olarak kullanılır.
2. **Görsel Eğitilir/Güncellenir:** Başlangıçta içerik görselinin bir kopyası olarak oluşturulan **hedef görsel (`target`)**, `Adam` optimizasyon algoritması kullanılarak piksel piksel güncellenir.
3. **Piksel Düzeyinde Optimizasyon:** Her iterasyonda hedef görsel VGG-19'dan geçirilir; içerik kaybı ve stil kaybı hesaplanarak pikseller geri yayılım (backpropagation) ile sanatsal form kazanır.

---

## VGG-19 Mimarisi ve Katman Seçimleri

VGG-19, 16 evrişim (convolution) ve 3 tam bağlantılı (fully connected) katmandan oluşan derin bir CNN mimarisidir. Ağın derinliklerine inildikçe algılanan özelliklerin soyutluk seviyesi değişir. Bu projede VGG-19'un ilk 29 katmanı (`conv5_1` dahil) kullanılmıştır.

```text
[Girdi Görseli]
      │
      ├──> conv1_1 (İnce kenarlar, renk geçişleri)                  ──> Stil Kaybı
      ├──> conv2_1 (Basit dokular, fırça izleri)                     ──> Stil Kaybı
      ├──> conv3_1 (Geometrik formlar, orta ölçekli dokular)         ──> Stil Kaybı
      ├──> conv4_1 (Karmaşık desen kombinasyonları)                  ──> Stil Kaybı
      │
      ├──> conv4_2 (Anlamsal içerik, nesne formu ve konumu)           ──> İÇERİK KAYBI
      │
      └──> conv5_1 (Makro ölçekli stil ve büyük doku yapıları)      ──> Stil Kaybı

1. İçerik Katmanı (conv4_2)
İçerik temsilinde amaç, ince detaylara ve fırça izlerine takılmadan nesnelerin ne olduğunu ve nerede durduğunu yakalamaktır. Çok erken katmanlar piksellere aşırı bağımlıyken, çok derin katmanlar şekli bozabilir. conv4_2 katmanı içerik formunu korumak için en ideal dengedir.

2. Stil Katmanları (conv1_1, conv2_1, conv3_1, conv4_1, conv5_1)
Stil tek bir boyutta gerçekleşmez. Mikro ölçekteki küçük çizimlerden makro ölçekteki genel renk dağılımına kadar tüm sanatsal dokuyu yakalayabilmek için ağın farklı derinliklerine yayılmış 5 ayrı katman birlikte değerlendirilir.

.
├── main.py             # Model tanımı, Gram Matrisi, kayıp fonksiyonları ve ana döngü
├── requirements.txt    # Projenin bağımlılık listesi
├── .gitignore          # venv ve önbellek dosyalarını hariç tutan yapı
├── README.md           # Detaylı proje dokümantasyonu
├── content.jpg         # İçerik olarak kullanılacak girdi görseli
└── style.png           # Stil referansı olarak kullanılacak tablo/görsel
```
