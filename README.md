# Derin Öğrenme ile Stil Transferi (Neural Style Transfer)

Bu proje, PyTorch ve önceden eğitilmiş bir Derin Evrişimli Sinir Ağı (VGG-19) kullanarak **Nöral Stil Transferi (Neural Style Transfer)** yöntemini uygulamaktadır. Sistem, bir içerik görselinin anlamsal yapısını, referans alınan bir sanat eserinin stil ve dokusuyla birleştirerek yeni bir görsel üretir.

---

## Proje Özellikleri

- **Özellik Çıkarımı (Feature Extraction):** Önceden eğitilmiş VGG-19 ağının ara katman öznitelik haritalarını kullanır.
- **Kayıp Fonksiyonları (Loss Functions):** İçerik Kaybı (Content Loss) ve Gram Matrisi tabanlı Stil Kaybı (Style Loss) bileşenlerini optimizasyon sürecinde dengeler.
- **Esnek Girdi Desteği:** Özel girdi görsellerini otomatik olarak yeniden boyutlandırır, ön işlemeden geçirir ve normalize eder.
- **İlerleme Takibi:** Eğitim/optimizasyon sürecini `tqdm` ve `Matplotlib` kullanarak adım adım görselleştirir.

---

## Kullanılan Teknolojiler

| Kategori                      | Araç / Kütüphane     |
| :---------------------------- | :------------------- |
| **Programlama Dili**          | Python 3.12+         |
| **Derin Öğrenme Framework'ü** | PyTorch, torchvision |
| **Görüntü İşleme**            | Pillow, OpenCV       |
| **Sayısal Hesaplama**         | NumPy                |
| **Görselleştirme ve Takip**   | Matplotlib, tqdm     |

---

## Proje Dizin Yapısı

```text
.
├── main.py             # Ana çalışma ve Stil Transferi pipeline kodu
├── requirements.txt    # Proje bağımlılıkları
├── .gitignore          # Git tarafından göz ardı edilecek dosyalar
├── README.md           # Proje dokümantasyonu
├── content.jpg         # Hedef içerik görseli
└── style.png           # Referans stil görseli
```
