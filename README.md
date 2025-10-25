# 🧠 Beyin MRI Görüntülerinden Tümör Sınıflandırma

Bu proje, beyin MRI görüntülerinden benign (iyi huylu) ve malign (kötü huylu) tümörleri sınıflandırmak için derin öğrenme (deep learning) teknikleri kullanır.

## 📋 Proje Hakkında

Bu uygulama, brain glioma (beyin glioması) MRI görüntülerinde benign ve malign tümörleri otomatik olarak tespit eder ve sınıflandırır. Proje, TensorFlow/Keras kullanarak geliştirilmiştir ve transfer learning tekniklerini içerir.

## 🎯 Özellikler

- **Derin Öğrenme Modeli**: CNN (Convolutional Neural Network) tabanlı model
- **Transfer Learning**: Pre-trained modellerle daha hızlı ve etkili eğitim
- **Data Augmentation**: Sınırlı veri seti için görüntü artırma teknikleri
- **Web Arayüzü**: Gradio ile interaktif test arayüzü
- **Model Performans Analizi**: Confusion matrix, accuracy, precision, recall metrikleri

## 🚀 Kurulum

### Gereksinimler

```bash
pip install -r requirements.txt
```

### Gerekli Kütüphaneler

- TensorFlow 2.x
- Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Gradio
- Pillow

## 📁 Proje Yapısı

```
brain_tumor_classification/
├── README.md
├── requirements.txt
├── train.py                 # Model eğitim scripti
├── predict.py              # Tahmin yapma scripti
├── app.py                  # Gradio web arayüzü
├── config.py               # Yapılandırma dosyası
├── utils.py                # Yardımcı fonksiyonlar
├── models/                 # Kaydedilmiş modeller
├── data/                   # Veri seti
│   ├── training/           # Eğitim verileri
│   │   ├── benign/         # İyi huylu tümörler
│   │   └── malignant/      # Kötü huylu tümörler
│   └── validation/         # Doğrulama verileri
├── results/                # Sonuçlar ve grafikler
└── notebooks/              # Jupyter notebook'lar
```

## 📊 Veri Seti

Veri seti organize edilmiş klasör yapısında olmalıdır:
- `data/training/benign/` - Eğitim için benign görüntüler
- `data/training/malignant/` - Eğitim için malign görüntüler
- `data/validation/benign/` - Doğrulama için benign görüntüler
- `data/validation/malignant/` - Doğrulama için malign görüntüler

## 🔧 Kullanım

### Model Eğitimi

```bash
python train.py
```

### Tahmin Yapma

```bash
python predict.py --image path/to/image.jpg
```

### Web Arayüzü

```bash
python app.py
```

Tarayıcınızda `http://localhost:7860` adresini açın.

## 📈 Model Performansı

Eğitim sonrası aşağıdaki metrikler hesaplanır:
- Accuracy (Doğruluk)
- Precision (Kesinlik)
- Recall (Duyarlılık)
- F1-Score
- Confusion Matrix

## 🧪 Notlar

- Model eğitimi GPU ile daha hızlıdır
- Epoch sayısı ve batch size değerleri `config.py` dosyasında ayarlanabilir
- Data augmentation ayarları `config.py` içinde bulunabilir

## 📝 Lisans

Bu proje eğitim amaçlı geliştirilmiştir.

## 👨‍💻 Katkıda Bulunanlar

- Geliştirici: [Adınız]

## 🙏 Teşekkürler

Brain tumor detection için kullanılan açık kaynak veri setlerine teşekkürler.
