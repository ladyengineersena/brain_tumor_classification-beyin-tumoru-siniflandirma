# Beyin MRI Tumor Siniflandirma Projesi

Bu proje, beyin MRI goruntulerinden benign (iyi huylu) ve malign (kotu huylu) tumorleri siniflandirmak icin derin ogrenme teknikleri kullanir.

## Proje Yapisi

`
brain_tumor_classification/
â”œâ”€â”€ data/                     # Veri klasoru
â”‚   â”œâ”€â”€ train/               # Egitim verisi
â”‚   â”‚   â”œâ”€â”€ benign/         # Iyi huylu tumorler
â”‚   â”‚   â””â”€â”€ malignant/      # Kotu huylu tumorler
â”‚   â”œâ”€â”€ test/               # Test verisi
â”‚   â”‚   â”œâ”€â”€ benign/
â”‚   â”‚   â””â”€â”€ malignant/
â”‚   â””â”€â”€ README.txt          # Veri yapisi aciklamasi
â”œâ”€â”€ src/                     # Kaynak kod modulleri
â”‚   â”œâ”€â”€ data_preprocessing.py
â”‚   â””â”€â”€ model.py
â”œâ”€â”€ models/                  # Egitilmis modeller
â”œâ”€â”€ results/                 # Sonuclar ve grafikler
â”œâ”€â”€ main.py                  # Ana calistirma dosyasi
â”œâ”€â”€ demo.py                  # Ornek kullanim scripti
â”œâ”€â”€ requirements.txt         # Gerekli paketler
â”œâ”€â”€ README.md               # Detayli dokumantasyon
â””â”€â”€ .gitignore              # Git ignore dosyasi
`

## Hizli Baslangic

1. **Paketleri Yukleyin:**
   `ash
   pip install -r requirements.txt
   `

2. **Veri Yapisini Olusturun:**
   `ash
   python demo.py
   `

3. **MRI Goruntulerinizi Yerlestirin:**
   - data/train/benign/ klasorune iyi huylu tumor goruntuleri
   - data/train/malignant/ klasorune kotu huylu tumor goruntuleri
   - data/test/ klasorune test goruntuleri

4. **Modeli Egitin:**
   `ash
   python main.py
   `

## Model Mimarisi

- **CNN Tabanli**: 4 konvolusyon blogu
- **Batch Normalization**: Egitim stabilitesi icin
- **Dropout**: Overfitting onleme
- **Binary Classification**: Sigmoid cikis katmani
- **Adam Optimizer**: Ogrenme orani 0.001

## Performans Metrikleri

- DoÄŸruluk (Accuracy)
- Hassasiyet (Precision)  
- Duyarlilik (Recall)
- F1-Score

## Teknik Gereksinimler

- Python 3.8+
- TensorFlow 2.15.0
- En az 8GB RAM (GPU onerilir)
- Veri seti boyutuna gore depolama

## Lisans

Bu proje egitim amacli olusturulmustur. Ticari kullanim icin uygun degildir.

## Katkida Bulunma

1. Fork yapin
2. Feature branch olusturun
3. Commit yapin
4. Pull Request olusturun

---

**Not**: Bu proje sadece egitim amaclidir. Gercek tibbi tani icin kullanilmamalidir.
