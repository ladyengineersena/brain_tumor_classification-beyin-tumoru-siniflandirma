# -*- coding: utf-8 -*-
"""
Ornek Kullanim Scripti - Beyin MRI Tumor Siniflandirma
"""

import os
import sys

def check_environment():
    """Ortam kontrolu"""
    print("=== Ortam Kontrolu ===")
    
    # Python versiyonu
    print(f"Python versiyonu: {sys.version}")
    
    # Gerekli paketleri kontrol et
    packages = ['tensorflow', 'numpy', 'pandas', 'matplotlib', 'seaborn', 'sklearn', 'cv2', 'PIL']
    
    for package in packages:
        try:
            __import__(package)
            print(f"âœ“ {package} yuklu")
        except ImportError:
            print(f"âœ— {package} yuklu degil!")
    
    return True

def create_sample_data_structure():
    """Ornek veri yapisi olusturur"""
    print("=== Ornek Veri Yapisi Olusturuluyor ===")
    
    directories = [
        'data/train/benign',
        'data/train/malignant',
        'data/test/benign',
        'data/test/malignant'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"âœ“ {directory} olusturuldu")
    
    # Ornek README dosyasi
    readme_content = """
# Veri Seti Klasor Yapisi

Bu klasorlerde MRI goruntulerinizi organize edin:

- train/benign/: Egitim icin iyi huylu tumor goruntuleri
- train/malignant/: Egitim icin kotu huylu tumor goruntuleri  
- test/benign/: Test icin iyi huylu tumor goruntuleri
- test/malignant/: Test icin kotu huylu tumor goruntuleri

## Goruntu Formatlari
Desteklenen formatlar: .jpg, .jpeg, .png, .bmp, .tiff

## Goruntu Boyutlari
Model otomatik olarak goruntuleri 224x224 boyutuna yeniden boyutlandirir.
    """
    
    with open('data/README.txt', 'w', encoding='utf-8') as f:
        f.write(readme_content)
    
    print("âœ“ Veri klasorleri ve README olusturuldu")

def main():
    """Ana demo fonksiyonu"""
    print("Beyin MRI Tumor Siniflandirma - Ornek Kullanim")
    print("=" * 50)
    
    # Ortam kontrolu
    check_environment()
    
    print("\n" + "=" * 50)
    
    # Veri yapisini olustur
    create_sample_data_structure()
    
    print("\n" + "=" * 50)
    print("Demo tamamlandi!")
    print("\nSonraki adimlar:")
    print("1. MRI goruntulerinizi 'data/' klasorune yerlestirin")
    print("2. 'pip install -r requirements.txt' ile paketleri yukleyin")
    print("3. 'python main.py' komutu ile egitimi baslatin")
    print("4. Sonuclari 'results/' klasorunde inceleyin")

if __name__ == "__main__":
    main()
