# -*- coding: utf-8 -*-
"""
Veri On Isleme ve Analiz Modulu
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    def __init__(self, img_size=(224, 224)):
        self.img_size = img_size
        
    def load_and_preprocess_image(self, image_path):
        """Tek bir goruntuyu yukler ve on isler"""
        try:
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            
            if image is None:
                print(f"Uyari: {image_path} yuklenemedi")
                return None
            
            # Boyutu yeniden ayarla
            image = cv2.resize(image, self.img_size)
            
            # Normalize et
            image = image.astype(np.float32) / 255.0
            
            return image
            
        except Exception as e:
            print(f"Hata: {image_path} islenirken hata olustu - {e}")
            return None
    
    def analyze_dataset(self, data_dir):
        """Veri setini analiz eder"""
        analysis = {
            'total_images': 0,
            'class_counts': {},
            'image_sizes': [],
            'file_formats': {},
            'corrupted_files': []
        }
        
        for class_name in ['benign', 'malignant']:
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.exists(class_dir):
                continue
                
            class_count = 0
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    file_path = os.path.join(class_dir, filename)
                    
                    # Dosya formatini kaydet
                    ext = filename.lower().split('.')[-1]
                    analysis['file_formats'][ext] = analysis['file_formats'].get(ext, 0) + 1
                    
                    # Goruntu boyutunu kontrol et
                    try:
                        with Image.open(file_path) as img:
                            analysis['image_sizes'].append(img.size)
                    except Exception:
                        analysis['corrupted_files'].append(file_path)
                        continue
                    
                    class_count += 1
            
            analysis['class_counts'][class_name] = class_count
            analysis['total_images'] += class_count
        
        return analysis

def main():
    """Veri on isleme demo'su"""
    print("Veri On Isleme Modulu Demo")
    print("=" * 40)
    
    preprocessor = DataPreprocessor()
    
    # Veri analizi
    source_dir = 'data'
    if os.path.exists(source_dir):
        analysis = preprocessor.analyze_dataset(source_dir)
        print(f"Toplam goruntu: {analysis['total_images']}")
        print(f"Sinif dagilimi: {analysis['class_counts']}")
    else:
        print(f"'{source_dir}' klasoru bulunamadi!")

if __name__ == "__main__":
    main()
