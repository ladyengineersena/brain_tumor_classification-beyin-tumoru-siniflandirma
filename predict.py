"""
Tahmin Scripti - Tek görüntü veya görüntü dizini için tahmin yapma
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image
from tensorflow import keras
import config
import matplotlib.pyplot as plt

def preprocess_image(image_path):
    """Görüntüyü ön işleme"""
    img = Image.open(image_path).convert('RGB')
    img = img.resize((config.IMG_WIDTH, config.IMG_HEIGHT))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array, img

def predict_image(model_path, image_path):
    """Tek bir görüntü için tahmin yap"""
    # Modeli yükle
    print(f"Model yükleniyor: {model_path}")
    model = keras.models.load_model(model_path)
    
    # Görüntüyü hazırla
    img_array, original_img = preprocess_image(image_path)
    
    # Tahmin yap
    predictions = model.predict(img_array, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx] * 100
    
    # Sonuçları yazdır
    print("\n" + "="*60)
    print("TAHMIN SONUCLARI")
    print("="*60)
    print(f"Görüntü: {image_path}")
    print(f"Sınıf: {config.CLASS_NAMES_TR[predicted_class_idx]}")
    print(f"Güven: %{confidence:.2f}")
    print("\nTüm sınıf olasılıkları:")
    for i, (class_name, prob) in enumerate(zip(config.CLASS_NAMES_TR, predictions[0])):
        print(f"  {class_name}: %{prob*100:.2f}")
    print("="*60)
    
    # Görüntü ve tahmini göster
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(original_img)
    plt.title("Orijinal Görüntü")
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.barh(config.CLASS_NAMES_TR, predictions[0] * 100, color=['green', 'red'])
    plt.xlabel('Olasılık (%)')
    plt.title('Sınıf Olasılıkları')
    plt.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'prediction_result.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return predicted_class_idx, confidence

def predict_directory(model_path, directory_path):
    """Bir dizindeki tüm görüntüler için tahmin yap"""
    # Modeli yükle
    print(f"Model yükleniyor: {model_path}")
    model = keras.models.load_model(model_path)
    
    # Görüntü dosyalarını bul
    image_files = []
    for ext in config.SUPPORTED_FORMATS:
        image_files.extend([f for f in os.listdir(directory_path) 
                           if f.lower().endswith(ext)])
    
    print(f"\n{len(image_files)} görüntü bulundu.")
    
    # Her görüntü için tahmin yap
    results = []
    for idx, image_file in enumerate(image_files, 1):
        image_path = os.path.join(directory_path, image_file)
        
        # Görüntüyü hazırla
        img_array, _ = preprocess_image(image_path)
        
        # Tahmin yap
        predictions = model.predict(img_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx] * 100
        
        results.append({
            'file': image_file,
            'class': config.CLASS_NAMES_TR[predicted_class_idx],
            'confidence': confidence
        })
        
        print(f"{idx}/{len(image_files)}: {image_file} -> "
              f"{config.CLASS_NAMES_TR[predicted_class_idx]} (%{confidence:.2f})")
    
    # Özet rapor
    print("\n" + "="*60)
    print("OZET RAPOR")
    print("="*60)
    for class_name in config.CLASS_NAMES_TR:
        count = sum(1 for r in results if r['class'] == class_name)
        percentage = (count / len(results)) * 100
        print(f"{class_name}: {count} görüntü (%{percentage:.2f})")
    print("="*60)
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Beyin Tümörü Sınıflandırma Tahmini')
    parser.add_argument('--model', type=str, default='models/best_model.h5',
                       help='Model dosyası yolu')
    parser.add_argument('--image', type=str, help='Tahmin yapılacak görüntü dosyası')
    parser.add_argument('--dir', type=str, help='Tahmin yapılacak dizin')
    
    args = parser.parse_args()
    
    # Model dosyası kontrolü
    if not os.path.exists(args.model):
        print(f"Hata: Model dosyası bulunamadı: {args.model}")
        sys.exit(1)
    
    # Görüntü veya dizin kontrolü
    if args.image:
        if not os.path.exists(args.image):
            print(f"Hata: Görüntü dosyası bulunamadı: {args.image}")
            sys.exit(1)
        predict_image(args.model, args.image)
    elif args.dir:
        if not os.path.exists(args.dir):
            print(f"Hata: Dizin bulunamadı: {args.dir}")
            sys.exit(1)
        predict_directory(args.model, args.dir)
    else:
        print("Lütfen --image veya --dir parametrelerinden birini belirtin.")
        parser.print_help()

if __name__ == "__main__":
    main()
