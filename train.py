"""
Model Eğitim Scripti - Beyin Tümörü Sınıflandırma
"""

import os
import tensorflow as tf
from tensorflow import keras
import config
import utils

def main():
    print("="*60)
    print("BEYIN TUMOR SINIFLANDIRMA - MODEL EGITIMI")
    print("="*60)
    
    # Dizinleri oluştur
    utils.create_directories()
    
    # Veriyi yükle
    train_generator, val_generator = utils.load_data()
    
    # Modeli oluştur
    model = utils.build_model()
    
    # Callback'leri tanımla
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=f"{config.MODEL_DIR}/best_model.h5",
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=config.MIN_LR,
            verbose=1
        ),
        keras.callbacks.CSVLogger(
            filename=f'{config.RESULTS_DIR}/training_log.csv'
        )
    ]
    
    # Modeli eğit
    print("\nModel eğitimi başlıyor...")
    print(f"Epochs: {config.EPOCHS}")
    print(f"Batch Size: {config.BATCH_SIZE}")
    print(f"Learning Rate: {config.LEARNING_RATE}")
    print("="*60)
    
    history = model.fit(
        train_generator,
        epochs=config.EPOCHS,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Eğitim geçmişini kaydet
    model.save(f"{config.MODEL_DIR}/final_model.h5")
    print(f"\n✓ Final model kaydedildi: {config.MODEL_DIR}/final_model.h5")
    
    # Eğitim geçmişini görselleştir
    utils.plot_training_history(history)
    
    # Modeli değerlendir
    print("\n" + "="*60)
    print("MODEL DEĞERLENDIRME")
    print("="*60)
    utils.evaluate_model(model, val_generator)
    
    print("\n" + "="*60)
    print("EGITIM TAMAMLANDI!")
    print("="*60)
    
    # Özet bilgiler
    print(f"\nModel kaydedildi: {config.MODEL_DIR}/")
    print(f"Sonuçlar: {config.RESULTS_DIR}/")
    print(f"\nEn iyi validasyon doğruluğu: {max(history.history['val_accuracy']):.4f}")
    print(f"Son eğitim doğruluğu: {history.history['accuracy'][-1]:.4f}")

if __name__ == "__main__":
    main()
