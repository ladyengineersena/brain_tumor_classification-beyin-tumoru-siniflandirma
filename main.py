# -*- coding: utf-8 -*-
"""
Beyin MRI Tumor Siniflandirma Projesi
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def create_model():
    """CNN modeli olusturur"""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 1)),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        Conv2D(256, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),
        
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    return model

def main():
    """Ana fonksiyon"""
    print("Beyin MRI Tumor Siniflandirma Projesi Baslatiliyor...")
    
    # Klasorleri olustur
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Model olustur
    print("CNN modeli olusturuluyor...")
    model = create_model()
    print(f"Model parametreleri: {model.count_params():,}")
    
    print("Proje hazir! Veri setinizi 'data/' klasorune yerlestirin ve tekrar calistirin.")

if __name__ == "__main__":
    main()
