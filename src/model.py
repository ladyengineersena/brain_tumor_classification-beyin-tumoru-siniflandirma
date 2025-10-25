# -*- coding: utf-8 -*-
"""
Model Mimarisi ve Yardimci Fonksiyonlar
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

class ModelArchitectures:
    def __init__(self, img_size=(224, 224), num_classes=2):
        self.img_size = img_size
        self.num_classes = num_classes
    
    def create_simple_cnn(self):
        """Basit CNN mimarisi"""
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=(*self.img_size, 1)),
            MaxPooling2D(2, 2),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Flatten(),
            Dense(512, activation='relu'),
            Dropout(0.5),
            Dense(self.num_classes, activation='softmax')
        ])
        return model
    
    def create_advanced_cnn(self):
        """Gelismis CNN mimarisi"""
        model = Sequential([
            # Ilk blok
            Conv2D(32, (3, 3), activation='relu', input_shape=(*self.img_size, 1)),
            BatchNormalization(),
            Conv2D(32, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Dropout(0.25),
            
            # Ikinci blok
            Conv2D(64, (3, 3), activation='relu'),
            BatchNormalization(),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Dropout(0.25),
            
            # Ucuncu blok
            Conv2D(128, (3, 3), activation='relu'),
            BatchNormalization(),
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Dropout(0.25),
            
            # Dorduncu blok
            Conv2D(256, (3, 3), activation='relu'),
            BatchNormalization(),
            Conv2D(256, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Dropout(0.25),
            
            # Tam baglanti katmanlari
            Flatten(),
            Dense(512, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            Dense(256, activation='relu'),
            Dropout(0.5),
            Dense(1, activation='sigmoid')  # Binary classification
        ])
        return model

class ModelUtils:
    @staticmethod
    def compile_model(model, optimizer='adam', learning_rate=0.001):
        """Modeli derler"""
        if optimizer.lower() == 'adam':
            opt = Adam(learning_rate=learning_rate)
        else:
            opt = Adam(learning_rate=learning_rate)
        
        model.compile(
            optimizer=opt,
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        return model
    
    @staticmethod
    def get_callbacks(model_name='model', patience=10):
        """Callback'leri olusturur"""
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=patience//2,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                f'models/{model_name}_best.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ]
        return callbacks

def main():
    """Model mimarileri demo'su"""
    print("Model Mimarileri Demo")
    print("=" * 30)
    
    architectures = ModelArchitectures()
    
    # Farkli modelleri olustur
    models = {
        'Basit CNN': architectures.create_simple_cnn(),
        'Gelismis CNN': architectures.create_advanced_cnn()
    }
    
    # Modelleri derle ve ozetlerini goster
    for name, model in models.items():
        print(f"\n{name}:")
        print("-" * 20)
        model = ModelUtils.compile_model(model)
        print(f"Model parametreleri: {model.count_params():,}")

if __name__ == "__main__":
    main()
