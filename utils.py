"""
Yardımcı fonksiyonlar - Veri yükleme, görselleştirme ve değerlendirme
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
import config

def create_directories():
    """Gerekli dizinleri oluştur"""
    directories = [
        config.MODEL_DIR,
        config.RESULTS_DIR,
        config.DATA_DIR,
        config.TRAIN_DIR,
        config.VAL_DIR,
        config.TEST_DIR,
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ {directory} dizini oluşturuldu/mevcut")

def load_data():
    """Veri setini yükle"""
    print("\nVeri yükleniyor...")
    
    # ImageDataGenerator ile veri yükleme
    train_datagen = keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=config.ROTATION_RANGE,
        width_shift_range=config.WIDTH_SHIFT_RANGE,
        height_shift_range=config.HEIGHT_SHIFT_RANGE,
        shear_range=config.SHEAR_RANGE,
        zoom_range=config.ZOOM_RANGE,
        horizontal_flip=config.HORIZONTAL_FLIP,
        fill_mode=config.FILL_MODE,
        validation_split=config.VALIDATION_SPLIT
    )
    
    val_datagen = keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        validation_split=config.VALIDATION_SPLIT
    )
    
    train_generator = train_datagen.flow_from_directory(
        config.TRAIN_DIR,
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=config.SEED
    )
    
    val_generator = val_datagen.flow_from_directory(
        config.TRAIN_DIR,
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=config.BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=config.SEED
    )
    
    print(f"\n✓ Eğitim örnekleri: {train_generator.samples}")
    print(f"✓ Doğrulama örnekleri: {val_generator.samples}")
    print(f"✓ Sınıflar: {list(train_generator.class_indices.keys())}")
    
    return train_generator, val_generator

def build_model():
    """Transfer learning ile model oluştur"""
    print("\nModel oluşturuluyor...")
    
    # Base model
    if config.PRETRAINED_MODEL == "vgg16":
        base_model = keras.applications.VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=(config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS)
        )
    elif config.PRETRAINED_MODEL == "resnet50":
        base_model = keras.applications.ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=(config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS)
        )
    elif config.PRETRAINED_MODEL == "mobilenet":
        base_model = keras.applications.MobileNet(
            weights='imagenet',
            include_top=False,
            input_shape=(config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS)
        )
    else:
        base_model = keras.applications.VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=(config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS)
        )
    
    base_model.trainable = False
    
    # Model mimarisi
    model = keras.Sequential([
        base_model,
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(256, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(config.NUM_CLASSES, activation='softmax')
    ])
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"✓ Model oluşturuldu: {config.PRETRAINED_MODEL}")
    print(model.summary())
    
    return model

def plot_training_history(history):
    """Eğitim geçmişini görselleştir"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Eğitim Doğruluğu')
    axes[0].plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Doğruluk')
    axes[0].set_title('Model Doğruluğu')
    axes[0].legend()
    axes[0].grid(True)
    
    # Loss
    axes[1].plot(history.history['loss'], label='Eğitim Kaybı')
    axes[1].plot(history.history['val_loss'], label='Doğrulama Kaybı')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Kayıp')
    axes[1].set_title('Model Kaybı')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{config.RESULTS_DIR}/training_history.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"\n✓ Eğitim geçmişi kaydedildi: {config.RESULTS_DIR}/training_history.png")

def plot_confusion_matrix(y_true, y_pred, class_names):
    """Confusion matrix görselleştir"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('Gerçek Etiket')
    plt.xlabel('Tahmin Edilen Etiket')
    plt.tight_layout()
    plt.savefig(f'{config.RESULTS_DIR}/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    print(f"\n✓ Confusion matrix kaydedildi: {config.RESULTS_DIR}/confusion_matrix.png")

def evaluate_model(model, val_generator):
    """Modeli değerlendir"""
    print("\nModel değerlendiriliyor...")
    
    # Tahminleri al
    y_pred = model.predict(val_generator)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = val_generator.classes
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred_classes, 
                              target_names=config.CLASS_NAMES_TR))
    
    # Confusion matrix
    plot_confusion_matrix(y_true, y_pred_classes, config.CLASS_NAMES_TR)
    
    return y_true, y_pred_classes
