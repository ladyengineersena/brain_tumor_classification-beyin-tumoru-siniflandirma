"""
Yapılandırma dosyası - Model ve eğitim parametreleri
"""

# Veri Yolları
DATA_DIR = "data"
TRAIN_DIR = "data/training"
VAL_DIR = "data/validation"
TEST_DIR = "data/testing"
MODEL_DIR = "models"
RESULTS_DIR = "results"

# Görüntü Parametreleri
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3
BATCH_SIZE = 32
NUM_CLASSES = 2

# Eğitim Parametreleri
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
SEED = 42

# Model Parametreleri
MODEL_NAME = "brain_tumor_classifier"
USE_TRANSFER_LEARNING = True
PRETRAINED_MODEL = "vgg16"  # vgg16, resnet50, mobilenet, efficientnet
FINE_TUNE_EPOCHS = 10

# Data Augmentation Parametreleri
ROTATION_RANGE = 20
WIDTH_SHIFT_RANGE = 0.1
HEIGHT_SHIFT_RANGE = 0.1
SHEAR_RANGE = 0.2
ZOOM_RANGE = 0.2
HORIZONTAL_FLIP = True
FILL_MODE = "nearest"

# Callback Parametreleri
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_PATIENCE = 5
REDUCE_LR_FACTOR = 0.5
MIN_LR = 1e-7

# Sınıf İsimleri
CLASS_NAMES = ["benign", "malignant"]
CLASS_NAMES_TR = ["İyi Huylu", "Kötü Huylu"]

# Dosya Formatları
SUPPORTED_FORMATS = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
