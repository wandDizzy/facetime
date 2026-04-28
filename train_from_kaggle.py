"""
Навчання моделі на датасеті FER-2013 з Kaggle
"""
import os
import sys
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

DATA_DIR = 'data'
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR  = os.path.join(DATA_DIR, 'test')
MODEL_PATH = os.path.join('models', 'emotion_model.h5')

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']


def download_dataset():
    """Завантаження FER-2013 через Kaggle API"""
    try:
        import importlib
        importlib.import_module('kaggle')
    except ImportError:
        print("Встановлення kaggle...")
        os.system(f'{sys.executable} -m pip install kaggle')

    if os.path.exists(TRAIN_DIR):
        print("✅ Датасет вже є.")
        return True

    print("⬇️  Завантаження FER-2013 з Kaggle...")
    print("   Потрібен файл ~/.kaggle/kaggle.json з токеном.")
    print("   Отримати: https://www.kaggle.com/settings → API → Create New Token\n")

    os.makedirs(DATA_DIR, exist_ok=True)
    os.system(f'kaggle datasets download -d msambare/fer2013 -p {DATA_DIR} --unzip')

    if os.path.exists(TRAIN_DIR):
        print("✅ Датасет завантажено.")
        return True

    print("❌ Не вдалось завантажити. Завантажте вручну:")
    print("   https://www.kaggle.com/datasets/msambare/fer2013")
    print(f"   Розпакуйте у папку: {DATA_DIR}/")
    return False


def build_cnn():
    """CNN для класифікації емоцій на 48x48 grayscale зображеннях"""
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(48, 48, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 4
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Classifier
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(len(EMOTIONS), activation='softmax'),
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


def train():
    if not os.path.exists(TRAIN_DIR):
        ok = download_dataset()
        if not ok:
            return

    model = build_cnn()
    model.summary()

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest',
    )
    val_gen = ImageDataGenerator(rescale=1.0 / 255)

    train_data = train_gen.flow_from_directory(
        TRAIN_DIR,
        target_size=(48, 48),
        color_mode='grayscale',
        batch_size=64,
        class_mode='categorical',
        shuffle=True,
    )
    val_data = None
    if os.path.exists(TEST_DIR):
        val_data = val_gen.flow_from_directory(
            TEST_DIR,
            target_size=(48, 48),
            color_mode='grayscale',
            batch_size=64,
            class_mode='categorical',
            shuffle=False,
        )

    os.makedirs('models', exist_ok=True)
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6, verbose=1),
    ]

    print("\n🎯 Початок навчання...\n")
    model.fit(
        train_data,
        epochs=60,
        validation_data=val_data,
        callbacks=callbacks,
    )

    print(f"\n✅ Модель збережена: {MODEL_PATH}")


if __name__ == '__main__':
    if '--download' in sys.argv:
        download_dataset()
    elif '--train' in sys.argv:
        train()
    else:
        print("Використання:")
        print("  python train_from_kaggle.py --download   # завантажити датасет")
        print("  python train_from_kaggle.py --train      # завантажити (якщо треба) і навчити")
        train()
