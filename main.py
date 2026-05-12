# Klasifikasi Gambar Rock Paper Scissors menggunakan Convolutional Neural Network (CNN)
# Dataset: Rock Paper Scissors Images (Kaggle — drgfreeman/rockpaperscissors)
# Framework: TensorFlow & Keras

# 1. Import Library
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 2. Siapkan data latih dan data validasi menggunakan ImageDataGenerator
# ImageDataGenerator memudahkan preprocessing, pelabelan otomatis, dan augmentasi gambar
# rescale=1./255 — normalisasi nilai piksel dari [0, 255] menjadi [0, 1]
# validation_split=0.2 — 20% data digunakan sebagai data validasi
dataset_path = "./dataset/rps-cv-images"

train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Generator data latih — mengambil 80% data dari direktori dataset
train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),   # Semua gambar diubah ukurannya menjadi 150x150 piksel
    batch_size=32,
    class_mode='categorical', # Label dalam format one-hot encoding (multi-kelas)
    subset='training',
)

# Generator data validasi — mengambil 20% data dari direktori dataset
validation_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
)

# 3. Bangun arsitektur model CNN menggunakan Sequential
# Arsitektur: Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> Conv2D(128) -> MaxPool
#             -> Flatten -> Dense(512, ReLU) -> Dense(3, Softmax)
model = Sequential([
    # Blok konvolusi 1 — mengekstraksi fitur dasar (tepi, tekstur)
    Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2, 2),

    # Blok konvolusi 2 — mengekstraksi fitur yang lebih kompleks
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    # Blok konvolusi 3 — mengekstraksi fitur tingkat tinggi
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    # Flatten — meratakan feature map menjadi satu vektor 1D
    Flatten(),

    # Fully Connected Layer — melakukan klasifikasi berdasarkan fitur yang diekstraksi
    Dense(512, activation='relu'),

    # Output Layer — 3 neuron karena ada 3 kelas (paper, rock, scissors)
    # Softmax menghasilkan distribusi probabilitas untuk setiap kelas
    Dense(3, activation='softmax')
])

# Tampilkan ringkasan arsitektur model
model.summary()

# 4. Kompilasi model
# Loss: categorical_crossentropy — digunakan untuk klasifikasi multi-kelas dengan one-hot label
# Optimizer: adam — metode adaptif untuk memperbarui bobot model
# Metrics: accuracy — metrik yang dipantau selama pelatihan dan evaluasi
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# 5. Latih model menggunakan data latih selama 10 epoch
# ImageDataGenerator secara otomatis memberikan label sesuai nama direktori gambar
# Contoh: gambar di direktori "rock" akan otomatis dilabeli sebagai "rock"
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=10
)

# 6. Evaluasi performa model pada data validasi
val_loss, val_acc = model.evaluate(validation_generator)
print(f'Validation loss: {val_loss}, Validation accuracy: {val_acc}')

# 7. Prediksi hasil model pada gambar-gambar dari dataset validasi
# Output berupa probabilitas prediksi untuk setiap kelas
predictions = model.predict(validation_generator)
print(predictions)  # Output berupa probabilitas prediksi tiap kelas
