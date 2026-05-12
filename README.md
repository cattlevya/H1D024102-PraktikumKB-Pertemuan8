# H1D024102-PraktikumKB-Pertemuan8

Pengumpulan tugas praktikum Kecerdasan Buatan pertemuan 8.

## Klasifikasi Gambar Rock Paper Scissors menggunakan Convolutional Neural Network (CNN)

Program ini merupakan implementasi **Convolutional Neural Network (CNN)** menggunakan **TensorFlow** dan **Keras** untuk mengklasifikasikan gambar tangan yang menunjukkan gestur batu, kertas, atau gunting. Dataset yang digunakan adalah *Rock Paper Scissors Images* dari Kaggle.

---

### 1. Library yang Digunakan

**a. `numpy`**
Digunakan untuk operasi array numerik. Import library `numpy` terletak pada **baris ke-8**.

**b. `pandas`**
Digunakan sebagai dependensi pendukung dalam ekosistem TensorFlow. Import library `pandas` terletak pada **baris ke-9**.

**c. `tensorflow` & `keras`**
Merupakan library utama untuk membangun, melatih, dan mengevaluasi model CNN. Import dilakukan pada **baris ke-10 sampai 13**.

---

### 2. Dataset

Dataset yang digunakan adalah **Rock Paper Scissors Images** yang dapat diunduh dari:
[https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors](https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors)

Setelah diunduh dan diekstrak, struktur direktori dataset harus menjadi:

```
dataset/
└── rps-cv-images/
    ├── paper/
    │   ├── image 1.png
    │   ├── image 2.png
    │   └── ...
    ├── rock/
    │   ├── image 1.png
    │   ├── image 2.png
    │   └── ...
    └── scissors/
        ├── image 1.png
        ├── image 2.png
        └── ...
```

Dataset terdiri dari **3 kelas** gestur tangan:
- `paper` — gestur kertas
- `rock` — gestur batu
- `scissors` — gestur gunting

---

### 3. Persiapan Data dengan ImageDataGenerator

`ImageDataGenerator` digunakan pada **baris ke-19 sampai 38** untuk mempersiapkan data latih dan data validasi. Beberapa kemudahan yang disediakan antara lain:
- **Preprocessing data** — normalisasi nilai piksel dengan `rescale=1./255` (dari rentang [0, 255] menjadi [0, 1]).
- **Pelabelan otomatis** — label diberikan secara otomatis berdasarkan nama subdirektori tempat gambar berada.
- **Pembagian data** — `validation_split=0.2` membagi dataset menjadi 80% data latih dan 20% data validasi.

| Generator | Subset | Proporsi |
|---|---|---|
| `train_generator` | `training` | 80% dari total data |
| `validation_generator` | `validation` | 20% dari total data |

Semua gambar diubah ukurannya menjadi **150×150 piksel** dengan `target_size=(150, 150)`, dan diproses dalam batch berukuran **32** gambar per iterasi.

---

### 4. Arsitektur Model CNN

Model dibangun menggunakan `Sequential` pada **baris ke-43 sampai 63** dengan arsitektur sebagai berikut:

| Layer | Tipe | Filter/Neuron | Kernel | Aktivasi |
|---|---|---|---|---|
| Konvolusi 1 | Conv2D | 32 | 3×3 | ReLU |
| Pooling 1 | MaxPooling2D | — | 2×2 | — |
| Konvolusi 2 | Conv2D | 64 | 3×3 | ReLU |
| Pooling 2 | MaxPooling2D | — | 2×2 | — |
| Konvolusi 3 | Conv2D | 128 | 3×3 | ReLU |
| Pooling 3 | MaxPooling2D | — | 2×2 | — |
| Flatten | Flatten | — | — | — |
| Fully Connected | Dense | 512 | — | ReLU |
| Output | Dense | 3 | — | Softmax |

**Penjelasan setiap lapisan:**

- **Conv2D** — lapisan konvolusi yang mengekstraksi fitur dari gambar menggunakan filter. Jumlah filter meningkat (32 → 64 → 128) agar model dapat mempelajari fitur yang semakin kompleks di setiap blok.
- **MaxPooling2D** — lapisan pooling yang mengurangi dimensi spasial feature map dengan mengambil nilai terbesar dari setiap jendela 2×2, sehingga mempercepat pelatihan dan mengurangi overfitting.
- **Flatten** — meratakan feature map 3D menjadi vektor 1D agar dapat diproses oleh lapisan Dense.
- **Dense(512, ReLU)** — fully connected layer yang melakukan klasifikasi berdasarkan fitur yang telah diekstraksi.
- **Dense(3, Softmax)** — output layer dengan 3 neuron (sesuai jumlah kelas) yang menghasilkan distribusi probabilitas untuk setiap kelas.

Ringkasan arsitektur ditampilkan menggunakan `model.summary()` pada **baris ke-66**.

---

### 5. Kompilasi Model

Kompilasi model dilakukan pada **baris ke-72 sampai 76** dengan konfigurasi:
- **Loss**: `categorical_crossentropy` — digunakan untuk klasifikasi multi-kelas dengan label dalam format one-hot encoding.
- **Optimizer**: `adam` — metode adaptif untuk memperbarui bobot model secara efisien.
- **Metrics**: `accuracy` — metrik yang dipantau selama pelatihan dan evaluasi.

---

### 6. Pelatihan Model

Model dilatih pada **baris ke-82 sampai 86** dengan parameter:
- **Epochs**: 10 — model dilatih sebanyak 10 putaran.
- **Data latih**: `train_generator` — data latih yang disiapkan oleh `ImageDataGenerator`.
- **Data validasi**: `validation_generator` — digunakan untuk memantau performa model di setiap epoch.

`ImageDataGenerator` secara otomatis memberikan label sesuai nama direktori tempat gambar berada. Contohnya, gambar di direktori `rock` akan otomatis dilabeli sebagai `rock`.

Hasil pelatihan disimpan dalam variabel `history` untuk keperluan analisis lebih lanjut.

---

### 7. Evaluasi Model

Evaluasi dilakukan pada **baris ke-89 sampai 90** menggunakan `model.evaluate()` pada data validasi. Program menampilkan nilai **validation loss** dan **validation accuracy** akhir setelah pelatihan selesai.

---

### 8. Prediksi

Prediksi dilakukan pada **baris ke-94 sampai 95** menggunakan `model.predict()` pada data validasi. Output berupa array probabilitas untuk setiap kelas pada setiap gambar. Kelas dengan probabilitas tertinggi merupakan hasil prediksi model.

---

### 9. Cara Menjalankan Program

```bash
# Install dependencies
pip install tensorflow numpy pandas

# Unduh dan ekstrak dataset dari Kaggle ke direktori yang sama dengan main.py
# Pastikan struktur direktori dataset sudah sesuai (rockpaperscissors/paper, rock, scissors)

# Jalankan program
python main.py
```

---

### 10. Struktur File

| File | Deskripsi |
|---|---|
| `main.py` | Source code utama — membangun, melatih, dan mengevaluasi model CNN |
| `rockpaperscissors/` | Direktori dataset (diunduh dan diekstrak secara manual dari Kaggle) |
