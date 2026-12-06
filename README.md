# DokterTomat
---

**DokterTomat** adalah sistem klasifikasi penyakit tanaman tomat berbasis *Computer Vision* dan *Machine Learning* yang mampu mengidentifikasi kondisi kesehatan tomat melalui citra **daun** dan **buah**. Sistem ini dikembangkan untuk mengklasifikasikan **7 kelas** kondisi tomat—yaitu *Healthy Leaf*, *Healthy Fruit*, *Early Blight Leaf*, *Late Blight Leaf*, *Leaf Curl Leaf*, *Bushy Stunt Leaf*, dan *Target Spot Fruit*.

---

## Deskripsi Dataset

Dataset yang digunakan terdiri atas **3.500 citra RGB** (500 citra untuk setiap kelas, tanpa file rusak/*corrupt*) yang terbagi menjadi **5 kelas organ daun (2.500 citra)** dan **2 kelas organ buah (1.000 citra)**, dengan proporsi **2 kelas sehat (1.000 citra)** dan **5 kelas berpenyakit (2.500 citra)**.

| Label (`y`) | Nama Kelas (Folder Dataset) | Deskripsi Kelas | Organ | Status | Jumlah Citra |
| :---: | :--- | :--- | :---: | :---: | :---: |
| `0` | `Bushy Stunt Virus` | Bushy Stunt Leaf | Daun | Berpenyakit | 500 |
| `1` | `Early Blight Leaf` | Early Blight Leaf | Daun | Berpenyakit | 500 |
| `2` | `Healthy Fruits` | Healthy Fruit | Buah | Sehat | 500 |
| `3` | `Healthy Leaf` | Healthy Leaf | Daun | Sehat | 500 |
| `4` | `Late Blight leaf` | Late Blight Leaf | Daun | Berpenyakit | 500 |
| `5` | `Leaf Curl Virus` | Leaf Curl Leaf | Daun | Berpenyakit | 500 |
| `6` | `Target Spot Fruits` | Target Spot Fruit | Buah | Berpenyakit | 500 |

---

## Alur Pipeline Sistem

Tahapan pemrosesan citra hingga persiapan data tabular telah diimplementasikan secara modular di folder [`notebooks/`](notebooks/):

1. **Exploratory Data Analysis (EDA) — [`01_eda_dataset.ipynb`](notebooks/01_eda_dataset.ipynb)**
   - Inventarisasi seluruh 3.500 citra RGB beserta metadata (`class_name`, `organ`, `status`, dan label target `y`) ke [`outputs/eda_inventory.csv`](outputs/eda_inventory.csv).
   - Validasi integritas file (0 file rusak), mode warna (`RGB`), variasi resolusi asli, serta visualisasi distribusi kelas dan sampel citra pada [`fig01_distribusi.png`](outputs/fig01_distribusi.png) dan [`fig02_sampel_7_kelas.png`](outputs/fig02_sampel_7_kelas.png).

2. **Preprocessing & Segmentasi Objek — [`02_preprocessing_segmentasi.ipynb`](notebooks/02_preprocessing_segmentasi.ipynb)**
   - Penyeragaman ukuran seluruh citra ke resolusi **`256 × 256` piksel** (RGB).
   - Segmentasi otomatis objek daun/buah dari latar belakang menggunakan konversi ruang warna **CIELAB**, perhitungan jarak warna berbobot terhadap estimasi warna latar tepi citra, *Otsu thresholding*, operasi morfologi (`MORPH_OPEN` dan `MORPH_CLOSE`), serta *contour filling* (mengambil kontur terbesar untuk menambal area pantulan cahaya/*glare*).
   - Validasi visual hasil segmentasi pada 7 kelas tersimpan di [`fig03_validasi_segmentasi_7kelas.png`](outputs/fig03_validasi_segmentasi_7kelas.png).

3. **Ekstraksi Fitur Citra — [`03_ekstraksi_fitur.ipynb`](notebooks/03_ekstraksi_fitur.ipynb)**
   - Mengekstrak **35 fitur numerik** dari area objek tersegmentasi (dengan memfilter piksel silau/glare `V > 235` dan `S < 35`) ke dalam dataset tabular [`outputs/tomato_features.csv`](outputs/tomato_features.csv) (3.500 baris × 40 kolom: 5 kolom metadata + 35 kolom fitur):
     - **Fitur Warna (24 fitur):** *Mean* dan *standard deviation* pada kanal **RGB**, **HSV**, dan **CIELAB** (18 fitur), 4 rasio warna gejala penyakit (`ratio_green`, `ratio_yellow`, `ratio_brown_dark`, `ratio_red`), serta 2 fitur kuantil (`L_q10` untuk area gelap/bercak dan `A_q90` untuk area kemerahan).
     - **Fitur Tekstur (6 fitur):** 5 properti **GLCM** (*Gray-Level Co-occurrence Matrix*: `glcm_contrast`, `glcm_dissimilarity`, `glcm_homogeneity`, `glcm_energy`, `glcm_correlation` dengan 32 level kuantisasi, jarak `[1, 3]`, 4 sudut) dan `laplacian_var`.
     - **Fitur Bentuk / *Shape* (5 fitur):** `area_ratio`, `aspect_ratio`, `circularity`, `solidity`, dan `extent`.
   - Visualisasi sebaran fitur kunci antar 7 kelas tersimpan di [`fig04_sebaran_fitur_7kelas.png`](outputs/fig04_sebaran_fitur_7kelas.png).

4. **Preprocessing Data Tabular — [`04_tabular_preprocessing.ipynb`](notebooks/04_tabular_preprocessing.ipynb)**
   - Pemeriksaan kualitas data (0 *missing values*) dan penghapusan **24 baris duplikat** sehingga tersisa **3.476 baris unik** untuk mencegah *data leakage*.
   - Pembagian data secara *stratified* dengan rasio **80% Train (2.780 sampel) : 20% Test (696 sampel)** (`random_state=42`).
   - Standarisasi fitur menggunakan **`StandardScaler`** yang di-*fit* **hanya pada data latih** (`X_train`) agar bebas dari *data leakage*, lalu disimpan ke [`models/scaler.pkl`](models/scaler.pkl) dan [`outputs/split_data.joblib`](outputs/split_data.joblib), beserta visualisasi perbandingan skala di [`fig05_perbandingan_skala.png`](outputs/fig05_perbandingan_skala.png).

---

## Struktur Direktori Proyek

```text
TUBES/
├── app/                                      # Direktori aplikasi web (tahap implementasi)
├── models/
│   └── scaler.pkl                            # StandardScaler hasil fit pada X_train
├── notebooks/
│   ├── 01_eda_dataset.ipynb                  # EDA & inventarisasi 3.500 citra
│   ├── 02_preprocessing_segmentasi.ipynb     # Resize 256x256 & segmentasi CIELAB + Otsu
│   ├── 03_ekstraksi_fitur.ipynb              # Ekstraksi 35 fitur (Warna, Tekstur, Bentuk)
│   └── 04_tabular_preprocessing.ipynb        # Deduplikasi, split 80:20, & StandardScaler
├── outputs/
│   ├── eda_inventory.csv                     # Metadata inventaris 3.500 citra
│   ├── tomato_features.csv                   # Dataset tabular hasil ekstraksi 35 fitur
│   ├── split_data.joblib                     # Data train/test (asli & terstandarisasi)
│   ├── fig01_distribusi.png                  # Grafik distribusi kelas, status, dan organ
│   ├── fig02_sampel_7_kelas.png              # Contoh citra asli dari 7 kelas
│   ├── fig03_validasi_segmentasi_7kelas.png  # Perbandingan sebelum & sesudah segmentasi
│   ├── fig04_sebaran_fitur_7kelas.png        # Boxplot sebaran 6 fitur kunci antar kelas
│   └── fig05_perbandingan_skala.png          # Perbandingan skala sebelum & sesudah scaling
└── README.md
```

---

## Tahapan Selanjutnya

- Pelatihan dan evaluasi model klasifikasi *Machine Learning* menggunakan data latih/uji pada `outputs/split_data.joblib`.
- Integrasi model terlatih dan `models/scaler.pkl` bersama fungsi segmentasi serta ekstraksi 35 fitur ke dalam antarmuka aplikasi di folder `app/`.
