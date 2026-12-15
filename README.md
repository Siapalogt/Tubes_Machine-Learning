# DokterTomat
---

**DokterTomat** adalah sistem klasifikasi penyakit tanaman tomat berbasis *Computer Vision* dan *Machine Learning* (*Random Forest*) yang mampu mengidentifikasi kondisi kesehatan tomat melalui citra **daun** dan **buah**. Sistem ini dikembangkan untuk mengklasifikasikan **7 kelas** kondisi tomat—yaitu *Healthy Leaf*, *Healthy Fruit*, *Early Blight Leaf*, *Late Blight Leaf*, *Leaf Curl Leaf*, *Bushy Stunt Leaf*, dan *Target Spot Fruit*—dan terintegrasi dengan aplikasi web **Streamlit**.

---

## Deskripsi Dataset

Dataset yang digunakan terdiri atas **3.500 citra RGB** (500 citra untuk setiap kelas, tanpa file rusak/*corrupt*) yang terbagi menjadi **5 kelas organ daun (2.500 citra)** dan **2 kelas organ buah (1.000 citra)**, dengan proporsi **2 kelas sehat (1.000 citra)** dan **5 kelas berpenyakit (2.500 citra)**.

| Label (`y`) | Nama Kelas (Folder Dataset) | Deskripsi Kelas | Organ | Status | Jumlah Citra |
| :---: | :--- | :--- | :---: | :---: | :---: |
| `0` | `Bushy Stunt Leaf` | Bushy Stunt Leaf | Daun | Berpenyakit | 500 |
| `1` | `Early Blight Leaf` | Early Blight Leaf | Daun | Berpenyakit | 500 |
| `2` | `Healthy Fruits` | Healthy Fruit | Buah | Sehat | 500 |
| `3` | `Healthy Leaf` | Healthy Leaf | Daun | Sehat | 500 |
| `4` | `Late Blight Leaf` | Late Blight Leaf | Daun | Berpenyakit | 500 |
| `5` | `Leaf Curl Leaf` | Leaf Curl Leaf | Daun | Berpenyakit | 500 |
| `6` | `Target Spot Fruits` | Target Spot Fruit | Buah | Berpenyakit | 500 |

> **Catatan Dataset Mentah:** Folder `Raw Dataset/` (~800 MB) diabaikan melalui `.gitignore` agar repositori dan proses deploy Streamlit tetap ringan. Untuk menjalankan ulang Bagian 1–3 pada notebook, letakkan folder `Raw Dataset/` berisi 7 folder kelas di atas pada root direktori proyek. Untuk menjalankan langsung tahap pemodelan & evaluasi (Bagian 4–6), data fitur hasil ekstraksi sudah tersedia di [`outputs/tomato_features.csv`](outputs/tomato_features.csv).

---

## Alur Pipeline Sistem

Seluruh tahapan tersedia baik dalam bentuk **6 notebook modular** maupun **1 notebook gabungan lengkap** di [`notebooks/DokterTomat_Full_Pipeline.ipynb`](notebooks/DokterTomat_Full_Pipeline.ipynb):

1. **Exploratory Data Analysis (EDA) — [`01_eda_dataset.ipynb`](notebooks/01_eda_dataset.ipynb)**
   - Inventarisasi seluruh 3.500 citra RGB beserta metadata (`class_name`, `organ`, `status`, dan label target `y`) ke [`outputs/eda_inventory.csv`](outputs/eda_inventory.csv).
   - Validasi integritas file (0 file rusak), mode warna (`RGB`), variasi resolusi asli, serta visualisasi distribusi kelas dan sampel citra pada [`fig01_distribusi.png`](outputs/fig01_distribusi.png) dan [`fig02_sampel_7_kelas.png`](outputs/fig02_sampel_7_kelas.png).

2. **Preprocessing & Segmentasi Objek — [`02_preprocessing_segmentasi.ipynb`](notebooks/02_preprocessing_segmentasi.ipynb)**
   - Penyeragaman ukuran seluruh citra ke resolusi **`256 × 256` piksel** (RGB).
   - Segmentasi otomatis objek daun/buah dari latar belakang menggunakan ruang warna **CIELAB**, perhitungan jarak warna berbobot terhadap estimasi warna latar tepi citra, *Otsu thresholding*, operasi morfologi (`MORPH_OPEN` dan `MORPH_CLOSE`), serta *contour filling* (kontur terbesar) untuk mengatasi pantulan cahaya (*glare*).
   - Validasi visual hasil segmentasi pada 7 kelas tersimpan di [`fig03_validasi_segmentasi_7kelas.png`](outputs/fig03_validasi_segmentasi_7kelas.png).

3. **Ekstraksi Fitur Citra — [`03_ekstraksi_fitur.ipynb`](notebooks/03_ekstraksi_fitur.ipynb)**
   - Mengekstrak **35 fitur numerik** dari area objek tersegmentasi (dengan memfilter piksel silau/glare `V > 235` dan `S < 35`) ke dataset tabular [`outputs/tomato_features.csv`](outputs/tomato_features.csv) (3.500 baris × 40 kolom: 5 metadata + 35 fitur):
     - **Fitur Warna (24 fitur):** *Mean* dan *standard deviation* pada kanal **RGB**, **HSV**, dan **CIELAB** (18 fitur), 4 rasio warna gejala penyakit (`ratio_green`, `ratio_yellow`, `ratio_brown_dark`, `ratio_red`), serta 2 fitur kuantil (`L_q10` dan `A_q90`).
     - **Fitur Tekstur (6 fitur):** 5 properti **GLCM** (*Gray-Level Co-occurrence Matrix*: `glcm_contrast`, `glcm_dissimilarity`, `glcm_homogeneity`, `glcm_energy`, `glcm_correlation` dengan 32 level kuantisasi, jarak `[1, 3]`, 4 sudut) dan `laplacian_var`.
     - **Fitur Bentuk / *Shape* (5 fitur):** `area_ratio`, `aspect_ratio`, `circularity`, `solidity`, dan `extent`.
   - Visualisasi sebaran fitur kunci antar 7 kelas tersimpan di [`fig04_sebaran_fitur_7kelas.png`](outputs/fig04_sebaran_fitur_7kelas.png).

4. **Preprocessing Data Tabular — [`04_tabular_preprocessing.ipynb`](notebooks/04_tabular_preprocessing.ipynb)**
   - Pemeriksaan kualitas data (0 *missing values*) dan penghapusan **24 baris duplikat** sehingga tersisa **3.476 baris unik** untuk mencegah *data leakage*.
   - Pembagian data secara *stratified* dengan rasio **80% Train (2.780 sampel) : 20% Test (696 sampel)** (`random_state=42`).
   - Standarisasi fitur menggunakan **`StandardScaler`** yang di-*fit* hanya pada data latih (`X_train`), lalu disimpan ke [`models/scaler.pkl`](models/scaler.pkl) dan [`outputs/split_data.joblib`](outputs/split_data.joblib), beserta visualisasi di [`fig05_perbandingan_skala.png`](outputs/fig05_perbandingan_skala.png).

5. **Pemodelan & Eksperimen Random Forest — [`05_modeling_eksperimen_rf.ipynb`](notebooks/05_modeling_eksperimen_rf.ipynb)**
   - Model *baseline* `RandomForestClassifier`, eksperimen perbandingan kombinasi fitur ([`fig06_eksperimen1_kombinasi_fitur.png`](outputs/fig06_eksperimen1_kombinasi_fitur.png)), analisis *overfitting* vs *underfitting* pada variasi `max_depth` dan `n_estimators` ([`fig07_eksperimen2_overfit_underfit.png`](outputs/fig07_eksperimen2_overfit_underfit.png)), serta *hyperparameter tuning* menggunakan **`GridSearchCV` (5-Fold Stratified CV)**.
   - Model terbaik (`RandomForestClassifier(n_estimators=300, max_depth=12, class_weight='balanced', random_state=42)`) disimpan ke [`models/best_model.pkl`](models/best_model.pkl).

6. **Evaluasi Kinerja & Verifikasi Model — [`06_evaluasi_model.ipynb`](notebooks/06_evaluasi_model.ipynb)**
   - Pengujian pada 696 sampel Data Uji menghasilkan **Accuracy `96.98%`**, **Macro Precision `97.01%`**, **Macro Recall `96.96%`**, dan **Macro F1-Score `96.97%`** ([`outputs/evaluasi_per_kelas.csv`](outputs/evaluasi_per_kelas.csv)).
   - Visualisasi Confusion Matrix 7×7 ([`fig08_confusion_matrix.png`](outputs/fig08_confusion_matrix.png)), kurva Precision-Recall / PR-AUC ([`fig09_pr_auc_curve.png`](outputs/fig09_pr_auc_curve.png)), dan Feature Importance ([`fig10_feature_importance.png`](outputs/fig10_feature_importance.png)).

---

## Aplikasi Web Streamlit (`app/`)

Antarmuka web dibangun menggunakan **Streamlit** ([`app/app.py`](app/app.py)) yang terhubung ke pipeline inferensi ([`app/pipeline.py`](app/pipeline.py)) dengan 4 fungsi inti:
1. **Unggah & Pratinjau Foto** (`JPG` / `JPEG` / `PNG`, maks. `5 MB`, dengan koreksi orientasi EXIF).
2. **Tombol "Deteksi Penyakit"** yang aktif setelah foto valid diunggah.
3. **Indikator Loading** (*"Sedang menganalisis gambar..."*) selama proses segmentasi, ekstraksi 35 fitur, scaling, dan klasifikasi.
4. **Hasil Klasifikasi** menampilkan nama kondisi/penyakit, persentase keyakinan (`0–100%`) beserta *progress bar*, serta penanganan pesan singkat jika foto gagal diproses atau tidak dikenali.

---

## Cara Menjalankan Secara Lokal

```bash
# 1. Install dependensi
pip install -r requirements.txt

# 2. Jalankan aplikasi Streamlit
streamlit run app/app.py
```

---

## Struktur Direktori Proyek

```text
TUBES/
├── app/
│   ├── assets/
│   │   ├── tomato_mascot.png                 # Logo maskot DokterTomat
│   │   └── photo_tips_examples.png           # Aset ilustrasi tips foto
│   ├── app.py                                # Antarmuka web Streamlit
│   └── pipeline.py                           # Pipeline segmentasi, 35 fitur, & inferensi
├── models/
│   ├── best_model.pkl                        # Model Random Forest terbaik (GridSearchCV)
│   └── scaler.pkl                            # StandardScaler hasil fit pada X_train
├── notebooks/
│   ├── DokterTomat_Full_Pipeline.ipynb       # Notebook gabungan lengkap (Bagian 1–6)
│   ├── 01_eda_dataset.ipynb                  # EDA & inventarisasi 3.500 citra
│   ├── 02_preprocessing_segmentasi.ipynb     # Resize 256x256 & segmentasi CIELAB + Otsu
│   ├── 03_ekstraksi_fitur.ipynb              # Ekstraksi 35 fitur (Warna, Tekstur, Bentuk)
│   ├── 04_tabular_preprocessing.ipynb        # Deduplikasi, split 80:20, & StandardScaler
│   ├── 05_modeling_eksperimen_rf.ipynb       # Eksperimen & tuning Random Forest
│   └── 06_evaluasi_model.ipynb               # Evaluasi metrik, CM, PR-AUC, & verifikasi
├── outputs/
│   ├── eda_inventory.csv                     # Metadata inventaris 3.500 citra
│   ├── tomato_features.csv                   # Dataset tabular hasil ekstraksi 35 fitur
│   ├── split_data.joblib                     # Data train/test (asli & terstandarisasi)
│   ├── evaluasi_per_kelas.csv                # Metrik Precision, Recall, F1, & PR-AUC
│   ├── feature_importance.csv                # Bobot kepentingan 35 fitur
│   ├── exp1_kombinasi_fitur.csv              # Hasil eksperimen kombinasi fitur
│   ├── exp2_variasi_max_depth.csv            # Hasil eksperimen variasi max_depth
│   ├── exp2_variasi_n_estimators.csv         # Hasil eksperimen variasi n_estimators
│   ├── gridsearch_cv_results.csv             # Hasil lengkap GridSearchCV 5-Fold
│   └── fig01_*.png ... fig10_*.png           # Visualisasi EDA hingga evaluasi model
├── .gitignore                                # Mengabaikan Raw Dataset/, .venv/, & cache
├── packages.txt                              # Paket sistem Linux untuk Streamlit Cloud
├── requirements.txt                          # Daftar dependensi Python
└── README.md
```
