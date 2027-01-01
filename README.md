# Prediksi Churn Pelanggan

Proyek machine learning untuk memprediksi apakah pelanggan akan berhenti berlangganan (*churn*). Proyek ini berisi notebook untuk eksplorasi data dan pelatihan model, serta aplikasi Streamlit untuk mencoba prediksi pada data pelanggan baru.

## Fitur proyek

- Eksplorasi dan pembersihan dataset pelanggan.
- Membandingkan Logistic Regression, Random Forest, dan SVM menggunakan cross-validation.
- Mengevaluasi model dengan metrik klasifikasi dan confusion matrix.
- Menyimpan pipeline model terpilih ke `models/best_model.joblib`.
- Menyediakan antarmuka Streamlit untuk menghasilkan prediksi churn dan, bila didukung model, probabilitas churn.

## Struktur direktori

```text
.
├── code.ipynb
├── streamlit_app.py
├── pyproject.toml
├── uv.lock
├── dataset/
│   └── customer_churn_dataset-training-master.csv
└── models/
    └── best_model.joblib
```

## Kebutuhan

- Python **3.14 atau lebih baru**, sesuai `pyproject.toml`.
- [uv](https://docs.astral.sh/uv/) untuk memasang dependensi dari `pyproject.toml` dan `uv.lock`.

## Menjalankan aplikasi

Buka terminal pada direktori proyek, lalu jalankan:

```bash
uv sync
uv run streamlit run streamlit_app.py
```

Streamlit akan menampilkan alamat lokal di terminal (biasanya `http://localhost:8501`). Buka alamat tersebut di browser, isi informasi pelanggan, lalu pilih **Prediksi churn**.

Aplikasi memuat model dari `models/best_model.joblib`. Pastikan berkas tersebut tersedia sebelum menjalankan aplikasi.

## Menjalankan ulang analisis dan pelatihan

1. Pasang dependensi dengan `uv sync`.
2. Buka `code.ipynb` dari direktori utama proyek menggunakan Jupyter Notebook atau JupyterLab dengan interpreter proyek.
3. Jalankan seluruh sel notebook secara berurutan.

Notebook membaca `dataset/customer_churn_dataset-training-master.csv`, menghapus baris yang memiliki nilai kosong, menghapus kolom `CustomerID`, lalu memisahkan data latih dan uji secara stratified dengan rasio 80:20 dan `random_state=42`. Notebook membandingkan tiga model dengan 3-fold cross-validation dan skor utama `f1_macro`. Di bagian akhir, pipeline model terbaik disimpan ke `models/best_model.joblib`.

Jika menjalankan notebook dari terminal, aktifkan environment proyek dan pastikan kernel Jupyter menggunakan environment yang sama. File dataset harus tetap berada di direktori `dataset/` dengan nama yang sesuai.

## Informasi dataset

Dataset yang disertakan adalah `dataset/customer_churn_dataset-training-master.csv`. Data ini memiliki **440.832 baris** dan **12 kolom** menurut ringkasan notebook. README ini tidak mencantumkan sumber atau lisensi dataset karena informasinya tidak tersedia di berkas proyek.

| Kolom | Keterangan |
| --- | --- |
| `CustomerID` | ID pelanggan; dihapus sebelum pelatihan |
| `Age` | Usia pelanggan |
| `Gender` | Gender pelanggan |
| `Tenure` | Lama berlangganan |
| `Usage Frequency` | Frekuensi penggunaan |
| `Support Calls` | Jumlah panggilan ke dukungan |
| `Payment Delay` | Keterlambatan pembayaran |
| `Subscription Type` | Jenis langganan |
| `Contract Length` | Durasi kontrak |
| `Total Spend` | Total pengeluaran |
| `Last Interaction` | Jarak waktu sejak interaksi terakhir |
| `Churn` | Target: `1` berarti churn dan `0` berarti tidak churn |

Sepuluh kolom selain `CustomerID` dan `Churn` digunakan sebagai fitur model. Karena dataset adalah data pelanggan, hindari membagikan salinan yang memuat informasi sensitif tanpa izin yang sesuai.

## Catatan penggunaan

Prediksi dan probabilitas yang ditampilkan berasal dari model terlatih yang disertakan atau yang dihasilkan ulang melalui notebook. Hasil model merupakan estimasi untuk mendukung analisis, bukan kepastian bahwa seorang pelanggan akan churn.
