# Tugas Besar AI & Big Data: Deteksi Fraud Transaksi Mobile Money dengan PySpark

Raihan Fachriza · 103012300307 · Mata Kuliah Artificial Intelligence dan Big Data
Studi kasus 3: **Analisis Fraud pada Transaksi Keuangan**

Proyek *end-to-end* yang memproses **6,36 juta transaksi** (dataset PaySim, ±470 MB) dengan **Apache Spark** (PySpark DataFrame API, Spark SQL, MLlib): akuisisi data, profiling, pemeriksaan kualitas, cleaning, EDA, feature engineering, normalisasi, pelatihan empat model AI (Logistic Regression, Random Forest, Gradient-Boosted Trees, Multilayer Perceptron), tuning threshold, evaluasi, interpretasi model, dan uji skalabilitas Spark.

**Pertanyaan utama:** pola apa yang membedakan transaksi fraud dari transaksi normal, dan seberapa akurat model AI di Spark dapat mendeteksinya ketika fraud hanya 0,13% dari seluruh transaksi?

## Ringkasan hasil

Data uji: 415.877 transaksi TRANSFER/CASH_OUT, 1.254 di antaranya fraud. Threshold tiap model dipilih pada data validasi.

| Model | AUC-PR | Precision | Recall | Fraud lolos | Alarm palsu | Nominal fraud tertangkap |
|---|---|---|---|---|---|---|
| Logistic Regression | 0,9971 | 100,00% | 99,36% | 8 | 0 | 97,68% |
| Random Forest | 0,9833 | 100,00% | 99,44% | 7 | 0 | 99,68% |
| **GBT** | 0,9921 | 100,00% | 99,68% | 4 | 0 | 99,89% |
| MLP (Deep Learning) | 0,7435 | 98,97% | 99,68% | 4 | 13 | 99,89% |
| Aturan lama isFlaggedFraud | – | 100,00% | 0,24% | 1.251 | 0 | 0,64% |

Model terbaik dipilih berdasarkan AUC-PR **validation** (GBT). Knowledge utama:

* Fraud hanya terjadi pada TRANSFER dan CASH_OUT; 97,8% fraud menguras seluruh saldo pengirim.
* 4.078 dari 4.097 fraud TRANSFER langsung diikuti CASH_OUT bernominal sama: pola kuras saldo, pindah ke akun penampung, tarik tunai.
* Fraud rate melonjak hingga ±22% pada jam 3–5 karena fraud berjalan konstan saat transaksi normal sepi.
* Ablation: dengan nominal, jam, dan tipe saja AUC-PR GBT hanya 0,335; fitur turunan saldo menaikkannya ke 0,997.
* Catatan: PaySim adalah data sintetis, sehingga skor yang hampir sempurna perlu dibaca dengan hati-hati (lihat bagian Kesimpulan di notebook).

## 1. Dataset

| Item | Keterangan |
|---|---|
| Nama | PaySim: Synthetic Financial Datasets for Fraud Detection |
| Sumber | https://www.kaggle.com/datasets/ealaxi/paysim1 |
| File | `PS_20174392719_1491204439457_log.csv`, disimpan sebagai `data/paysim.csv` |
| Ukuran | 6.362.620 baris × 11 kolom, ±470 MB CSV (±178 MB zip) |
| Periode | 743 step (1 step = 1 jam), ±31 hari simulasi |
| Label | `isFraud` (8.213 fraud = 0,129%) |
| Lisensi | CC BY-SA 4.0 |
| Referensi | Lopez-Rojas, E. A., Elmir, A., & Axelsson, S. (2016). *PaySim: A financial mobile money simulator for fraud detection.* EMSS 2016. |

Data bersifat sintetis dan tidak memuat data pribadi. Dataset tidak diunggah ke repositori (lihat `.gitignore`); notebook mengunduhnya otomatis.

## 2. Struktur folder

```
fraud-detection-paysim-pyspark/
|-- fraud_detection_paysim_pyspark.ipynb   notebook utama (sudah dieksekusi, output tersimpan)
|-- README.md
|-- requirements.txt
|-- data/paysim.csv                        dataset (dibuat otomatis saat notebook dijalankan, tidak ada di repo)
`-- outputs/
    |-- figures/                           grafik PNG g01 sampai g13
    |-- tables/                            tabel CSV 01 sampai 18
    `-- run_log.json                       lingkungan, jumlah data, metrik, waktu, temuan
```

## 3. Cara menjalankan

### A. Google Colab (paling mudah)

1. Buka https://colab.research.google.com, *File > Upload notebook*, pilih `fraud_detection_paysim_pyspark.ipynb`.
2. *Runtime > Run all*. Sel setup memasang PySpark bila belum ada, dan sel akuisisi mengunduh dataset dari Kaggle lewat `kagglehub` ke `/content/data/`.
3. Hasil ada di `/content/outputs/`. Di Colab, data Parquet dan model Spark juga ikut tersimpan.

> Bila `kagglehub` meminta login, unduh manual dari halaman Kaggle di atas, ekstrak, lalu unggah CSV ke `/content/data/paysim.csv`.

### B. Lokal (Windows/macOS/Linux)

Prasyarat: **Python 3.10 sampai 3.12**, **Java 8, 11, atau 17** (`java -version` harus berjalan), RAM minimal 8 GB (disarankan 16 GB).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook fraud_detection_paysim_pyspark.ipynb      # lalu Run All
```

Atau jalankan tanpa membuka Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 fraud_detection_paysim_pyspark.ipynb
```

Catatan:

* Bila RAM < 12 GB, ubah `DRIVER_MEMORY = "4g"` di sel Konfigurasi.
* Di **Windows tanpa `winutils.exe`**, Spark tidak bisa *menulis* Parquet atau menyimpan model. Notebook mendeteksi ini dan melewati langkah tulis secara otomatis; semua komputasi lain tetap berjalan. Untuk mengaktifkannya, pasang winutils yang sesuai dengan Hadoop 3.3 dan set `HADOOP_HOME`.
* Waktu jalan penuh di laptop 12 core / 16 GB RAM sekitar 25–30 menit (sebagian besar untuk pelatihan model dan ablation). Rincian waktu per tahap ada di `outputs/run_log.json`.

## 4. Metodologi singkat

| Tahap | Isi | Alat |
|---|---|---|
| Profiling | jumlah baris, rentang waktu, akun unik, 5V | Spark DataFrame |
| Kualitas data | null, duplikat, nominal ≤ 0, saldo negatif, konsistensi saldo | Spark |
| Cleaning | buang null, duplikat, 16 transaksi bernominal 0 | Spark |
| EDA | per tipe, distribusi nominal, pola jam, lini waktu, pola saldo, modus operandi | Spark SQL + Matplotlib |
| Feature engineering | 13 fitur numerik (log nominal/saldo, error saldo, rasio nominal/saldo, flag kuras saldo, jam siklik) + one-hot tipe | Spark |
| Normalisasi | `StandardScaler` dalam `Pipeline`, fit pada data latih saja | Spark MLlib |
| Split | stratified 70/15/15 (train/validation/test) | Spark |
| Model | Logistic Regression, Random Forest, GBT, Multilayer Perceptron | Spark MLlib |
| Data tidak seimbang | bobot kelas, undersampling (MLP), tuning threshold pada validation | Spark + scikit-learn (kurva) |
| Evaluasi | AUC-PR, AUC-ROC, precision, recall, F1, % nominal fraud tertangkap | Spark MLlib |
| Interpretasi | feature importance, koefisien LR, ablation fitur, analisis kesalahan | Spark MLlib |
| Skalabilitas | waktu agregasi vs jumlah partisi, waktu latih vs ukuran data | Spark |

## 5. Daftar output

| File | Isi |
|---|---|
| `g01_transaksi_dan_fraud_per_tipe.png` | jumlah transaksi dan fraud per tipe |
| `g02_distribusi_nominal.png` | histogram log nominal fraud vs normal |
| `g03_pola_per_jam.png` | volume dan fraud rate per jam |
| `g04_lini_waktu.png` | transaksi dan fraud per step |
| `g05_pola_saldo.png` | pola saldo fraud vs normal |
| `g06_korelasi_fitur.png` | heatmap korelasi fitur |
| `g07_perbandingan_model.png` | AUC-PR, precision, recall, F1 semua model |
| `g08_kurva_pr_roc.png` | kurva precision-recall dan ROC |
| `g09_confusion_matrix.png` | confusion matrix model terbaik vs aturan lama |
| `g10_tradeoff_threshold.png` | precision/recall terhadap threshold |
| `g11_feature_importance.png` | feature importance dan koefisien LR |
| `g12_ablation_fitur.png` | kontribusi kelompok fitur |
| `g13_skalabilitas.png` | eksperimen skalabilitas Spark |
