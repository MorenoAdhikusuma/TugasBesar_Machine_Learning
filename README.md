# Klasifikasi Harga Properti Bandung

Proyek tugas besar AI TK4805 untuk mengklasifikasikan harga properti di Bandung dengan **K-Nearest Neighbors (KNN)** dan pembanding **Gaussian Naive Bayes** murni Python, menggunakan encoding kategori **Bag of Words (BoW)**. Proyek ini tidak memakai scikit-learn atau library classifier siap pakai.

## Dataset dan target

Notebook menggunakan `clean_df.csv` yang tersedia di repository. Kolom `Price` diubah menjadi tiga kelas berdasarkan kuantil sepertiga dan dua pertiga: **Murah**, **Menengah**, dan **Mahal**. Fitur kategori `Location` dan `City/Regency` diubah menjadi BoW; fitur numerik dinormalisasi dengan Min-Max berdasarkan data latih.

## Menjalankan notebook

1. Instal dependensi dengan `pip install -r requirements.txt`.
2. Buka `Tubes_AI_BoW.ipynb` dari folder proyek.
3. Jalankan semua cell dari awal hingga akhir. Notebook membersihkan data, membagi train/validation/test, memilih `k` pada validation, membandingkan KNN dan Gaussian Naive Bayes dengan stratified 5-fold cross-validation, mengevaluasi keduanya pada test set terpisah, lalu mengekspor `knn_model.json` dan grafik `evaluasi_knn.png`.

KNN, Gaussian Naive Bayes, preprocessing, dan metrik klasifikasi diimplementasikan dengan Python. Vocabulary dan normalisasi dipasang ulang hanya pada data training setiap fold. Tabel dan grafik menampilkan akurasi, macro precision, macro recall, macro F1, dan confusion matrix. Sampel 1.000 baris dipilih secara deterministik agar perhitungan tetap praktis; ubah `BATAS_DATA` menjadi `None` untuk memakai seluruh data.

## Menjalankan aplikasi Streamlit

Pastikan `apps.py`, `knn_model.json`, dan `evaluasi_knn.png` berada dalam folder yang sama. Instal dependensi, lalu jalankan:

```bash
pip install -r requirements.txt
streamlit run apps.py
```

Aplikasi menerima spesifikasi properti dan lokasi, mengulang encoding/scaling yang sama dengan notebook, lalu menampilkan perbandingan metrik cross-validation dan test, visualisasi evaluasi, serta prediksi KNN beserta tetangga terdekat.
