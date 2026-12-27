# Klasifikasi Harga Properti Bandung

Proyek tugas besar AI TK4805 untuk mengklasifikasikan harga properti di Bandung dengan **K-Nearest Neighbors (KNN) klasifikasi murni Python** dan encoding kategori **Bag of Words (BoW)**. Proyek ini tidak memakai scikit-learn atau library KNN siap pakai.

## Dataset dan target

Notebook menggunakan `clean_df.csv` yang tersedia di repository. Kolom `Price` diubah menjadi tiga kelas berdasarkan kuantil sepertiga dan dua pertiga: **Murah**, **Menengah**, dan **Mahal**. Fitur kategori `Location` dan `City/Regency` diubah menjadi BoW; fitur numerik dinormalisasi dengan Min-Max berdasarkan data latih.

## Menjalankan notebook

1. Instal dependensi dengan `pip install -r requirements.txt`.
2. Buka `Tubes_AI_BoW.ipynb` dari folder proyek.
3. Jalankan semua cell dari awal hingga akhir. Notebook membersihkan data, membagi train/validation/test, memilih `k` hanya dari validation, mengevaluasi test set, menampilkan visualisasi, mengekspor `knn_model.json`, dan menyimpan grafik evaluasi `evaluasi_knn.png`.

KNN, jarak Euclidean, voting mayoritas, pemilihan `k`, dan metrik klasifikasi diimplementasikan explicit dengan Python. Sampel 1.000 baris dipilih secara deterministik agar perhitungan brute-force dan validasi notebook tetap praktis; ubah `BATAS_DATA` di notebook menjadi `None` untuk memakai seluruh data.

## Menjalankan aplikasi Streamlit

Pastikan `apps.py`, `knn_model.json`, dan `evaluasi_knn.png` berada dalam folder yang sama. Instal dependensi, lalu jalankan:

```bash
pip install -r requirements.txt
streamlit run apps.py
```

Aplikasi menerima spesifikasi properti dan lokasi, mengulang encoding/scaling yang sama dengan notebook, lalu menampilkan kelas harga hasil KNN, metrik test per kelas, visualisasi evaluasi, dan tetangga terdekat.
