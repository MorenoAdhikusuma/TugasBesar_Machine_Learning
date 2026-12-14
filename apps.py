import json
import math
from pathlib import Path

import streamlit as st


# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Prediksi Harga Properti Bandung",
    page_icon="🏡",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "knn_model.json"


# =========================================================
# MEMUAT DAN MEMVALIDASI MODEL BoW
# =========================================================
@st.cache_data
def load_model(path: str, modified_at: float):
    with open(path, "r", encoding="utf-8") as file:
        model = json.load(file)

    required_keys = [
        "k",
        "daftar_lokasi",
        "daftar_kota",
        "kosakata_encoding",
        "nilai_min",
        "nilai_max",
        "jumlah_fitur_numerik",
        "X_train",
        "y_train",
        "metrik_test",
    ]

    missing_keys = [key for key in required_keys if key not in model]
    if missing_keys:
        raise ValueError(
            "Format knn_model.json tidak sesuai dengan hasil ekspor notebook BoW. "
            f"Key yang tidak ditemukan: {', '.join(missing_keys)}. "
            "Jalankan ulang notebook Tubes_AI_BoW_fixed.ipynb sampai cell ekspor "
            "terakhir, lalu upload ulang knn_model.json ke GitHub."
        )

    if not model["kosakata_encoding"]:
        raise ValueError("Vocabulary BoW pada model kosong. Jalankan ulang proses training.")

    if len(model["X_train"]) != len(model["y_train"]):
        raise ValueError("Jumlah X_train dan y_train pada model tidak sama.")

    jumlah_fitur_diharapkan = (
        int(model["jumlah_fitur_numerik"]) + len(model["kosakata_encoding"])
    )
    if not model["X_train"] or len(model["X_train"][0]) != jumlah_fitur_diharapkan:
        raise ValueError(
            "Dimensi X_train tidak cocok dengan jumlah fitur numerik + vocabulary BoW. "
            "Pastikan knn_model.json dibuat dari notebook yang sama."
        )

    if len(model["nilai_min"]) < model["jumlah_fitur_numerik"]:
        raise ValueError("nilai_min pada model tidak lengkap.")

    if len(model["nilai_max"]) < model["jumlah_fitur_numerik"]:
        raise ValueError("nilai_max pada model tidak lengkap.")

    return model


def format_rupiah(nilai):
    return f"Rp {nilai:,.0f}".replace(",", ".")


def tokenize(text):
    import re
    return re.findall(r"\w+", str(text).lower())


def jarak_euclidean(data_a, data_b):
    if len(data_a) != len(data_b):
        raise ValueError(
            f"Dimensi fitur input ({len(data_b)}) berbeda dengan data latih ({len(data_a)})."
        )
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(data_a, data_b)))


def prediksi_knn(X_latih, y_latih, data_baru, k):
    if not X_latih:
        raise ValueError("Data latih pada model kosong.")
    if k < 1 or k > len(X_latih):
        raise ValueError("Nilai k tidak valid.")

    jarak_dan_harga = [
        (jarak_euclidean(data_baru, X_latih[i]), float(y_latih[i]))
        for i in range(len(X_latih))
    ]
    jarak_dan_harga.sort(key=lambda item: item[0])

    tetangga = jarak_dan_harga[:k]
    hasil = sum(harga for _, harga in tetangga) / k
    return hasil, tetangga


def prediksi_harga(
    model,
    bedroom,
    bathroom,
    carport,
    land,
    building,
    month,
    location,
    city_regency,
):
    fitur_num = [
        float(bedroom),
        float(bathroom),
        float(carport),
        float(land),
        float(building),
        float(month),
    ]

    # BoW: tokenisasi gabungan Location + City/Regency.
    # Vocabulary wajib berasal dari data training yang disimpan di JSON.
    teks_kategori = " ".join([str(location).strip(), str(city_regency).strip()])
    kosakata = model["kosakata_encoding"]
    fitur_kategori = [
        float(tokenize(teks_kategori).count(kata))
        for kata in kosakata
    ]

    data_encoded = fitur_num + fitur_kategori

    # Min-Max hanya diterapkan pada fitur numerik, sama seperti notebook.
    jumlah_fitur_num = int(model["jumlah_fitur_numerik"])
    nilai_min = model["nilai_min"]
    nilai_max = model["nilai_max"]

    data_normal = []
    for j in range(jumlah_fitur_num):
        rentang = float(nilai_max[j]) - float(nilai_min[j])
        nilai = 0.0 if rentang == 0 else (
            data_encoded[j] - float(nilai_min[j])
        ) / rentang
        data_normal.append(nilai)

    # Fitur BoW tidak dinormalisasi, sesuai proses training notebook.
    data_normal.extend(data_encoded[jumlah_fitur_num:])

    return prediksi_knn(
        model["X_train"],
        model["y_train"],
        data_normal,
        int(model["k"]),
    )


# =========================================================
# TAMPILAN APLIKASI
# =========================================================
st.title("🏡 Prediksi Harga Properti Bandung")
st.write(
    "Aplikasi estimasi harga properti menggunakan algoritma "
    "**K-Nearest Neighbors (KNN) Regression** dengan encoding kategori "
    "**Bag of Words (BoW)**."
)

if not MODEL_PATH.is_file():
    st.error(
        "File `knn_model.json` tidak ditemukan. Jalankan notebook "
        "`Tubes_AI_BoW_fixed.ipynb` sampai cell terakhir, lalu upload "
        "`knn_model.json` ke folder yang sama dengan `apps.py`."
    )
    st.stop()

try:
    model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
except Exception as error:
    st.error(f"Model gagal dimuat: {error}")
    st.stop()

st.caption(
    f"Model: {model.get('nama_model', 'KNN Regression')} | "
    f"Nilai k: {model.get('k', '-')} | "
    f"Vocabulary BoW: {len(model['kosakata_encoding'])} token"
)

metrik = model.get("metrik_test", {})
if metrik:
    st.subheader("Evaluasi Model")
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("MAE", format_rupiah(metrik.get("MAE", 0)))
    col2.metric("RMSE", format_rupiah(metrik.get("RMSE", 0)))

    mse = metrik.get("MSE")
    col3.metric("MSE", f"{mse:,.2f}" if mse is not None else "-")

    r2 = metrik.get("R2")
    col4.metric("R²", f"{r2:.4f}" if r2 is not None else "-")

st.divider()
st.subheader("Masukkan Spesifikasi Properti")

with st.form("form_prediksi"):
    kolom_kiri, kolom_kanan = st.columns(2)

    with kolom_kiri:
        st.markdown("**Spesifikasi Bangunan**")
        bedroom = st.number_input(
            "Jumlah kamar tidur", min_value=0, max_value=50, value=3, step=1
        )
        bathroom = st.number_input(
            "Jumlah kamar mandi", min_value=0, max_value=50, value=2, step=1
        )
        carport = st.number_input(
            "Kapasitas carport", min_value=0, max_value=50, value=1, step=1
        )
        land = st.number_input(
            "Luas tanah (m²)", min_value=1.0, value=100.0, step=5.0
        )
        building = st.number_input(
            "Luas bangunan (m²)", min_value=1.0, value=80.0, step=5.0
        )

    with kolom_kanan:
        st.markdown("**Lokasi Properti**")
        daftar_kota = model["daftar_kota"]
        daftar_lokasi = model["daftar_lokasi"]

        city_regency = st.selectbox("Kota/Kabupaten", daftar_kota)
        location = st.selectbox("Kecamatan/Lokasi", daftar_lokasi)

        month = st.slider(
            "Bulan data/harga (1–12)",
            min_value=1,
            max_value=12,
            value=8,
        )

    submitted = st.form_submit_button(
        "Prediksi Harga Properti",
        type="primary",
        use_container_width=True,
    )

if submitted:
    if not location.strip() or not city_regency.strip():
        st.warning("Lokasi dan kota/kabupaten harus diisi.")
    else:
        try:
            hasil, tetangga = prediksi_harga(
                model=model,
                bedroom=bedroom,
                bathroom=bathroom,
                carport=carport,
                land=land,
                building=building,
                month=month,
                location=location,
                city_regency=city_regency,
            )

            st.success("Prediksi berhasil dilakukan!")
            st.subheader("Estimasi Harga Properti")
            st.markdown(
                f"<h1 style='color:#16803c'>{format_rupiah(hasil)}</h1>",
                unsafe_allow_html=True,
            )
            st.caption(
                "Nilai di atas merupakan estimasi berdasarkan data latih "
                "dan bukan harga jual yang dijamin."
            )

            with st.expander("Lihat data tetangga terdekat (KNN)"):
                st.write(
                    f"Rata-rata harga dari {len(tetangga)} tetangga terdekat:"
                )
                for nomor, (jarak, harga) in enumerate(tetangga, start=1):
                    st.write(
                        f"{nomor}. Jarak: {jarak:.4f} — "
                        f"Harga: {format_rupiah(harga)}"
                    )

        except Exception as error:
            st.error(f"Terjadi kesalahan saat prediksi: {error}")

st.divider()
st.caption(
    "Metode: Classic KNN Regression | Encoding kategori: Bag of Words (BoW) | "
    "Normalisasi fitur numerik: Min-Max"
)
