import json
import math
import re
from collections import Counter
from pathlib import Path

import streamlit as st


st.set_page_config(
    page_title="Klasifikasi Harga Properti Bandung",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "knn_model.json"
EVALUATION_PLOT_PATH = BASE_DIR / "evaluasi_knn.png"


@st.cache_data
def load_model(path: str, modified_at: float):
    with open(path, "r", encoding="utf-8") as file:
        model = json.load(file)

    required_keys = [
        "nama_model",
        "k",
        "label_kelas",
        "batas_harga",
        "daftar_lokasi",
        "daftar_kota",
        "kosakata_encoding",
        "nilai_min",
        "nilai_max",
        "fitur_numerik",
        "X_train",
        "y_train",
        "harga_train",
        "metrik_test",
    ]
    missing_keys = [key for key in required_keys if key not in model]
    if missing_keys:
        raise ValueError(
            "Format model tidak sesuai. Jalankan semua cell pada "
            "`Tubes_AI_BoW.ipynb` dan gunakan `knn_model.json` hasil ekspor. "
            f"Key yang tidak ditemukan: {', '.join(missing_keys)}."
        )

    feature_count = len(model["fitur_numerik"]) + len(model["kosakata_encoding"])
    if not model["X_train"] or len(model["X_train"][0]) != feature_count:
        raise ValueError("Dimensi vektor training tidak cocok dengan fitur model.")
    if not (
        len(model["X_train"])
        == len(model["y_train"])
        == len(model["harga_train"])
    ):
        raise ValueError("Jumlah vektor training, label, dan harga tidak sama.")
    if not 1 <= int(model["k"]) <= len(model["X_train"]):
        raise ValueError("Nilai k pada model tidak valid.")

    return model


def tokenize(text):
    return re.findall(r"\w+", str(text).lower())


def encode_input(model, numeric_values, location, city):
    token_counts = Counter(tokenize(f"{location} {city}"))
    encoded = [float(value) for value in numeric_values]
    encoded.extend(float(token_counts[token]) for token in model["kosakata_encoding"])

    numeric_count = len(model["fitur_numerik"])
    normalized = []
    for index, value in enumerate(encoded[:numeric_count]):
        minimum = float(model["nilai_min"][index])
        maximum = float(model["nilai_max"][index])
        span = maximum - minimum
        normalized.append(0.0 if span == 0 else (value - minimum) / span)
    normalized.extend(encoded[numeric_count:])
    return normalized


def euclidean_distance(vector_a, vector_b):
    if len(vector_a) != len(vector_b):
        raise ValueError("Dimensi fitur input tidak cocok dengan data training.")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vector_a, vector_b)))


def predict_knn(model, input_vector):
    neighbors = [
        (
            euclidean_distance(input_vector, model["X_train"][index]),
            model["y_train"][index],
            float(model["harga_train"][index]),
        )
        for index in range(len(model["X_train"]))
    ]
    neighbors.sort(key=lambda item: item[0])
    nearest = neighbors[: int(model["k"])]
    class_order = {label: index for index, label in enumerate(model["label_kelas"])}
    votes = Counter(label for _, label, _ in nearest)
    predicted = min(
        votes,
        key=lambda label: (
            -votes[label],
            min(distance for distance, neighbor_label, _ in nearest if neighbor_label == label),
            class_order[label],
        ),
    )
    return predicted, nearest


def format_rupiah(value):
    return f"Rp {value:,.0f}".replace(",", ".")


st.title("Klasifikasi Harga Properti Bandung")
st.write(
    "Klasifikasi kelas harga properti menggunakan **K-Nearest Neighbors (KNN)** "
    "murni Python dan encoding kategori **Bag of Words (BoW)**."
)

if not MODEL_PATH.is_file():
    st.error("File `knn_model.json` tidak ditemukan di folder aplikasi.")
    st.stop()

try:
    model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
except Exception as error:
    st.error(f"Model gagal dimuat: {error}")
    st.stop()

low_threshold, high_threshold = model["batas_harga"]
st.caption(
    f"{model['nama_model']} | k = {model['k']} | "
    f"Batas kelas: Murah ≤ {format_rupiah(low_threshold)}, "
    f"Menengah ≤ {format_rupiah(high_threshold)}, selebihnya Mahal"
)

metrics = model.get("metrik_test", {})
if metrics:
    metric_columns = st.columns(4)
    metric_cards = [
        ("Accuracy", metrics["accuracy"]),
        ("Precision (macro)", metrics["precision_macro"]),
        ("Recall (macro)", metrics["recall_macro"]),
        ("F1-Score (macro)", metrics["f1_macro"]),
    ]
    for column, (label, value) in zip(metric_columns, metric_cards):
        column.metric(label, f"{value:.4f}")

    st.subheader("Perbandingan Cross-Validation")
    cv_results = model.get("perbandingan_cv", {})
    if cv_results:
        cv_rows = []
        metric_names = {
            "accuracy": "Akurasi",
            "precision_macro": "Precision macro",
            "recall_macro": "Recall macro",
            "f1_macro": "F1 macro",
        }
        for model_name, scores in cv_results.items():
            row = {"Model": model_name}
            for key, label in metric_names.items():
                row[label] = f"{scores[key]['mean']:.3f} ± {scores[key]['std']:.3f}"
            cv_rows.append(row)
        st.dataframe(cv_rows, hide_index=True, use_container_width=True)
    else:
        st.info("Hasil cross-validation belum tersedia. Jalankan semua cell notebook untuk memperbarui knn_model.json.")

    test_results = model.get("metrik_test_model", {"KNN": metrics})
    st.subheader("Perbandingan pada Data Test")
    test_rows = [
        {
            "Model": name,
            "Akurasi": scores["accuracy"],
            "Precision macro": scores["precision_macro"],
            "Recall macro": scores["recall_macro"],
            "F1 macro": scores["f1_macro"],
        }
        for name, scores in test_results.items()
    ]
    st.dataframe(
        test_rows,
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(format="%.4f")
            for column in ["Akurasi", "Precision macro", "Recall macro", "F1 macro"]
        },
        use_container_width=True,
    )

    st.markdown("**Metrik per kelas pada data test**")
    metric_rows = []
    for model_name, model_metrics in test_results.items():
        for index, (label, scores) in enumerate(model_metrics["per_kelas"].items()):
            metric_rows.append(
                {
                    "Model": model_name,
                    "Kelas": label,
                    "Support": sum(model_metrics["confusion_matrix"][index]),
                    "Precision": scores["precision"],
                    "Recall": scores["recall"],
                    "F1-score": scores["f1"],
                }
            )
    st.dataframe(
        metric_rows,
        hide_index=True,
        column_config={
            "Precision": st.column_config.NumberColumn(format="%.4f"),
            "Recall": st.column_config.NumberColumn(format="%.4f"),
            "F1-score": st.column_config.NumberColumn(format="%.4f"),
        },
        use_container_width=True,
    )

    if EVALUATION_PLOT_PATH.is_file():
        st.image(str(EVALUATION_PLOT_PATH), caption="Cross-validation dan confusion matrix data test")
    else:
        st.warning("Gambar evaluasi belum tersedia. Jalankan semua cell notebook untuk membuat evaluasi_knn.png.")

    st.caption("Cross-validation menggunakan fold stratified dengan preprocessing yang dipasang ulang di setiap fold. Skor test berasal dari holdout terpisah.")

st.divider()
st.subheader("Masukkan Spesifikasi Properti")
with st.form("form_klasifikasi"):
    left, right = st.columns(2)
    with left:
        st.markdown("**Spesifikasi Bangunan**")
        bedroom = st.number_input("Jumlah kamar tidur", min_value=0, max_value=50, value=3, step=1)
        bathroom = st.number_input("Jumlah kamar mandi", min_value=0, max_value=50, value=2, step=1)
        carport = st.number_input("Kapasitas carport", min_value=0, max_value=50, value=1, step=1)
        land = st.number_input("Luas tanah (m²)", min_value=1.0, value=100.0, step=5.0)
        building = st.number_input("Luas bangunan (m²)", min_value=1.0, value=80.0, step=5.0)
    with right:
        st.markdown("**Lokasi Properti**")
        city = st.selectbox("Kota/Kabupaten", model["daftar_kota"])
        location = st.selectbox("Kecamatan/Lokasi", model["daftar_lokasi"])
        month = st.slider("Bulan data/harga (1–12)", min_value=1, max_value=12, value=8)
    submitted = st.form_submit_button("Klasifikasikan Harga", type="primary", use_container_width=True)

if submitted:
    numeric_values = [bedroom, bathroom, carport, land, building, month]
    input_vector = encode_input(model, numeric_values, location, city)
    predicted_label, neighbors = predict_knn(model, input_vector)
    st.success("Klasifikasi berhasil dilakukan.")
    st.subheader("Kelas Harga")
    st.markdown(f"## {predicted_label}")
    st.caption(
        f"Kelas dibuat dari kuantil harga data training: Murah ≤ "
        f"{format_rupiah(low_threshold)}, Menengah ≤ "
        f"{format_rupiah(high_threshold)}, dan Mahal di atas batas tersebut."
    )
    with st.expander("Lihat tetangga terdekat KNN"):
        for rank, (distance, label, price) in enumerate(neighbors, start=1):
            st.write(
                f"{rank}. {label} — jarak {distance:.4f} — "
                f"harga data: {format_rupiah(price)}"
            )

st.divider()
st.caption("Metode: KNN klasifikasi murni Python | Encoding kategori: Bag of Words")
