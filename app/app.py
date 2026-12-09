"""Aplikasi web Streamlit sederhana untuk testing klasifikasi penyakit tomat (DokterTomat)."""

import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.model_selection import train_test_split

from pipeline import (
    CLASS_METADATA,
    FEATURE_NAMES,
    OUTPUTS_DIR,
    extract_features_from_rgb,
    load_artifacts,
    predict_from_features,
    prepare_rgb_image,
)

st.set_page_config(
    page_title="DokterTomat — Testing Klasifikasi Tomat",
    page_icon="🍅",
    layout="wide",
)


@st.cache_resource
def get_model_and_scaler():
    return load_artifacts()


@st.cache_data
def get_test_split_df():
    """Memuat data uji 20% (696 baris) secara deterministik untuk pengujian cepat."""
    csv_path = OUTPUTS_DIR / "tomato_features.csv"
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    df_clean = df.drop_duplicates(subset=FEATURE_NAMES).reset_index(drop=True)
    _, test_idx = train_test_split(
        df_clean.index,
        test_size=0.20,
        random_state=42,
        stratify=df_clean["y"],
    )
    return df_clean.loc[test_idx].reset_index(drop=True)


def render_prediction_result(pred_id: int, meta: dict, confidence: float, proba_df: pd.DataFrame):
    """Menampilkan ringkasan prediksi dan grafik probabilitas 7 kelas."""
    st.subheader("Hasil Prediksi")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Kelas Prediksi", meta["name"])
    col2.metric("Confidence", f"{confidence:.2f}%")
    col3.metric("Organ", meta["organ"])
    col4.metric("Status", meta["status"])

    if meta["status"] == "Sehat":
        st.success(f"Terdeteksi **{meta['display']}** (Kondisi Sehat, y={pred_id}).")
    else:
        st.warning(f"Terdeteksi **{meta['display']}** (Kondisi Berpenyakit, y={pred_id}).")

    st.markdown("**Distribusi Probabilitas 7 Kelas:**")
    chart_df = proba_df.set_index("Kelas")[["Probabilitas (%)"]]
    st.bar_chart(chart_df)
    st.dataframe(proba_df, use_container_width=True, hide_index=True)


def main():
    st.title("🍅 DokterTomat — Testing Model Klasifikasi Penyakit Tomat")
    st.caption(
        "Model: Random Forest (`best_model.pkl`) + StandardScaler (`scaler.pkl`) | "
        "7 Kelas (5 Daun, 2 Buah) | Akurasi Data Uji: 97.13%"
    )

    model, scaler = get_model_and_scaler()

    tab_upload, tab_testset = st.tabs(["📷 Uji Upload Gambar", "🧪 Uji Cepat dari Test Set (696 Sampel)"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Unggah foto daun atau buah tomat (PNG / JPG / JPEG)",
            type=["png", "jpg", "jpeg"],
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            img_raw, img_256 = prepare_rgb_image(image, target_size=(256, 256))
            features, seg_rgb, mask = extract_features_from_rgb(img_256)
            obj_ratio = float((mask > 0).sum() / mask.size * 100.0)

            c1, c2 = st.columns(2)
            with c1:
                st.image(img_raw, caption=f"Gambar Asli ({img_raw.shape[1]}x{img_raw.shape[0]} px)", use_container_width=True)
            with c2:
                st.image(
                    seg_rgb,
                    caption=f"Hasil Segmentasi CIELAB+Otsu (256x256 px, Luas Objek: {obj_ratio:.1f}%)",
                    use_container_width=True,
                )

            if obj_ratio < 1.0:
                st.error("Objek daun/buah tidak terdeteksi dengan jelas pada segmentasi. Gunakan foto dengan latar polos/kontras.")
            else:
                pred_id, meta, confidence, proba_df = predict_from_features(features, model, scaler)
                render_prediction_result(pred_id, meta, confidence, proba_df)

                with st.expander("Lihat 35 Fitur Ekstraksi (Raw)"):
                    feat_df = pd.DataFrame(
                        [{"Fitur": k, "Nilai": v} for k, v in features.items()]
                    )
                    st.dataframe(feat_df, use_container_width=True, hide_index=True)
        else:
            st.info("Silakan unggah gambar daun atau buah tomat untuk mulai pengujian.")

    with tab_testset:
        test_df = get_test_split_df()
        if test_df is None:
            st.warning("File `outputs/tomato_features.csv` tidak ditemukan.")
        else:
            st.write(f"Tersedia **{len(test_df)} sampel data uji** (20% stratified test split) dari `tomato_features.csv`.")

            col_a, col_b = st.columns([2, 1])
            with col_a:
                idx = st.number_input(
                    "Pilih indeks sampel data uji (0 - 695)",
                    min_value=0,
                    max_value=len(test_df) - 1,
                    value=0,
                    step=1,
                )
            with col_b:
                st.write("")
                st.write("")
                if st.button("Acak Indeks", use_container_width=True):
                    idx = int(test_df.sample(1).index[0])
                    st.info(f"Sampel acak terpilih: indeks #{idx}")

            row = test_df.iloc[int(idx)]
            actual_y = int(row["y"])
            actual_meta = CLASS_METADATA[actual_y]
            feats = {f: float(row[f]) for f in FEATURE_NAMES}

            pred_id, meta, confidence, proba_df = predict_from_features(feats, model, scaler)

            st.write(
                f"**File:** `{row['filename']}` | "
                f"**Label Aktual:** `{actual_meta['name']}` (y={actual_y})"
            )
            if pred_id == actual_y:
                st.success(f"Prediksi COCOK dengan label aktual (`{meta['name']}`, Confidence {confidence:.2f}%).")
            else:
                st.error(f"Prediksi BERBEDA: Aktual `{actual_meta['name']}` vs Prediksi `{meta['name']}` ({confidence:.2f}%).")

            render_prediction_result(pred_id, meta, confidence, proba_df)


if __name__ == "__main__":
    main()
