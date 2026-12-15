"""Aplikasi web Streamlit Klasifikasi Penyakit Tomat (Daun & Buah) sesuai PRD Tim UI."""

import base64
import hashlib
import importlib
from html import escape
from pathlib import Path

import streamlit as st
from PIL import UnidentifiedImageError

import pipeline

# Pastikan modul helper ikut dimuat ulang saat Streamlit Cloud melakukan hot-reload
if not hasattr(pipeline, "MAX_IMAGE_SIZE_BYTES") or not hasattr(pipeline, "classify_tomato_image"):
    pipeline = importlib.reload(pipeline)

MAX_IMAGE_SIZE_BYTES = pipeline.MAX_IMAGE_SIZE_BYTES
classify_tomato_image = pipeline.classify_tomato_image
load_artifacts = pipeline.load_artifacts
open_rgb_image = pipeline.open_rgb_image

st.set_page_config(
    page_title="Klasifikasi Penyakit Tomat (Daun & Buah)",
    page_icon="🍅",
    layout="wide",
)

LOGO_PATH = Path(__file__).parent / "assets" / "tomato_mascot.png"


@st.cache_resource
def get_model_and_scaler():
    return load_artifacts()


@st.cache_data
def get_logo_data() -> str | None:
    if LOGO_PATH.exists():
        return base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return None


def inject_styles():
    st.markdown(
        """
        <style>
        :root {
            --tomato-ink: #7a1e40;
            --tomato-ink-hover: #5b1530;
            --tomato-text: #3f3036;
            --tomato-muted: #78666e;
            --tomato-pink: #f8eef1;
            --tomato-border: #ecd3dc;
            --tomato-bg: #fcf4f6;
            --tomato-green: #256f4f;
            --tomato-green-bg: #e9f4ee;
            --tomato-red: #b83631;
            --tomato-red-bg: #fcede9;
        }
        .stApp {
            background: var(--tomato-bg);
            color: var(--tomato-text);
            font-family: Inter, ui-sans-serif, system-ui, sans-serif;
        }
        .block-container {
            max-width: 1020px;
            padding: 1.5rem 1.25rem 3rem;
            margin: 0 auto;
        }
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stHeaderActionElements"] {
            display: none !important;
        }
        .hero-header {
            display: flex;
            align-items: center;
            gap: 0.9rem;
            padding: 1.15rem 1.35rem;
            margin-bottom: 1.2rem;
            border: 1px solid var(--tomato-border);
            border-radius: 14px;
            background: #ffffff;
        }
        .hero-header img {
            width: 52px;
            height: 52px;
            border-radius: 12px;
            flex-shrink: 0;
        }
        .hero-title {
            margin: 0;
            color: var(--tomato-ink);
            font-size: clamp(1.25rem, 2.2vw, 1.55rem);
            font-weight: 800;
            letter-spacing: 0.01em;
            line-height: 1.2;
        }
        .hero-subtitle {
            margin: 0.3rem 0 0;
            color: var(--tomato-muted);
            font-size: 0.92rem;
        }
        .st-key-upload-card,
        .st-key-preview-card,
        .st-key-result-card,
        .st-key-result-card-loading {
            border: 1px solid var(--tomato-border) !important;
            border-radius: 14px !important;
            background: #ffffff;
            padding: 1.1rem 1.25rem;
        }
        .st-key-preview-card,
        .st-key-result-card,
        .st-key-result-card-loading {
            min-height: 360px;
        }
        .card-title {
            margin: 0 0 0.75rem;
            color: var(--tomato-ink);
            font-size: 0.92rem;
            font-weight: 800;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }
        div[data-testid="stFileUploader"] section {
            border: 1.5px dashed #dcaabb;
            border-radius: 12px;
            background: var(--tomato-pink);
            padding: 1rem 1.15rem;
        }
        div[data-testid="stFileUploader"] button[data-testid="stBaseButton-secondary"] {
            border: 1px solid var(--tomato-ink) !important;
            border-radius: 8px;
            background: var(--tomato-ink) !important;
            color: #ffffff !important;
            font-weight: 600;
        }
        div[data-testid="stFileUploader"] button[data-testid="stBaseButton-secondary"] p,
        div[data-testid="stFileUploader"] button[data-testid="stBaseButton-secondary"] span {
            color: #ffffff !important;
        }
        .upload-hint {
            margin: 0.45rem 0 0;
            color: var(--tomato-muted);
            font-size: 0.8rem;
        }
        .empty-box {
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            min-height: 255px;
            padding: 1.25rem;
            border: 1px dashed var(--tomato-border);
            border-radius: 10px;
            background: var(--tomato-pink);
            color: var(--tomato-muted);
            font-size: 0.88rem;
            line-height: 1.5;
        }
        .st-key-preview-card [data-testid="stImage"] img {
            max-height: 265px;
            object-fit: contain;
            border-radius: 10px;
            background: #faf6f7;
        }
        .result-field {
            margin: 0 0 0.9rem;
        }
        .result-label {
            display: block;
            margin-bottom: 0.2rem;
            color: var(--tomato-muted);
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .result-condition {
            margin: 0;
            color: var(--tomato-ink);
            font-size: 1.32rem;
            font-weight: 800;
            line-height: 1.3;
        }
        .result-confidence {
            margin: 0;
            color: var(--tomato-text);
            font-size: 1.5rem;
            font-weight: 800;
            line-height: 1.2;
        }
        .status-pill {
            display: inline-block;
            margin-top: 0.8rem;
            padding: 0.35rem 0.75rem;
            border-radius: 99px;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .status-healthy {
            background: var(--tomato-green-bg);
            color: var(--tomato-green);
        }
        .status-sick {
            background: var(--tomato-red-bg);
            color: var(--tomato-red);
        }
        .st-key-detect-btn button[kind="primary"] {
            min-height: 48px;
            border: 1px solid var(--tomato-ink) !important;
            border-radius: 10px !important;
            background: var(--tomato-ink) !important;
            color: #ffffff !important;
            font-size: 1rem !important;
            font-weight: 700 !important;
        }
        .st-key-detect-btn button[kind="primary"]:hover:not(:disabled) {
            background: var(--tomato-ink-hover) !important;
            border-color: var(--tomato-ink-hover) !important;
        }
        .st-key-detect-btn button[kind="primary"]:disabled {
            background: #d9c3cb !important;
            border-color: #d9c3cb !important;
            color: #ffffff !important;
            opacity: 0.85;
        }
        .st-key-detect-btn button p,
        .st-key-detect-btn button span {
            color: #ffffff !important;
        }
        div[data-testid="stProgress"] > div > div > div {
            background-color: var(--tomato-ink) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header():
    logo_data = get_logo_data()
    logo_html = (
        f'<img src="data:image/png;base64,{logo_data}" alt="Logo Dokter Tomat">'
        if logo_data
        else ""
    )
    st.markdown(
        f"""
        <div class="hero-header">
            {logo_html}
            <div>
                <h1 class="hero-title">KLASIFIKASI PENYAKIT TOMAT (DAUN &amp; BUAH)</h1>
                <p class="hero-subtitle">Unggah foto daun atau buah tomat untuk mendeteksi kondisi.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_content(result: dict | None, has_valid_image: bool):
    """Menampilkan isi kotak HASIL KLASIFIKASI (Kondisi, Keyakinan %, Progress Bar)."""
    st.markdown('<div class="card-title">HASIL KLASIFIKASI</div>', unsafe_allow_html=True)

    if result is None:
        msg = (
            'Foto siap dianalisis. Tekan tombol <strong>"Deteksi Penyakit"</strong> di bawah untuk melihat hasil.'
            if has_valid_image
            else "Belum ada hasil. Unggah foto daun atau buah tomat terlebih dahulu."
        )
        st.markdown(f'<div class="empty-box">{msg}</div>', unsafe_allow_html=True)
        return

    if not result.get("ok"):
        st.error(
            result.get(
                "error",
                "Gambar gagal diproses atau tidak dikenali. Silakan unggah ulang foto yang lebih jelas.",
            )
        )
        return

    condition_name = str(result["condition_name"])
    confidence = float(result["confidence"])
    progress_ratio = max(0.0, min(1.0, confidence / 100.0))
    status = str(result.get("status", ""))
    status_cls = "status-healthy" if status == "Sehat" else "status-sick"
    organ = str(result.get("organ", ""))

    st.markdown(
        f"""
        <div class="result-field">
            <span class="result-label">Kondisi</span>
            <p class="result-condition">{escape(condition_name)}</p>
        </div>
        <div class="result-field">
            <span class="result-label">Keyakinan</span>
            <p class="result-confidence">{confidence:.1f}%</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(progress_ratio)

    if status and organ:
        st.markdown(
            f'<span class="status-pill {status_cls}">Organ: {escape(organ)} · Status: {escape(status)}</span>',
            unsafe_allow_html=True,
        )


def main():
    inject_styles()
    render_header()
    model, scaler = get_model_and_scaler()

    # 1. Kotak Unggah Foto (JPG / JPEG / PNG, maks 5 MB)
    with st.container(border=True, key="upload-card"):
        st.markdown('<div class="card-title">UNGGAH FOTO TOMAT</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Unggah foto daun atau buah tomat (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            max_upload_size=5,
            label_visibility="collapsed",
        )
        st.markdown(
            '<p class="upload-hint">Format yang didukung: JPG, JPEG, atau PNG · Ukuran maksimal 5 MB.</p>',
            unsafe_allow_html=True,
        )

    # Validasi file unggahan & sinkronisasi state hasil terhadap gambar aktif
    image_bytes = None
    preview_image = None
    upload_error = None
    current_digest = None

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        current_digest = hashlib.sha256(image_bytes).hexdigest()

        if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
            upload_error = (
                "Ukuran foto melebihi batas maksimal 5 MB. "
                "Silakan unggah ulang foto dengan ukuran lebih kecil."
            )
        else:
            try:
                preview_image = open_rgb_image(image_bytes)
            except (UnidentifiedImageError, OSError, ValueError):
                upload_error = (
                    "Foto tidak dapat dibaca. Pastikan file berformat JPG, JPEG, atau PNG yang tidak rusak."
                )

    # Reset hasil lama jika foto dihapus atau diganti
    if st.session_state.get("classification_digest") != current_digest:
        st.session_state["classification_result"] = None
        st.session_state["classification_digest"] = current_digest

    has_valid_image = preview_image is not None and upload_error is None

    if upload_error:
        st.error(upload_error)

    # 2. Area 2 Kolom: Pratinjau Foto (Kiri) & Hasil Klasifikasi (Kanan)
    col_preview, col_result = st.columns(2, gap="medium")

    with col_preview:
        with st.container(border=True, key="preview-card"):
            st.markdown('<div class="card-title">PRATINJAU FOTO</div>', unsafe_allow_html=True)
            if preview_image is not None:
                st.image(
                    preview_image,
                    caption=f"{uploaded_file.name} ({preview_image.width} × {preview_image.height} px)",
                    width="stretch",
                )
            else:
                st.markdown(
                    '<div class="empty-box">Pratinjau foto daun atau buah tomat yang diunggah akan tampil di sini.</div>',
                    unsafe_allow_html=True,
                )

    with col_result:
        result_slot = st.empty()

    # 3. Tombol Utama "Deteksi Penyakit" (aktif hanya setelah foto valid diunggah)
    st.write("")
    detect_clicked = st.button(
        "Deteksi Penyakit",
        key="detect-btn",
        type="primary",
        width="stretch",
        disabled=not has_valid_image,
    )

    # 4. Indikator Loading & Pemanggilan Backend dengan parameter `image`
    if detect_clicked and has_valid_image:
        with result_slot.container(border=True, key="result-card-loading"):
            st.markdown('<div class="card-title">HASIL KLASIFIKASI</div>', unsafe_allow_html=True)
            with st.spinner("Sedang menganalisis gambar..."):
                result = classify_tomato_image(
                    image=image_bytes,
                    model=model,
                    scaler=scaler,
                )
                st.session_state["classification_result"] = result
                st.session_state["classification_digest"] = current_digest

    # Render kotak hasil klasifikasi akhir ke kolom kanan
    with result_slot.container(border=True, key="result-card"):
        render_result_content(
            result=st.session_state.get("classification_result"),
            has_valid_image=has_valid_image,
        )


if __name__ == "__main__":
    main()
