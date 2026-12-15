"""Aplikasi web Streamlit Klasifikasi Penyakit Tomat (Daun & Buah) — Fokus Core Feature."""

import base64
import hashlib
import importlib
from html import escape
from pathlib import Path

import streamlit as st
from PIL import UnidentifiedImageError

import pipeline

# Pastikan modul helper ikut dimuat ulang saat Streamlit Cloud melakukan hot-reload
if getattr(pipeline, "PIPELINE_VERSION", None) != "2.1":
    pipeline = importlib.reload(pipeline)

MAX_IMAGE_SIZE_BYTES = pipeline.MAX_IMAGE_SIZE_BYTES
classify_tomato_image = pipeline.classify_tomato_image
load_artifacts = pipeline.load_artifacts
open_rgb_image = pipeline.open_rgb_image

st.set_page_config(
    page_title="DokterTomat — Klasifikasi Penyakit Tomat (Daun & Buah)",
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


def reset_app_state():
    """Mengosongkan unggahan foto dan hasil klasifikasi."""
    st.session_state["classification_result"] = None
    st.session_state["classification_digest"] = None
    st.session_state["uploader_version"] = st.session_state.get("uploader_version", 0) + 1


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
            --tomato-amber: #9a5b13;
            --tomato-amber-bg: #fef4e5;
            --tomato-red: #b83631;
            --tomato-red-bg: #fcede9;
        }
        .stApp {
            background: var(--tomato-bg);
            color: var(--tomato-text);
            font-family: Inter, ui-sans-serif, system-ui, sans-serif;
        }
        .block-container {
            max-width: 1040px;
            padding: 1.4rem 1.25rem 2.5rem;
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
            padding: 1.1rem 1.35rem;
            margin-bottom: 1.1rem;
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
            font-size: clamp(1.2rem, 2.2vw, 1.52rem);
            font-weight: 800;
            letter-spacing: 0.01em;
            line-height: 1.2;
        }
        .hero-subtitle {
            margin: 0.28rem 0 0;
            color: var(--tomato-muted);
            font-size: 0.9rem;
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
            min-height: 410px;
        }
        .card-title {
            margin: 0 0 0.75rem;
            color: var(--tomato-ink);
            font-size: 0.88rem;
            font-weight: 800;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }
        div[data-testid="stFileUploader"] section {
            border: 1.5px dashed #dcaabb;
            border-radius: 12px;
            background: var(--tomato-pink);
            padding: 0.95rem 1.15rem;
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
        .upload-tips-bar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem 1rem;
            margin-top: 0.55rem;
            padding-top: 0.5rem;
            border-top: 1px solid #f3e4e9;
            color: var(--tomato-muted);
            font-size: 0.78rem;
            line-height: 1.45;
        }
        .upload-tips-bar strong {
            color: var(--tomato-ink);
        }
        .empty-box {
            display: flex;
            align-items: center;
            justify-content: center;
            text-align: center;
            min-height: 300px;
            padding: 1.25rem;
            border: 1px dashed var(--tomato-border);
            border-radius: 10px;
            background: var(--tomato-pink);
            color: var(--tomato-muted);
            font-size: 0.88rem;
            line-height: 1.55;
        }
        .st-key-preview-card [data-testid="stImage"] img {
            max-height: 310px;
            object-fit: contain;
            border-radius: 10px;
            background: #faf6f7;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.25rem 0 0.85rem;
        }
        .pill {
            display: inline-block;
            padding: 0.28rem 0.68rem;
            border-radius: 99px;
            font-size: 0.74rem;
            font-weight: 700;
        }
        .pill-neutral {
            background: var(--tomato-pink);
            color: var(--tomato-ink);
        }
        .pill-healthy {
            background: var(--tomato-green-bg);
            color: var(--tomato-green);
        }
        .pill-sick {
            background: var(--tomato-red-bg);
            color: var(--tomato-red);
        }
        .pill-conf-high {
            background: var(--tomato-green-bg);
            color: var(--tomato-green);
        }
        .pill-conf-medium {
            background: var(--tomato-amber-bg);
            color: var(--tomato-amber);
        }
        .pill-conf-low {
            background: var(--tomato-red-bg);
            color: var(--tomato-red);
        }
        .result-label {
            display: block;
            margin-bottom: 0.15rem;
            color: var(--tomato-muted);
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .result-condition {
            margin: 0 0 0.35rem;
            color: var(--tomato-ink);
            font-size: 1.28rem;
            font-weight: 800;
            line-height: 1.28;
        }
        .conf-header {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 0.5rem;
            margin-top: 0.15rem;
        }
        .result-confidence {
            margin: 0;
            color: var(--tomato-text);
            font-size: 1.45rem;
            font-weight: 800;
            line-height: 1.2;
        }
        .conf-note {
            margin: 0.3rem 0 0.85rem;
            color: var(--tomato-muted);
            font-size: 0.78rem;
            line-height: 1.45;
        }
        .guidance-box {
            padding: 0.78rem 0.9rem;
            margin: 0.7rem 0 0.9rem;
            border: 1px solid var(--tomato-border);
            border-radius: 10px;
            background: #fdf9fa;
            font-size: 0.81rem;
            line-height: 1.5;
            color: var(--tomato-text);
        }
        .guidance-box p {
            margin: 0;
        }
        .guidance-box p + p {
            margin-top: 0.45rem;
        }
        .guidance-box strong {
            color: var(--tomato-ink);
        }
        .top3-section {
            margin-top: 0.85rem;
            padding-top: 0.75rem;
            border-top: 1px solid #f2e3e8;
        }
        .top3-title {
            margin: 0 0 0.45rem;
            color: var(--tomato-muted);
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .top3-row {
            margin-bottom: 0.45rem;
        }
        .top3-meta {
            display: flex;
            justify-content: space-between;
            gap: 0.6rem;
            font-size: 0.78rem;
            color: var(--tomato-text);
            margin-bottom: 0.2rem;
        }
        .top3-meta strong {
            color: var(--tomato-ink);
        }
        .top3-track {
            height: 6px;
            border-radius: 99px;
            background: var(--tomato-pink);
            overflow: hidden;
        }
        .top3-fill {
            height: 100%;
            border-radius: 99px;
            background: var(--tomato-ink);
        }
        .top3-fill-muted {
            background: #c59aa9;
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
        .st-key-reset-btn button[kind="secondary"] {
            min-height: 48px;
            border: 1px solid var(--tomato-border) !important;
            border-radius: 10px !important;
            background: #ffffff !important;
            color: var(--tomato-ink) !important;
            font-size: 0.92rem !important;
            font-weight: 700 !important;
        }
        .st-key-reset-btn button[kind="secondary"]:hover:not(:disabled) {
            background: var(--tomato-pink) !important;
            border-color: #dcaabb !important;
        }
        .st-key-reset-btn button[kind="secondary"]:disabled {
            color: #b7a6ad !important;
            opacity: 0.7;
        }
        div[data-testid="stProgress"] > div > div > div {
            background-color: var(--tomato-ink) !important;
        }
        [data-testid="stExpander"] {
            margin-top: 0.9rem;
            border: 1px solid var(--tomato-border) !important;
            border-radius: 12px !important;
            background: #ffffff !important;
        }
        .disclaimer-footer {
            margin-top: 1.35rem;
            padding-top: 0.8rem;
            border-top: 1px solid var(--tomato-border);
            color: var(--tomato-muted);
            font-size: 0.76rem;
            text-align: center;
            line-height: 1.45;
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
    """Menampilkan isi kotak HASIL KLASIFIKASI (Kondisi, Keyakinan, Saran, Top-3)."""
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
    organ = str(result.get("organ", ""))
    status_cls = "pill-healthy" if status == "Sehat" else "pill-sick"

    conf_info = result.get("confidence_level", {})
    conf_level = str(conf_info.get("level", ""))
    conf_tone = str(conf_info.get("tone", "medium"))
    conf_note = str(conf_info.get("note", ""))
    conf_pill_cls = f"pill-conf-{conf_tone}"

    description = str(result.get("description", ""))
    recommendation = str(result.get("recommendation", ""))
    top3 = result.get("top3", [])

    # 1. Nama kondisi & badge Organ/Status
    st.markdown(
        f"""
        <span class="result-label">Kondisi Terdeteksi</span>
        <p class="result-condition">{escape(condition_name)}</p>
        <div class="badge-row">
            <span class="pill pill-neutral">Organ: {escape(organ)}</span>
            <span class="pill {status_cls}">Status: {escape(status)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Persentase Keyakinan + Tingkat Keyakinan + Progress Bar
    st.markdown(
        f"""
        <span class="result-label">Keyakinan</span>
        <div class="conf-header">
            <p class="result-confidence">{confidence:.1f}%</p>
            <span class="pill {conf_pill_cls}">Keyakinan {escape(conf_level)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(progress_ratio)
    if conf_note:
        st.markdown(f'<p class="conf-note">{escape(conf_note)}</p>', unsafe_allow_html=True)

    # 3. Ringkasan Gejala & Saran Penanganan Awal
    if description or recommendation:
        st.markdown(
            f"""
            <div class="guidance-box">
                <p><strong>Ringkasan:</strong> {escape(description)}</p>
                <p><strong>Saran Awal:</strong> {escape(recommendation)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 4. Top-3 Kemungkinan Teratas (Ringkas)
    if top3:
        rows_html = []
        for idx, item in enumerate(top3):
            prob = max(0.0, min(100.0, float(item["probability"])))
            fill_cls = "top3-fill" if idx == 0 else "top3-fill top3-fill-muted"
            label_text = escape(str(item["condition_name"]))
            prob_text = f"{prob:.1f}%"
            name_html = f"<strong>{idx + 1}. {label_text}</strong>" if idx == 0 else f"{idx + 1}. {label_text}"
            rows_html.append(
                f'<div class="top3-row">'
                f'<div class="top3-meta"><span>{name_html}</span><span><strong>{prob_text}</strong></span></div>'
                f'<div class="top3-track"><div class="{fill_cls}" style="width:{prob:.2f}%"></div></div>'
                f"</div>"
            )
        st.markdown(
            '<div class="top3-section">'
            '<p class="top3-title">3 Kemungkinan Teratas</p>'
            f'{"".join(rows_html)}'
            "</div>",
            unsafe_allow_html=True,
        )


def render_segmentation_expander(result: dict | None):
    """Expander opsional untuk melihat area objek hasil segmentasi CIELAB+Otsu."""
    if not result or not result.get("ok") or result.get("segmented_rgb") is None:
        return

    obj_ratio = float(result.get("object_ratio", 0.0))
    with st.expander("Lihat area objek yang dianalisis (Hasil Segmentasi)", expanded=False):
        st.caption(
            f"Sistem memisahkan objek daun/buah dari latar belakang sebelum klasifikasi "
            f"(luas area objek terdeteksi: {obj_ratio:.1f}% dari citra 256×256 px)."
        )
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            if result.get("image_256") is not None:
                st.image(result["image_256"], caption="Citra Input (256 × 256 px)", width="stretch")
        with c2:
            st.image(result["segmented_rgb"], caption="Area Objek Tersegmentasi", width="stretch")


def main():
    st.session_state.setdefault("uploader_version", 0)
    st.session_state.setdefault("classification_result", None)
    st.session_state.setdefault("classification_digest", None)

    inject_styles()
    render_header()
    model, scaler = get_model_and_scaler()

    # 1. Kotak Unggah Foto + Panduan Singkat 1 Baris
    with st.container(border=True, key="upload-card"):
        st.markdown('<div class="card-title">UNGGAH FOTO TOMAT</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Unggah foto daun atau buah tomat (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            key=f"tomato_uploader_{st.session_state['uploader_version']}",
            max_upload_size=5,
            label_visibility="collapsed",
        )
        st.markdown(
            """
            <div class="upload-tips-bar">
                <span><strong>Format:</strong> JPG, JPEG, atau PNG · Maks. 5 MB</span>
                <span><strong>Tips foto:</strong> 1 daun/buah fokus · cahaya cukup · latar polos/kontras</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Validasi file unggahan & sinkronisasi state hasil terhadap foto aktif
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

    if st.session_state.get("classification_digest") != current_digest:
        st.session_state["classification_result"] = None
        st.session_state["classification_digest"] = current_digest

    has_valid_image = preview_image is not None and upload_error is None
    has_any_input = uploaded_file is not None or st.session_state.get("classification_result") is not None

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

    # 3. Tombol Utama "Deteksi Penyakit" & Tombol Sekunder "Reset / Foto Baru"
    st.write("")
    btn_detect_col, btn_reset_col = st.columns([3, 1], gap="small")
    with btn_detect_col:
        detect_clicked = st.button(
            "Deteksi Penyakit",
            key="detect-btn",
            type="primary",
            width="stretch",
            disabled=not has_valid_image,
        )
    with btn_reset_col:
        st.button(
            "Reset / Foto Baru",
            key="reset-btn",
            type="secondary",
            width="stretch",
            disabled=not has_any_input,
            on_click=reset_app_state,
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

    current_result = st.session_state.get("classification_result")

    # Render kotak hasil klasifikasi akhir ke kolom kanan
    with result_slot.container(border=True, key="result-card"):
        render_result_content(
            result=current_result,
            has_valid_image=has_valid_image,
        )

    # 5. Expander Transparansi Segmentasi (hanya tampil setelah ada hasil sukses)
    render_segmentation_expander(current_result)

    # 6. Disclaimer 1 Baris di Bawah
    st.markdown(
        """
        <div class="disclaimer-footer">
            Catatan: Hasil klasifikasi ini merupakan deteksi awal berbasis citra daun/buah tomat
            dan bukan pengganti pemeriksaan agronomi secara langsung di lapangan.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
