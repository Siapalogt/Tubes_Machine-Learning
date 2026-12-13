"""Aplikasi web Streamlit untuk klasifikasi penyakit tomat."""

import base64
import hashlib
import io
import random
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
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
    page_title="Dokter Tomat — Pemeriksaan Foto Tomat",
    page_icon="🍅",
    layout="wide",
)

MAX_UPLOAD_SIZE = 5 * 1024 * 1024
MIN_OBJECT_RATIO_PERCENT = 2.0
MIN_TOMATO_CLASS_SCORE_PERCENT = 47.0
LOGO_PATH = Path(__file__).parent / "assets" / "tomato_mascot.png"
TIPS_IMAGE_PATH = Path(__file__).parent / "assets" / "photo_tips_examples.png"
CLASS_PRESENTATION = {
    0: {
        "label": "Kemungkinan virus kerdil pada daun",
        "model_label": "Bushy Stunt Virus",
        "description": (
            "Daun pada foto tampak mirip dengan gejala virus kerdil. "
            "Perlu pemeriksaan langsung untuk memastikan penyebabnya."
        ),
        "condition": "Perlu diperiksa",
        "recommendation": (
            "Periksa tanaman di sekitarnya. Minta bantuan penyuluh pertanian "
            "untuk memastikan penyebabnya."
        ),
    },
    1: {
        "label": "Kemungkinan hawar awal pada daun",
        "model_label": "Early Blight Leaf",
        "description": (
            "Daun pada foto tampak mirip dengan gejala hawar awal. "
            "Periksa tanaman langsung untuk memastikan."
        ),
        "condition": "Perlu diperiksa",
        "recommendation": (
            "Periksa daun lainnya. Minta saran penyuluh pertanian untuk "
            "menentukan langkah selanjutnya."
        ),
    },
    2: {
        "label": "Buah tomat tampak sehat",
        "model_label": "Healthy Fruits",
        "description": (
            "Buah pada foto tampak sehat. Penilaian hanya berdasarkan bagian "
            "yang terlihat."
        ),
        "condition": "Tampak sehat",
        "recommendation": (
            "Buah tampak sehat pada foto. Lanjutkan perawatan seperti biasa "
            "dan pantau kondisinya."
        ),
    },
    3: {
        "label": "Daun tomat tampak sehat",
        "model_label": "Healthy Leaf",
        "description": (
            "Daun pada foto tampak sehat. Penilaian hanya berdasarkan bagian "
            "yang terlihat."
        ),
        "condition": "Tampak sehat",
        "recommendation": (
            "Daun tampak sehat pada foto. Lanjutkan perawatan seperti biasa "
            "dan pantau tanaman."
        ),
    },
    4: {
        "label": "Kemungkinan hawar daun",
        "model_label": "Late Blight leaf",
        "description": (
            "Daun pada foto tampak mirip dengan gejala hawar daun. "
            "Periksa tanaman langsung untuk memastikan."
        ),
        "condition": "Perlu diperiksa",
        "recommendation": (
            "Periksa daun lainnya. Minta saran penyuluh pertanian untuk "
            "menentukan langkah selanjutnya."
        ),
    },
    5: {
        "label": "Kemungkinan virus keriting daun",
        "model_label": "Leaf Curl Virus",
        "description": (
            "Daun pada foto tampak mirip dengan gejala virus keriting. "
            "Perlu pemeriksaan langsung untuk memastikan penyebabnya."
        ),
        "condition": "Perlu diperiksa",
        "recommendation": (
            "Periksa tanaman di sekitarnya. Minta bantuan penyuluh pertanian "
            "untuk memastikan penyebabnya."
        ),
    },
    6: {
        "label": "Kemungkinan bercak target pada buah",
        "model_label": "Target Spot Fruits",
        "description": (
            "Buah pada foto tampak memiliki bercak berpola. Periksa buah dan "
            "tanaman langsung untuk memastikan penyebabnya."
        ),
        "condition": "Perlu diperiksa",
        "recommendation": (
            "Periksa buah dan bagian tanaman lainnya. Minta saran penyuluh "
            "pertanian sebelum menentukan penanganan."
        ),
    },
}


@st.cache_resource
def get_model_and_scaler():
    return load_artifacts()


@st.cache_data
def get_test_split_df():
    """Memuat data uji 20% secara deterministik."""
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


@st.cache_data
def get_logo_data():
    return base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")


@st.cache_data
def get_tips_image_data(image_bytes):
    return base64.b64encode(image_bytes).decode("ascii")


def format_percent(value):
    return f"{float(value):.2f}%".replace(".", ",")


def inject_styles():
    st.markdown(
        """
        <style>
        :root {
            --tomato-ink: #7a1e40;
            --tomato-text: #3f3036;
            --tomato-muted: #806d75;
            --tomato-pink: #f8eef1;
            --tomato-border: #ecd3dc;
            --tomato-bg: #fcf4f6;
            --tomato-green: #317b5b;
            --tomato-green-bg: #e9f4ee;
            --tomato-red: #bd3b36;
            --tomato-red-bg: #fcede9;
        }
        .stApp {
            background: linear-gradient(to bottom, #fff 0 82px, var(--tomato-bg) 82px);
            color: var(--tomato-text);
            font-family: Inter, ui-sans-serif, system-ui, sans-serif;
        }
        .block-container {
            box-sizing: border-box;
            width: 100%;
            max-width: 1170px;
            padding: 0.75rem 1rem 2.5rem;
            margin: 0 auto;
        }
        [data-testid="stHeader"], [data-testid="stToolbar"],
        [data-testid="stHeaderActionElements"] {
            display: none !important;
        }
        h1, h2, h3, h4, h5, p, label, small, strong {
            color: var(--tomato-text);
        }
        .stApp [data-testid="stMarkdownContainer"] p,
        .stApp [data-testid="stCaptionContainer"],
        .stApp [data-testid="stWidgetLabel"],
        .stApp label,
        .stApp [data-testid="stAlert"] p {
            color: var(--tomato-text);
        }
        .stApp [data-testid="stCaptionContainer"] {
            color: var(--tomato-muted);
        }
        .st-key-topbar {
            margin-bottom: 0.75rem;
        }
        .st-key-topbar [data-testid="stHorizontalBlock"] {
            align-items: center;
        }
        .brand {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            min-height: 3.25rem;
        }
        .brand img {
            display: block;
            width: 50px;
            height: 50px;
            border-radius: 12px;
        }
        .brand-name {
            color: var(--tomato-ink);
            font-size: 1.05rem;
            font-weight: 750;
            line-height: 1.1;
        }
        .brand-caption {
            margin-top: 0.2rem;
            color: var(--tomato-muted);
            font-size: 0.62rem;
            font-weight: 650;
            letter-spacing: 0.015em;
        }
        .st-key-detect-button button[kind="primary"] {
            min-height: 36px;
            border: 0 !important;
            border-radius: 99px !important;
            background: #f4e0e7 !important;
            color: var(--tomato-ink) !important;
            font-size: 0.68rem;
            font-weight: 750;
        }
        .st-key-detect-button button[kind="secondary"] {
            min-height: 36px;
            border: 0 !important;
            background: transparent !important;
            color: var(--tomato-muted) !important;
            font-size: 0.68rem;
            font-weight: 650;
        }
        .st-key-detect-button button p,
        .st-key-detect-button button span {
            color: inherit !important;
        }
        .page-heading {
            margin: 0.55rem 0 1.3rem;
        }
        .page-kicker {
            display: inline-block;
            padding: 0.38rem 0.75rem;
            border-radius: 99px;
            background: #f4e0e7;
            color: var(--tomato-ink);
            font-size: 0.64rem;
            font-weight: 750;
            letter-spacing: 0.015em;
            text-transform: uppercase;
        }
        .page-heading h1 {
            margin: 0.65rem 0 0.35rem;
            padding: 0;
            color: var(--tomato-ink);
            font-size: clamp(1.7rem, 3vw, 2rem);
            font-weight: 740;
            line-height: 1.15;
        }
        .page-heading .subtitle {
            margin: 0;
            color: var(--tomato-muted);
            font-size: 0.9rem;
        }
        .st-key-mode-tabs {
            box-sizing: border-box;
            padding: 0.32rem 0.4rem;
            margin-bottom: 1.2rem;
            border: 1px solid var(--tomato-border) !important;
            border-radius: 12px !important;
            background: #fff;
        }
        .st-key-mode-tabs [data-testid="stHorizontalBlock"] {
            align-items: center;
            justify-content: flex-start;
            flex-wrap: nowrap;
            gap: 0.5rem;
        }
        .st-key-mode-tabs .stButton button {
            min-height: 38px;
            padding: 0.4rem 1.05rem;
            border-radius: 8px;
            font-size: 0.72rem;
            font-weight: 650;
            white-space: nowrap;
        }
        .st-key-mode-tabs .stButton button[kind="primary"] {
            border: 1px solid var(--tomato-ink) !important;
            background: var(--tomato-ink) !important;
            color: #fff !important;
        }
        .st-key-mode-tabs .stButton button[kind="secondary"] {
            border: 1px solid transparent !important;
            background: transparent !important;
            color: var(--tomato-muted) !important;
        }
        .st-key-mode-tabs .stButton button p {
            color: inherit !important;
        }
        .notice {
            box-sizing: border-box;
            width: 100%;
            padding: 0.85rem 1rem;
            margin: 0 0 1.2rem;
            border-radius: 11px;
            font-size: 0.76rem;
            line-height: 1.45;
        }
        .notice strong {
            display: block;
            margin-bottom: 0.22rem;
            font-weight: 700;
        }
        .notice-info {
            background: #f2dfe5;
            color: var(--tomato-ink);
        }
        .notice-info strong, .notice-info span {
            color: var(--tomato-ink);
        }
        .notice-error {
            border: 1px solid #f1c2ba;
            background: var(--tomato-red-bg);
            color: var(--tomato-text);
        }
        .notice-error strong {
            color: var(--tomato-red);
        }
        .notice-error span {
            color: var(--tomato-text);
        }
        .stepper {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 2.5rem;
            box-sizing: border-box;
            width: 100%;
            padding: 0.8rem 1.2rem;
            margin: 0 0 1.25rem;
            border: 1px solid var(--tomato-border);
            border-radius: 13px;
            background: #fff;
        }
        .step {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            min-width: 0;
        }
        .step-number {
            display: flex;
            flex: 0 0 30px;
            align-items: center;
            justify-content: center;
            width: 30px;
            height: 30px;
            border-radius: 50%;
            background: var(--tomato-pink);
            color: var(--tomato-ink);
            font-size: 0.68rem;
            font-weight: 750;
        }
        .step-active .step-number {
            background: var(--tomato-ink);
            color: #fff;
        }
        .step-title {
            display: block;
            color: var(--tomato-text);
            font-size: 0.75rem;
            font-weight: 700;
        }
        .step-description {
            display: block;
            margin-top: 0.1rem;
            color: var(--tomato-muted);
            font-size: 0.63rem;
        }
        .st-key-upload-panel, .st-key-tips-panel,
        .st-key-sample-panel, .st-key-result-summary,
        .st-key-probabilities-upload, .st-key-probabilities-test,
        .st-key-original-card, .st-key-segmented-card {
            box-sizing: border-box;
            border: 1px solid var(--tomato-border) !important;
            border-radius: 16px !important;
            background: #fff;
        }
        .st-key-upload-panel, .st-key-tips-panel {
            min-height: 410px;
            padding: 1.1rem 1.2rem;
        }
        .panel-title {
            margin: 0 0 0.28rem;
            color: var(--tomato-text);
            font-size: 1rem;
            font-weight: 700;
        }
        .panel-copy {
            margin: 0 0 1rem;
            color: var(--tomato-muted);
            font-size: 0.72rem;
            line-height: 1.45;
        }
        .st-key-diagnosis, .st-key-probabilities {
            box-sizing: border-box;
            width: 100%;
            padding: 1rem 1.2rem;
            margin-top: 1rem;
            border: 1px solid var(--tomato-border) !important;
            border-radius: 14px !important;
            background: #fff;
        }
        .diagnosis-label {
            margin: 0;
            color: var(--tomato-muted);
            font-size: 0.72rem;
        }
        .st-key-diagnosis h2.diagnosis-name {
            margin: 0.35rem 0 !important;
            color: var(--tomato-ink);
            font-size: 1.5rem !important;
            line-height: 1.25;
        }
        .diagnosis-score, .recommendation-copy, .section-description {
            margin: 0;
            color: var(--tomato-muted);
            font-size: 0.76rem;
            line-height: 1.5;
        }
        .section-title {
            margin: 0 0 0.55rem;
            color: var(--tomato-text);
            font-size: 1rem;
            font-weight: 700;
        }
        .section-description {
            margin-bottom: 0.85rem;
        }
        div[data-testid="stFileUploader"] {
            padding: 0;
            margin: 0;
            border: 0;
            background: transparent;
        }
        div[data-testid="stFileUploader"] section {
            display: flex !important;
            min-height: 270px;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 0.45rem;
            padding: 1.15rem;
            border: 1px dashed #dcaabb;
            border-radius: 13px;
            background: var(--tomato-pink);
        }
        div[data-testid="stFileUploader"] section::before {
            display: flex;
            order: 0;
            align-items: center;
            justify-content: center;
            width: 52px;
            height: 52px;
            border-radius: 15px;
            background: #fff;
            color: var(--tomato-ink);
            content: "⇧";
            font-size: 1.6rem;
            font-weight: 500;
        }
        div[data-testid="stFileUploader"] section::after {
            order: 1;
            color: var(--tomato-text);
            content: "Seret dan letakkan foto di sini\\A atau pilih foto dari perangkat Anda";
            font-size: 0.78rem;
            font-weight: 600;
            line-height: 1.8;
            text-align: center;
            white-space: pre-line;
        }
        div[data-testid="stFileUploader"] section > span {
            order: 2;
        }
        div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzoneInstructions"] {
            display: none !important;
        }
        div[data-testid="stFileUploader"] button[data-testid="stBaseButton-secondary"] {
            min-height: 42px;
            padding: 0.35rem 1.1rem;
            border: 1px solid var(--tomato-ink) !important;
            border-radius: 9px;
            background: var(--tomato-ink) !important;
            color: #fff !important;
        }
        div[data-testid="stFileUploader"] button[data-testid="stBaseButton-secondary"] p {
            font-size: 0 !important;
        }
        div[data-testid="stFileUploader"] button[data-testid="stBaseButton-secondary"] p::after {
            color: #fff;
            content: "Pilih foto";
            font-size: 0.75rem;
            font-weight: 700;
        }
        div[data-testid="stFileUploader"] button[data-testid="stBaseButton-secondary"] span {
            color: #fff !important;
        }
        .upload-format {
            margin: -4.5rem 0 4.5rem !important;
            color: var(--tomato-muted) !important;
            font-size: 0.64rem !important;
            text-align: center;
        }
        .upload-note {
            margin: 0.8rem 0 0 !important;
            color: var(--tomato-muted) !important;
            font-size: 0.67rem !important;
            transform: translateY(-1.25rem);
        }
        .tips-intro {
            margin: 0.65rem 0 0.55rem;
            color: var(--tomato-muted);
            font-size: 0.72rem;
        }
        .st-key-tips-panel img.tips-example-image {
            display: block;
            width: 100%;
            max-width: 480px;
            height: auto;
            margin: 0.8rem auto 0;
        }
        .tips-image-caption {
            margin: 0.25rem 0 0;
            color: var(--tomato-muted);
            font-size: 0.64rem;
            line-height: 1.35;
            text-align: center;
        }
        .tip-row {
            display: flex;
            align-items: flex-start;
            gap: 0.75rem;
            margin: 0 0 0.65rem;
        }
        .tip-row .tip-icon {
            display: flex;
            flex: 0 0 42px;
            align-items: center;
            justify-content: center;
            width: 42px;
            height: 42px;
            border: 1px solid var(--tomato-border);
            border-radius: 13px;
            background: linear-gradient(145deg, #fff8fa, var(--tomato-pink));
            color: var(--tomato-ink);
            box-shadow: inset 0 1px 0 #fff;
        }
        .tip-icon svg {
            display: block;
            width: 23px;
            height: 23px;
        }
        .tip-row strong {
            display: block;
            margin: 0.1rem 0 0.22rem;
            color: var(--tomato-text);
            font-size: 0.74rem;
        }
        .tip-row span {
            display: block;
            color: var(--tomato-muted);
            font-size: 0.68rem;
            line-height: 1.45;
        }
        .format-box {
            padding: 0.8rem 0.9rem;
            margin-top: 0.4rem;
            border: 1px solid var(--tomato-border);
            border-radius: 11px;
            background: #fff;
        }
        .format-box strong {
            display: block;
            margin-bottom: 0.28rem;
            color: var(--tomato-ink);
            font-size: 0.68rem;
        }
        .format-box span {
            color: var(--tomato-muted);
            font-size: 0.66rem;
        }
        .st-key-original-card, .st-key-segmented-card {
            min-height: 320px;
            padding: 1rem 1.1rem;
        }
        .result-card-heading {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.8rem;
            margin-bottom: 0.65rem;
        }
        .result-card-heading strong {
            color: var(--tomato-text);
            font-size: 0.86rem;
        }
        .result-card-heading span {
            color: var(--tomato-muted);
            font-size: 0.64rem;
            white-space: nowrap;
        }
        .st-key-original-card [data-testid="stImage"] img {
            height: 225px;
            border-radius: 10px;
            object-fit: cover;
        }
        .st-key-segmented-card [data-testid="stImage"] img {
            height: 225px;
            border-radius: 0;
            object-fit: contain;
        }
        .image-footnote {
            margin: 0.25rem 0 0 !important;
            color: var(--tomato-muted) !important;
            font-size: 0.65rem !important;
        }
        .st-key-result-summary, .st-key-probabilities-upload,
        .st-key-probabilities-test, .st-key-sample-panel {
            padding: 1.15rem 1.25rem;
            margin-top: 1.2rem;
        }
        .st-key-result-summary {
            padding-top: 0.65rem;
        }
        .st-key-result-summary, .st-key-sample-panel {
            padding-bottom: 1.75rem !important;
        }
        .section-heading {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin: 0 0 0.8rem;
        }
        .section-heading h3 {
            margin: 0;
            color: var(--tomato-text);
            font-size: 1rem;
            font-weight: 700;
        }
        .section-badge {
            padding: 0.4rem 0.65rem;
            border-radius: 99px;
            background: #f4e0e7;
            color: var(--tomato-ink);
            font-size: 0.58rem;
            font-weight: 750;
            white-space: nowrap;
        }
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.7rem;
            margin: 0.9rem 0;
        }
        .st-key-result-summary .section-heading {
            margin-bottom: 0.2rem;
        }
        .st-key-result-summary .metrics-grid {
            margin-top: 0.2rem;
            margin-bottom: 0.65rem;
        }
        .recommendation-notice {
            margin: 0.6rem 0 1.2rem;
        }
        .recommendation-notice strong {
            display: inline;
            margin: 0;
        }
        .metric-card {
            min-width: 0;
            padding: 0.8rem 0.9rem;
            border-radius: 11px;
            background: var(--tomato-pink);
        }
        .metric-label {
            display: block;
            margin-bottom: 0.38rem;
            color: var(--tomato-muted);
            font-size: 0.58rem;
            font-weight: 750;
            text-transform: uppercase;
        }
        .metric-value {
            display: block;
            color: var(--tomato-text);
            font-size: 0.84rem;
            font-weight: 700;
            line-height: 1.35;
            overflow-wrap: anywhere;
        }
        .prediction-message {
            padding: 0.8rem 0.9rem;
            border-radius: 11px;
        }
        .prediction-message strong {
            display: block;
            margin-bottom: 0.22rem;
            font-size: 0.73rem;
        }
        .prediction-message span {
            display: block;
            font-size: 0.65rem;
        }
        .prediction-healthy {
            background: var(--tomato-green-bg);
        }
        .prediction-healthy strong, .prediction-healthy span {
            color: var(--tomato-green);
        }
        .prediction-sick {
            background: var(--tomato-red-bg);
        }
        .prediction-sick strong {
            color: var(--tomato-red);
        }
        .prediction-sick span {
            color: var(--tomato-text);
        }
        .probability-intro {
            margin: -0.15rem 0 0.8rem !important;
            color: var(--tomato-muted) !important;
            font-size: 0.7rem !important;
        }
        .prob-row {
            display: grid;
            grid-template-columns: minmax(0, 1fr) 60px;
            grid-template-areas:
                "name value"
                "track track";
            align-items: center;
            gap: 0.75rem;
            margin: 0.55rem 0;
            font-size: 0.66rem;
        }
        .prob-name {
            grid-area: name;
            color: var(--tomato-text);
            line-height: 1.35;
            overflow-wrap: anywhere;
        }
        .prob-track {
            grid-area: track;
            height: 8px;
            overflow: hidden;
            border-radius: 99px;
            background: var(--tomato-pink);
        }
        .prob-fill {
            height: 100%;
            border-radius: 99px;
            background: var(--tomato-ink);
        }
        .prob-value {
            grid-area: value;
            color: var(--tomato-muted);
            font-weight: 650;
            text-align: right;
        }
        .prob-table-wrap {
            overflow-x: auto;
            margin-top: 1.15rem;
        }
        .prob-table {
            width: 100%;
            border-collapse: collapse;
            color: var(--tomato-text);
            font-size: 0.63rem;
            text-align: left;
        }
        .prob-table th {
            padding: 0.62rem 0.7rem;
            background: var(--tomato-pink);
            color: var(--tomato-ink);
            font-size: 0.58rem;
            font-weight: 750;
            text-transform: uppercase;
        }
        .prob-table th:first-child {
            border-radius: 8px 0 0 8px;
        }
        .prob-table th:last-child {
            border-radius: 0 8px 8px 0;
        }
        .prob-table td {
            padding: 0.62rem 0.7rem;
            color: var(--tomato-text);
            white-space: nowrap;
        }
        .prob-table td:nth-child(2) strong {
            display: block;
        }
        .prob-model-label {
            display: block;
            margin-top: 0.15rem;
            color: var(--tomato-muted);
            font-size: 0.58rem;
        }
        .prob-table th:nth-child(2), .prob-table td:nth-child(2) {
            min-width: 175px;
            white-space: normal;
        }
        .prob-table th:nth-child(3), .prob-table td:nth-child(3) {
            min-width: 300px;
            white-space: normal;
            line-height: 1.4;
        }
        .prob-table tbody tr:nth-child(even) {
            background: #f6f2f3;
        }
        .st-key-sample-panel .sample-meta {
            margin: -0.25rem 0 0.85rem;
            color: var(--tomato-muted);
            font-size: 0.7rem;
        }
        .sample-file-row {
            display: flex;
            flex-wrap: wrap;
            gap: 2rem;
            margin: 0.1rem 0 0.85rem;
        }
        .sample-file-row span {
            display: block;
            margin-bottom: 0.2rem;
            color: var(--tomato-muted);
            font-size: 0.58rem;
            font-weight: 750;
            text-transform: uppercase;
        }
        .sample-file-row strong {
            color: var(--tomato-text);
            font-size: 0.74rem;
        }
        .stButton > button {
            min-height: 42px;
            border: 1px solid var(--tomato-ink);
            border-radius: 9px;
            background: var(--tomato-ink);
            color: #fff;
            font-weight: 700;
        }
        .stButton > button[kind="secondary"] {
            border-color: var(--tomato-border);
            background: #fff;
            color: var(--tomato-muted);
        }
        .stButton > button:hover {
            border-color: #5b1530;
            background: #5b1530;
            color: #fff;
        }
        .stButton > button p, .stButton > button span {
            color: inherit !important;
        }
        [data-testid="stNumberInput"] div:has(> input) {
            border: 1px solid var(--tomato-border) !important;
            border-radius: 9px;
            background: #fff !important;
        }
        [data-testid="stNumberInput"] input {
            background: transparent !important;
            color: var(--tomato-text) !important;
        }
        [data-testid="stNumberInput"] button {
            background: #fff !important;
            color: var(--tomato-ink) !important;
        }
        .st-key-random-test-index button {
            border: 1px solid var(--tomato-ink) !important;
            background: var(--tomato-ink) !important;
            color: #fff !important;
        }
        .st-key-random-test-index button p {
            color: #fff !important;
        }
        [data-testid="stExpander"] {
            margin-top: 1rem;
            border: 1px solid var(--tomato-border);
            border-radius: 13px;
            overflow: hidden;
            background: #fff !important;
        }
        [data-testid="stExpander"] details,
        [data-testid="stExpander"] details > summary,
        [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
            background: #fff !important;
            color: var(--tomato-text) !important;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {
            color: var(--tomato-text) !important;
        }
        [data-testid="stExpander"] details > summary:hover {
            background: var(--tomato-pink) !important;
        }
        .disclaimer {
            margin: 1rem 0 0 !important;
            color: var(--tomato-muted) !important;
            font-size: 0.66rem !important;
        }
        .footer {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            padding-top: 1.6rem;
            color: var(--tomato-muted);
            font-size: 0.65rem;
        }
        @media (max-width: 760px) {
            .block-container {
                padding: 0.55rem 0.8rem 2rem;
            }
            .metrics-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .prob-row {
                grid-template-columns: minmax(0, 1fr) 54px;
                gap: 0.5rem;
            }
            .st-key-upload-panel, .st-key-tips-panel {
                min-height: 0;
            }
        }
        @media (max-width: 480px) {
            .brand img {
                width: 42px;
                height: 42px;
            }
            .brand-name {
                font-size: 0.9rem;
            }
            .brand-caption {
                font-size: 0.52rem;
            }
            .st-key-topbar .stButton button {
                padding: 0.35rem 0.45rem;
                font-size: 0.62rem;
            }
            .page-heading h1 {
                font-size: 1.55rem;
            }
            .st-key-mode-tabs .stButton button {
                padding: 0.35rem 0.55rem;
                font-size: 0.62rem;
            }
            .stepper {
                padding: 0.65rem;
                gap: 1.25rem;
            }
            .step {
                gap: 0.4rem;
            }
            .step-title {
                font-size: 0.65rem;
            }
            .step-description {
                font-size: 0.55rem;
            }
            .prob-row {
                grid-template-columns: minmax(0, 1fr) 48px;
                font-size: 0.6rem;
            }
            .footer {
                font-size: 0.58rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def reset_to_upload():
    st.session_state["active_tab"] = "upload"
    st.session_state["page"] = "upload"
    st.session_state.pop("prediction", None)
    st.session_state.pop("upload_error", None)
    st.session_state.pop("upload_error_type", None)
    st.session_state.pop("last_upload_digest", None)
    st.session_state["upload_widget_version"] = (
        st.session_state.get("upload_widget_version", 0) + 1
    )


def clear_upload_status():
    st.session_state.pop("upload_error", None)
    st.session_state.pop("upload_error_type", None)
    st.session_state.pop("last_upload_digest", None)
    st.session_state.pop("prediction", None)


def set_active_tab(tab):
    st.session_state["active_tab"] = tab


def render_header():
    logo_data = get_logo_data()
    show_photo_action = (
        st.session_state.get("page") == "result"
        and st.session_state.get("active_tab") != "test"
    )
    with st.container(key="topbar"):
        brand, detect = st.columns([8.25, 1.75], vertical_alignment="center")
        with brand:
            st.markdown(
                f"""
                <div class="brand">
                    <img src="data:image/png;base64,{logo_data}" alt="Maskot Dokter Tomat">
                    <div>
                        <div class="brand-name">Dokter Tomat</div>
                        <div class="brand-caption">PEMERIKSAAN FOTO TOMAT</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with detect:
            st.button(
                "Periksa foto" if show_photo_action else "Beranda",
                key="detect-button",
                type="primary" if show_photo_action else "secondary",
                width="stretch",
                on_click=reset_to_upload,
            )


def render_heading(kicker, title, subtitle):
    st.markdown(
        f"""
        <div class="page-heading">
            <span class="page-kicker">{escape(kicker)}</span>
            <h1>{escape(title)}</h1>
            <p class="subtitle">{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_mode_tabs():
    active_tab = st.session_state.get("active_tab", "upload")
    with st.container(
        border=True,
        key="mode-tabs",
        horizontal=True,
        wrap=False,
        vertical_alignment="center",
        gap="small",
    ):
        st.button(
            "Periksa foto",
            key="tab-upload",
            type="primary" if active_tab == "upload" else "secondary",
            width="content",
            on_click=set_active_tab,
            args=("upload",),
        )
        st.button(
            "Coba data contoh",
            key="tab-test",
            type="primary" if active_tab == "test" else "secondary",
            width="content",
            on_click=set_active_tab,
            args=("test",),
        )


def render_notice(message, kind="info", title=None):
    title_markup = f"<strong>{escape(title)}</strong>" if title else ""
    st.markdown(
        f'<div class="notice notice-{kind}">{title_markup}'
        f'<span>{escape(message)}</span></div>',
        unsafe_allow_html=True,
    )


def render_stepper(active_step):
    first_class = "step step-active" if active_step == 1 else "step"
    second_class = "step step-active" if active_step == 2 else "step"
    st.markdown(
        f"""
        <div class="stepper">
            <div class="{first_class}">
                <span class="step-number">01</span>
                <span>
                    <span class="step-title">Unggah foto</span>
                    <span class="step-description">Pilih foto tomat</span>
                </span>
            </div>
            <div class="{second_class}">
                <span class="step-number">02</span>
                <span>
                    <span class="step-title">Hasil pemeriksaan</span>
                    <span class="step-description">Lihat hasil foto</span>
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_upload_tips():
    st.markdown(
        f"""
        <h3 class="panel-title">Tips mengambil foto</h3>
        <p class="tips-intro">Foto yang jelas membantu melihat kondisi tanaman.</p>
        <div class="tip-row">
            <span class="tip-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
                    stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"
                    aria-hidden="true">
                    <path d="M3 8V5a2 2 0 0 1 2-2h3M16 3h3a2 2 0 0 1 2 2v3M21 16v3a2 2 0 0 1-2 2h-3M8 21H5a2 2 0 0 1-2-2v-3"/>
                    <circle cx="12" cy="12" r="4"/>
                    <circle cx="12" cy="12" r="1" fill="currentColor" stroke="none"/>
                </svg>
            </span>
            <span><strong>Daun atau buah terlihat jelas</strong>
                <span>Jangan terlalu jauh, terpotong, atau tertutup benda lain.</span></span>
        </div>
        <div class="tip-row">
            <span class="tip-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
                    stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"
                    aria-hidden="true">
                    <circle cx="12" cy="12" r="4"/>
                    <path d="M12 2v2M12 20v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/>
                </svg>
            </span>
            <span><strong>Gunakan cahaya yang cukup</strong>
                <span>Hindari foto buram, gelap, atau tertutup bayangan.</span></span>
        </div>
        <div class="tip-row">
            <span class="tip-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
                    stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"
                    aria-hidden="true">
                    <path d="M12 7c-1.1-1.3-2.6-2-4.5-2.1.3 2 1.8 3.4 4.5 4.1-4.7-.8-8 2-8 6.1 0 3.2 2.4 5.4 5.6 5.4 1 0 1.8-.2 2.4-.7.6.5 1.4.7 2.4.7 3.2 0 5.6-2.2 5.6-5.4 0-4.1-3.3-6.9-8-6.1 2.7-.7 4.2-2.1 4.5-4.1C14.6 5 13.1 5.7 12 7Z"/>
                    <path d="M12 9v10m-3.5-6 3.5 2m3.5-2-3.5 2"/>
                </svg>
            </span>
            <span><strong>Foto satu daun atau buah</strong>
                <span>Pastikan daun atau buah terlihat jelas di dalam foto.</span></span>
        </div>
        <div class="format-box">
            <strong>Jenis foto</strong>
            <span>JPG, JPEG, atau PNG.</span>
        </div>
        <img class="tips-example-image"
            src="data:image/png;base64,{get_tips_image_data(TIPS_IMAGE_PATH.read_bytes())}"
            alt="Contoh foto buah dan daun tomat yang terlihat jelas">
        <p class="tips-image-caption">Contoh foto tomat yang jelas.</p>
        """,
        unsafe_allow_html=True,
    )


def reject_unrecognized_object():
    st.session_state["upload_error"] = (
        "Foto tomat belum bisa dikenali. Pastikan satu daun atau buah tomat "
        "terlihat jelas, lalu coba lagi."
    )
    st.session_state["upload_error_type"] = "object"
    st.session_state["upload_widget_version"] += 1
    st.rerun()


def process_upload(uploaded_file, model, scaler):
    image_bytes = uploaded_file.getvalue()
    digest = hashlib.sha256(image_bytes).hexdigest()
    if digest == st.session_state.get("last_upload_digest"):
        return

    st.session_state["last_upload_digest"] = digest
    if uploaded_file.size > MAX_UPLOAD_SIZE:
        st.session_state["upload_error"] = (
            "Ukuran foto melebihi 5 MB. Pilih foto yang lebih kecil."
        )
        st.session_state["upload_error_type"] = "file"
        st.session_state["upload_widget_version"] += 1
        st.rerun()

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        st.session_state["upload_error"] = (
            "Foto ini tidak bisa dibuka. Pastikan formatnya JPG, JPEG, atau PNG, "
            "lalu coba lagi."
        )
        st.session_state["upload_error_type"] = "file"
        st.session_state["upload_widget_version"] += 1
        st.rerun()
        return

    with st.spinner("Memeriksa foto..."):
        _, image_256 = prepare_rgb_image(image, target_size=(256, 256))
        features, segmented_rgb, mask = extract_features_from_rgb(image_256)
        object_ratio = float((mask > 0).sum() / mask.size * 100.0)

        if object_ratio < MIN_OBJECT_RATIO_PERCENT:
            reject_unrecognized_object()

        result = predict_from_features(features, model, scaler)
        if result[2] < MIN_TOMATO_CLASS_SCORE_PERCENT:
            reject_unrecognized_object()

        st.session_state["prediction"] = {
            "name": uploaded_file.name,
            "image_bytes": image_bytes,
            "image_size": image.size,
            "segmented_rgb": segmented_rgb,
            "object_ratio": object_ratio,
            "features": features,
            "result": result,
        }
        st.session_state["upload_error"] = None
        st.session_state["upload_error_type"] = None
        st.session_state["page"] = "result"
        st.rerun()


def render_upload(model, scaler):
    upload_error = st.session_state.get("upload_error")
    error_type = st.session_state.get("upload_error_type")
    if upload_error:
        if error_type == "object":
            render_heading(
                "Foto belum dikenali",
                "Foto tomat belum bisa dikenali",
                "Pastikan satu daun atau buah tomat terlihat jelas di dalam foto.",
            )
        else:
            render_heading(
                "Foto perlu diperiksa",
                "Foto belum bisa dibuka",
                "Gunakan foto JPG, JPEG, atau PNG dengan ukuran maksimal 5 MB.",
            )
    else:
        render_heading(
            "Langkah 01 / unggah foto",
            "Periksa foto tomat",
            "Unggah foto satu daun atau buah tomat.",
        )

    if upload_error:
        render_notice(
            upload_error,
            kind="error",
            title=(
                "Foto tomat belum dikenali"
                if error_type == "object"
                else "Foto belum bisa dibuka"
            ),
        )
    render_mode_tabs()
    render_stepper(1)

    left, right = st.columns([2, 1], gap="small")
    with left:
        with st.container(border=True, key="upload-panel"):
            st.markdown(
                '<h3 class="panel-title">Unggah foto tomat</h3>'
                '<p class="panel-copy">Pilih foto yang jelas agar hasilnya lebih baik.</p>',
                unsafe_allow_html=True,
            )
            uploaded_file = st.file_uploader(
                "Pilih foto",
                type=["jpg", "jpeg", "png"],
                key=f"tomato_photo_{st.session_state['upload_widget_version']}",
                max_upload_size=5,
                on_change=clear_upload_status,
                label_visibility="collapsed",
            )
            st.markdown(
                '<p class="upload-format">JPG, JPEG, atau PNG · Maksimal 5 MB</p>'
                '<p class="upload-note">ⓘ &nbsp; Unggah satu foto untuk setiap pemeriksaan.</p>',
                unsafe_allow_html=True,
            )
    with right:
        with st.container(border=True, key="tips-panel"):
            render_upload_tips()

    if uploaded_file is not None:
        process_upload(uploaded_file, model, scaler)


def render_prediction_summary(pred_id, meta, confidence, message, matched=None):
    presentation = CLASS_PRESENTATION[pred_id]
    metrics = [
        ("Hasil foto", presentation["label"]),
        ("Skor tertinggi", format_percent(confidence)),
        ("Bagian tanaman", meta["organ"]),
        ("Keterangan", presentation["condition"]),
    ]
    metric_markup = "".join(
        '<div class="metric-card">'
        f'<span class="metric-label">{escape(label)}</span>'
        f'<span class="metric-value">{escape(value)}</span>'
        "</div>"
        for label, value in metrics
    )
    status_class = "prediction-healthy" if meta["status"] == "Sehat" else "prediction-sick"
    match_title = ""
    if matched is True:
        match_title = "Hasilnya sama dengan kategori pada contoh."
    elif matched is False:
        match_title = "Hasilnya berbeda dari kategori pada contoh."
    st.markdown(
        f"""
        <div class="section-heading">
            <h3>Hasil utama</h3>
            <span class="section-badge">HASIL PERKIRAAN</span>
        </div>
        <div class="metrics-grid">{metric_markup}</div>
        <div class="prediction-message {status_class}">
            <strong>{escape(message)}</strong>
            <span>{escape(match_title) if match_title else "Skor ini bukan ukuran tingkat parahnya penyakit."}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probabilities(proba_df, key):
    rows = proba_df.to_dict("records")
    chart_markup = []
    table_markup = []
    for rank, row in enumerate(rows, start=1):
        probability = max(0.0, min(100.0, float(row["Probabilitas (%)"])))
        class_id = int(row["y"])
        presentation = CLASS_PRESENTATION[class_id]
        chart_markup.append(
            '<div class="prob-row">'
            f'<span class="prob-name">{escape(presentation["label"])}</span>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{probability:.3f}%"></div></div>'
            f'<span class="prob-value">{format_percent(probability)}</span>'
            "</div>"
        )
        table_markup.append(
            "<tr>"
            f"<td>{rank}</td>"
            f'<td><strong>{escape(presentation["label"])}</strong>'
            f'<small class="prob-model-label">{escape(presentation["model_label"])}</small></td>'
            f'<td>{escape(presentation["description"])}</td>'
            f'<td>{escape(str(row["Organ"]))}</td>'
            f'<td>{escape(presentation["condition"])}</td>'
            f'<td>{format_percent(probability)}</td>'
            "</tr>"
        )

    with st.container(border=True, key=key):
        st.markdown(
            '<div class="section-heading">'
            '<h3>Hasil untuk tujuh kategori</h3>'
            '<span class="section-badge">SKOR</span></div>'
            '<p class="probability-intro">Angka menunjukkan skor untuk tiap kategori. '
            'Ini bukan persentase tanaman yang sakit atau tingkat parahnya penyakit.</p>',
            unsafe_allow_html=True,
        )
        st.markdown("".join(chart_markup), unsafe_allow_html=True)
        st.markdown(
            '<div class="prob-table-wrap"><table class="prob-table">'
            "<thead><tr><th>No.</th><th>Kategori hasil</th><th>Keterangan</th>"
            "<th>Bagian</th><th>Kondisi</th><th>Skor</th></tr></thead>"
            f'<tbody>{"".join(table_markup)}</tbody></table></div>',
            unsafe_allow_html=True,
        )


def render_output():
    prediction = st.session_state.get("prediction")
    if prediction is None:
        st.session_state["page"] = "upload"
        st.rerun()
        return

    render_heading(
        "Foto unggahan",
        "Hasil pemeriksaan foto",
        "Foto ini diperiksa berdasarkan tujuh kategori kondisi daun dan buah tomat.",
    )
    render_mode_tabs()
    render_notice(
        "Hasil ini hanya perkiraan dari foto, bukan diagnosis pasti. Periksa tanaman langsung sebelum bertindak.",
        kind="info",
    )
    pred_id, meta, confidence, _ = prediction["result"]
    presentation = CLASS_PRESENTATION[pred_id]
    with st.container(border=True, key="result-summary"):
        render_prediction_summary(
            pred_id,
            meta,
            confidence,
            f"Foto ini paling mirip dengan: {presentation['label']}.",
        )
    st.markdown(
        '<div class="notice notice-info recommendation-notice">'
        f'<strong>Saran:</strong> <span>{escape(presentation["recommendation"])}</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2, gap="small")
    with left:
        with st.container(border=True, key="original-card"):
            width, height = prediction["image_size"]
            st.markdown(
                '<div class="result-card-heading"><strong>Foto yang diunggah</strong>'
                f'<span>{width} × {height} px</span></div>',
                unsafe_allow_html=True,
            )
            original_image = Image.open(io.BytesIO(prediction["image_bytes"]))
            st.image(original_image, width="stretch")
            st.markdown(
                '<p class="image-footnote">Foto asli</p>',
                unsafe_allow_html=True,
            )
    with right:
        with st.container(border=True, key="segmented-card"):
            st.markdown(
                '<div class="result-card-heading"><strong>Bagian tanaman yang diperiksa</strong>'
                '<span>Tanaman dipisahkan dari latar foto</span></div>',
                unsafe_allow_html=True,
            )
            st.image(prediction["segmented_rgb"], width="stretch")
            st.markdown(
                '<p class="image-footnote">Bagian daun atau buah yang terlihat pada foto.</p>',
                unsafe_allow_html=True,
            )

    render_probabilities(prediction["result"][3], "probabilities-upload")
    st.markdown(
        '<p class="disclaimer">Hasil ini hanya pemeriksaan awal dari foto. Periksa tanaman secara '
        'langsung dan tanyakan kepada penyuluh pertanian jika ragu. Untuk memantau wilayah, '
        'cocokkan hasil foto dengan pemeriksaan lapangan.</p>',
        unsafe_allow_html=True,
    )


def set_random_test_number(sample_count):
    st.session_state["test_set_number"] = random.randint(1, sample_count)


def render_test_set(model, scaler):
    test_df = get_test_split_df()
    if test_df is None or test_df.empty:
        st.error("Data contoh belum tersedia.")
        return

    with st.container(border=True, key="sample-panel"):
        st.markdown(
            '<div class="section-heading"><h3>Pilih foto contoh</h3>'
            f'<span class="section-badge">{len(test_df)} CONTOH</span></div>'
            '<p class="sample-meta">Setiap foto contoh punya kondisi yang sudah diketahui. '
            'Lihat apakah hasilnya sama. Ini bukan foto baru dari kebun.</p>',
            unsafe_allow_html=True,
        )
        if "test_set_number" not in st.session_state:
            st.session_state["test_set_number"] = 1
        index_col, button_col = st.columns([1, 0.28], vertical_alignment="bottom")
        with index_col:
            number = st.number_input(
                "Pilih nomor contoh",
                min_value=1,
                max_value=len(test_df),
                step=1,
                key="test_set_number",
            )
        with button_col:
            st.button(
                "Pilih contoh lain",
                key="random-test-index",
                type="primary",
                width="stretch",
                on_click=set_random_test_number,
                args=(len(test_df),),
            )

        row = test_df.iloc[int(number) - 1]
        actual_y = int(row["y"])
        features = {name: float(row[name]) for name in FEATURE_NAMES}
        result = predict_from_features(features, model, scaler)
        pred_id, meta, confidence, _ = result
        actual_presentation = CLASS_PRESENTATION[actual_y]
        predicted_presentation = CLASS_PRESENTATION[pred_id]
        filename = escape(str(row.get("filename", "—")))
        st.markdown(
            '<div class="sample-file-row">'
            f'<div><span>Nama file</span><strong>{filename}</strong></div>'
            f'<div><span>Kondisi pada data contoh</span>'
            f'<strong>{escape(actual_presentation["label"])}'
            "</strong></div>"
            "</div>",
            unsafe_allow_html=True,
        )
        matched = pred_id == actual_y
        match_text = (
            f"Hasilnya sama dengan kondisi pada contoh: {predicted_presentation['label']}."
            if matched
            else f"Hasilnya belum sama. Kondisi pada contoh: {actual_presentation['label']}; "
            f"hasil foto: {predicted_presentation['label']}."
        )
        st.markdown(
            '<div class="prediction-message '
            f'{"prediction-healthy" if matched else "prediction-sick"}">'
            f"<strong>{escape(match_text)}</strong></div>",
            unsafe_allow_html=True,
        )

    with st.container(border=True, key="result-summary"):
        st.markdown(
            '<div class="section-heading"><h3>Hasil perbandingan</h3>'
            '<span class="section-badge">HASIL SISTEM</span></div>',
            unsafe_allow_html=True,
        )
        render_prediction_summary(
            pred_id,
            meta,
            confidence,
            f"Kondisi yang dipilih: {predicted_presentation['label']}.",
            matched=matched,
        )
    render_probabilities(result[3], "probabilities-test")
    st.markdown(
        '<p class="disclaimer">Bagian ini untuk membandingkan hasil foto dengan kondisi yang sudah '
        'diketahui. Hasilnya bukan pemeriksaan tanaman di kebun.</p>',
        unsafe_allow_html=True,
    )


def render_test_mode(model, scaler):
    render_heading(
        "Foto contoh",
        "Coba hasil dengan foto contoh",
        "Lihat apakah hasilnya sama dengan kondisi yang sudah diketahui.",
    )
    render_mode_tabs()
    render_notice(
        "Pilih foto contoh untuk membandingkan hasil dengan kondisi yang sudah diketahui. "
        "Ini bukan pemeriksaan foto baru dari kebun.",
        kind="info",
    )
    render_test_set(model, scaler)


def render_footer():
    st.markdown(
        '<div class="footer"><span>Dokter Tomat &nbsp;·&nbsp; Pemeriksaan awal dari foto</span>'
        '<span>Tetap periksa tanaman secara langsung</span></div>',
        unsafe_allow_html=True,
    )


def main():
    st.session_state.setdefault("active_tab", "upload")
    st.session_state.setdefault("page", "upload")
    st.session_state.setdefault("upload_widget_version", 0)
    inject_styles()
    render_header()

    model, scaler = get_model_and_scaler()
    if st.session_state["active_tab"] == "test":
        render_test_mode(model, scaler)
    elif st.session_state["page"] == "result":
        render_output()
    else:
        render_upload(model, scaler)
    render_footer()


if __name__ == "__main__":
    main()
