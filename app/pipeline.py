"""Pipeline inferensi DokterTomat: validasi citra, resize, segmentasi CIELAB+Otsu, ekstraksi 35 fitur, scaling, dan prediksi."""

import io
from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    from skimage.feature import graycomatrix as _sk_graycomatrix
    from skimage.feature import graycoprops as _sk_graycoprops

    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

PIPELINE_VERSION = "2.1"
MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB
MIN_OBJECT_RATIO_PERCENT = 1.0
MIN_CONFIDENCE_PERCENT = 25.0

FEATURE_NAMES = [
    "R_mean", "R_std", "G_mean", "G_std", "B_mean", "B_std",
    "H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
    "L_mean", "L_std", "A_mean", "A_std", "B_lab_mean", "B_lab_std",
    "ratio_green", "ratio_yellow", "ratio_brown_dark", "ratio_red",
    "L_q10", "A_q90",
    "glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity",
    "glcm_energy", "glcm_correlation", "laplacian_var",
    "area_ratio", "aspect_ratio", "circularity", "solidity", "extent",
]

CLASS_METADATA = {
    0: {
        "name": "Bushy Stunt Leaf",
        "display": "Bushy Stunt Leaf",
        "condition_name": "Virus Kerdil pada Daun (Bushy Stunt Leaf)",
        "organ": "Daun",
        "status": "Berpenyakit",
        "description": (
            "Daun menunjukkan pola warna dan bentuk yang menyerupai gejala infeksi "
            "virus kerdil (Tomato Bushy Stunt)."
        ),
        "recommendation": (
            "Tandai atau pisahkan tanaman yang bergejala, jaga kebersihan alat tanam, "
            "dan konsultasikan dengan penyuluh pertanian untuk penanganan lanjutan."
        ),
    },
    1: {
        "name": "Early Blight Leaf",
        "display": "Early Blight Leaf",
        "condition_name": "Bercak Kering / Hawar Awal Daun (Early Blight Leaf)",
        "organ": "Daun",
        "status": "Berpenyakit",
        "description": (
            "Terdeteksi pola bercak gelap atau kecokelatan pada daun yang umum muncul "
            "pada gejala hawar awal (Early Blight)."
        ),
        "recommendation": (
            "Pangkas daun yang bergejala parah, hindari penyiraman langsung ke permukaan "
            "daun agar kelembapan terkendali, dan pantau penyebaran ke daun lainnya."
        ),
    },
    2: {
        "name": "Healthy Fruits",
        "display": "Healthy Fruit",
        "condition_name": "Buah Tomat Sehat (Healthy Fruit)",
        "organ": "Buah",
        "status": "Sehat",
        "description": (
            "Permukaan buah tomat terlihat cerah dan merata tanpa indikasi bercak "
            "penyakit yang menonjol."
        ),
        "recommendation": (
            "Buah tampak sehat. Lanjutkan perawatan rutin, pemupukan seimbang, "
            "dan pemantauan kondisi tanaman secara berkala."
        ),
    },
    3: {
        "name": "Healthy Leaf",
        "display": "Healthy Leaf",
        "condition_name": "Daun Tomat Sehat (Healthy Leaf)",
        "organ": "Daun",
        "status": "Sehat",
        "description": (
            "Warna dan tekstur daun tampak hijau segar tanpa indikasi bercak nekrosis "
            "atau penggulungan abnormal."
        ),
        "recommendation": (
            "Daun tampak sehat. Pertahankan pola penyiraman, nutrisi, dan sirkulasi "
            "udara yang baik di sekitar tanaman."
        ),
    },
    4: {
        "name": "Late Blight Leaf",
        "display": "Late Blight Leaf",
        "condition_name": "Hawar Daun (Late Blight Leaf)",
        "organ": "Daun",
        "status": "Berpenyakit",
        "description": (
            "Daun menunjukkan perubahan warna gelap dan bercak yang menyerupai gejala "
            "hawar daun (Late Blight)."
        ),
        "recommendation": (
            "Segera periksa tanaman di sekitarnya karena hawar daun cepat menyebar di "
            "lingkungan lembap, singkirkan daun terinfeksi, dan minta saran penyuluh pertanian."
        ),
    },
    5: {
        "name": "Leaf Curl Leaf",
        "display": "Leaf Curl Leaf",
        "condition_name": "Virus Keriting Daun (Leaf Curl Leaf)",
        "organ": "Daun",
        "status": "Berpenyakit",
        "description": (
            "Bentuk dan tekstur daun tampak menggulung atau mengeriting menyerupai "
            "gejala virus keriting daun (Leaf Curl)."
        ),
        "recommendation": (
            "Periksa keberadaan hama vektor (seperti kutu kebul) di balik daun, pisahkan "
            "tanaman bergejala berat, dan lakukan pengendalian hama terpadu."
        ),
    },
    6: {
        "name": "Target Spot Fruits",
        "display": "Target Spot Fruit",
        "condition_name": "Bercak Target pada Buah (Target Spot Fruit)",
        "organ": "Buah",
        "status": "Berpenyakit",
        "description": (
            "Permukaan buah menunjukkan pola bercak atau lekukan gelap yang menyerupai "
            "gejala bercak target (Target Spot)."
        ),
        "recommendation": (
            "Pisahkan buah yang bergejala agar tidak menular ke buah sehat, jaga kebersihan "
            "area tanam, dan periksa juga kondisi daun pada tanaman yang sama."
        ),
    },
}


def get_confidence_level(confidence: float) -> dict:
    """Mengelompokkan skor keyakinan (0-100) ke tingkat kualitatif untuk UI."""
    if confidence >= 80.0:
        return {
            "level": "Tinggi",
            "tone": "high",
            "note": "Ciri visual pada foto cocok kuat dengan kategori ini.",
        }
    if confidence >= 50.0:
        return {
            "level": "Sedang",
            "tone": "medium",
            "note": "Ciri visual cukup cocok; foto dengan cahaya lebih jelas dapat membantu memastikan.",
        }
    return {
        "level": "Rendah",
        "tone": "low",
        "note": "Keyakinan masih rendah; disarankan memeriksa tanaman langsung atau mengunggah foto yang lebih jelas.",
    }


def load_artifacts(
    model_path: Path = MODELS_DIR / "best_model.pkl",
    scaler_path: Path = MODELS_DIR / "scaler.pkl",
):
    """Memuat model Random Forest terbaik dan StandardScaler."""
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def open_rgb_image(image_source) -> Image.Image:
    """Membuka file gambar/bytes/PIL Image ke RGB dengan koreksi orientasi EXIF."""
    if isinstance(image_source, Image.Image):
        img = image_source
    elif isinstance(image_source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image_source))
    elif hasattr(image_source, "getvalue"):
        img = Image.open(io.BytesIO(image_source.getvalue()))
    else:
        img = Image.open(image_source)

    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def prepare_rgb_image(image_input, target_size=(256, 256)) -> tuple[np.ndarray, np.ndarray]:
    """Mengubah PIL Image / array menjadi citra RGB asli dan versi resize 256x256."""
    if isinstance(image_input, Image.Image):
        img_rgb = np.array(ImageOps.exif_transpose(image_input).convert("RGB"))
    else:
        img_rgb = np.asarray(image_input)
        if img_rgb.ndim == 2:
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2RGB)
        elif img_rgb.shape[2] == 4:
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_RGBA2RGB)

    img_resized = cv2.resize(img_rgb, target_size, interpolation=cv2.INTER_AREA)
    return img_rgb, img_resized


def segment_tomato(img_rgb: np.ndarray):
    """Segmentasi objek tomat dari latar belakang menggunakan CIELAB + Otsu + morfologi."""
    img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    top = img_lab[:10, :, :].reshape(-1, 3)
    bottom = img_lab[-10:, :, :].reshape(-1, 3)
    left = img_lab[:, :10, :].reshape(-1, 3)
    right = img_lab[:, -10:, :].reshape(-1, 3)
    bg_color = np.median(np.vstack([top, bottom, left, right]), axis=0)

    dL = img_lab[:, :, 0] - bg_color[0]
    dA = img_lab[:, :, 1] - bg_color[1]
    dB = img_lab[:, :, 2] - bg_color[2]
    color_dist = np.sqrt(0.15 * (dL ** 2) + 1.5 * (dA ** 2) + 1.5 * (dB ** 2))

    dist_norm = cv2.normalize(color_dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    dist_blur = cv2.GaussianBlur(dist_norm, (5, 5), 0)
    _, mask_awal = cv2.threshold(dist_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask_morph = cv2.morphologyEx(mask_awal, cv2.MORPH_OPEN, kernel_open)
    mask_morph = cv2.morphologyEx(mask_morph, cv2.MORPH_CLOSE, kernel_close)

    contours, _ = cv2.findContours(mask_morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_bersih = np.zeros_like(mask_morph)
    largest = None
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask_bersih, [largest], -1, 255, thickness=cv2.FILLED)

    seg_rgb = cv2.bitwise_and(img_rgb, img_rgb, mask=mask_bersih)
    return seg_rgb, mask_bersih, largest


def _compute_glcm_features(gray_q: np.ndarray, levels: int = 32) -> dict[str, float]:
    """Menghitung 5 fitur GLCM (pakai scikit-image jika tersedia, atau fallback NumPy)."""
    distances = [1, 3]
    angles = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    if HAS_SKIMAGE:
        glcm = _sk_graycomatrix(
            gray_q,
            distances=distances,
            angles=angles,
            levels=levels,
            symmetric=True,
            normed=True,
        )
        return {
            f"glcm_{prop}": float(_sk_graycoprops(glcm, prop).mean())
            for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
        }

    # Fallback pure-NumPy yang ekuivalen dengan graycomatrix(..., symmetric=True, normed=True)
    h, w = gray_q.shape
    ii, jj = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    diff = ii - jj
    abs_diff = np.abs(diff)
    sq_diff = diff ** 2

    results = {k: [] for k in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]}

    for dist in distances:
        for angle in angles:
            dr = int(round(np.sin(angle) * dist))
            dc = int(round(np.cos(angle) * dist))

            r_start = max(0, -dr)
            r_end = min(h, h - dr)
            c_start = max(0, -dc)
            c_end = min(w, w - dc)

            if r_end <= r_start or c_end <= c_start:
                continue

            src = gray_q[r_start:r_end, c_start:c_end].ravel()
            dst = gray_q[r_start + dr:r_end + dr, c_start + dc:c_end + dc].ravel()

            mat = np.bincount(src.astype(np.int64) * levels + dst.astype(np.int64), minlength=levels * levels)
            P = mat.reshape((levels, levels)).astype(np.float64)
            P = P + P.T
            total = P.sum()
            if total > 0:
                P /= total

            results["contrast"].append(float(np.sum(sq_diff * P)))
            results["dissimilarity"].append(float(np.sum(abs_diff * P)))
            results["homogeneity"].append(float(np.sum(P / (1.0 + sq_diff))))
            results["energy"].append(float(np.sqrt(np.sum(P ** 2))))

            mu_i = np.sum(ii * P)
            mu_j = np.sum(jj * P)
            var_i = np.sum(((ii - mu_i) ** 2) * P)
            var_j = np.sum(((jj - mu_j) ** 2) * P)
            denom = np.sqrt(var_i * var_j)
            if denom > 0:
                corr = float(np.sum(((ii - mu_i) * (jj - mu_j)) * P) / denom)
            else:
                corr = 1.0
            results["correlation"].append(corr)

    return {
        f"glcm_{prop}": float(np.mean(vals)) if vals else 0.0
        for prop, vals in results.items()
    }


def extract_features_from_rgb(img_256: np.ndarray) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Mengekstrak 35 fitur (Warna, Tekstur GLCM/Laplacian, Bentuk) dari citra 256x256 RGB."""
    seg_rgb, mask, largest = segment_tomato(img_256)

    img_hsv = cv2.cvtColor(img_256, cv2.COLOR_RGB2HSV)
    img_lab = cv2.cvtColor(img_256, cv2.COLOR_RGB2LAB)

    obj_bool = mask > 0
    glare_bool = (img_hsv[:, :, 2] > 235) & (img_hsv[:, :, 1] < 35)
    valid_color = obj_bool & (~glare_bool)
    if np.sum(valid_color) < 20:
        valid_color = obj_bool

    feats: dict[str, float] = {}

    if np.sum(valid_color) == 0:
        return {name: 0.0 for name in FEATURE_NAMES}, seg_rgb, mask

    # 1. Fitur Warna: Mean & Std RGB, HSV, LAB (18 fitur)
    for space_img, names in [
        (img_256, ["R", "G", "B"]),
        (img_hsv, ["H", "S", "V"]),
        (img_lab, ["L", "A", "B_lab"]),
    ]:
        pixels = space_img[valid_color]
        for ch_idx, ch_name in enumerate(names):
            vals = pixels[:, ch_idx]
            feats[f"{ch_name}_mean"] = float(np.mean(vals))
            feats[f"{ch_name}_std"] = float(np.std(vals))

    # 2. Fitur Warna Spesifik Penyakit & Kuantil (6 fitur)
    hsv_pix = img_hsv[valid_color]
    lab_pix = img_lab[valid_color]
    H, S, V = hsv_pix[:, 0], hsv_pix[:, 1], hsv_pix[:, 2]
    n_pix = len(H) + 1e-6

    feats["ratio_green"] = float(np.sum((H >= 35) & (H <= 85) & (S > 40) & (V > 40)) / n_pix)
    feats["ratio_yellow"] = float(np.sum((H >= 18) & (H < 35) & (S > 40)) / n_pix)
    feats["ratio_brown_dark"] = float(np.sum(((H < 20) & (V < 140)) | (V < 75)) / n_pix)
    feats["ratio_red"] = float(np.sum(((H <= 15) | (H >= 165)) & (S > 70) & (V > 70)) / n_pix)
    feats["L_q10"] = float(np.percentile(lab_pix[:, 0], 10))
    feats["A_q90"] = float(np.percentile(lab_pix[:, 1], 90))

    # 3. Fitur Tekstur: GLCM (5 fitur) + Laplacian Variance (1 fitur)
    gray = cv2.cvtColor(seg_rgb, cv2.COLOR_RGB2GRAY)
    if largest is not None:
        x, y, w, h = cv2.boundingRect(largest)
        gray_crop = gray[y : y + h, x : x + w]
        mask_crop = mask[y : y + h, x : x + w]
    else:
        gray_crop, mask_crop = gray, mask

    gray_q = (gray_crop // 8).astype(np.uint8)
    feats.update(_compute_glcm_features(gray_q, levels=32))

    lap = cv2.Laplacian(gray_crop, cv2.CV_64F)
    feats["laplacian_var"] = float(np.var(lap[mask_crop > 0])) if np.sum(mask_crop > 0) > 0 else 0.0

    # 4. Fitur Bentuk / Shape (5 fitur)
    if largest is not None:
        area = cv2.contourArea(largest)
        perimeter = cv2.arcLength(largest, True)
        hull_area = cv2.contourArea(cv2.convexHull(largest))
        _, (rw, rh), _ = cv2.minAreaRect(largest)
        short_s, long_s = min(rw, rh), max(rw, rh)
        _, _, w, h = cv2.boundingRect(largest)

        feats["area_ratio"] = float(area / (256 * 256))
        feats["aspect_ratio"] = float(long_s / (short_s + 1e-6))
        feats["circularity"] = float((4 * np.pi * area) / (perimeter ** 2 + 1e-6))
        feats["solidity"] = float(area / (hull_area + 1e-6))
        feats["extent"] = float(area / (w * h + 1e-6))
    else:
        for k in ["area_ratio", "aspect_ratio", "circularity", "solidity", "extent"]:
            feats[k] = 0.0

    ordered_feats = {name: feats[name] for name in FEATURE_NAMES}
    return ordered_feats, seg_rgb, mask


def predict_from_features(features_dict: dict[str, float], model, scaler):
    """Melakukan scaling 35 fitur dan menghasilkan prediksi kelas serta probabilitas."""
    raw_df = pd.DataFrame([[features_dict[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
    scaled_df = pd.DataFrame(scaler.transform(raw_df), columns=FEATURE_NAMES)

    pred_id = int(model.predict(scaled_df)[0])
    proba = model.predict_proba(scaled_df)[0]
    class_ids = [int(c) for c in getattr(model, "classes_", range(len(proba)))]
    proba_map = {cls_id: float(prob) for cls_id, prob in zip(class_ids, proba)}

    proba_rows = []
    for cls_id, prob in proba_map.items():
        meta = CLASS_METADATA[cls_id]
        proba_rows.append({
            "y": cls_id,
            "Kelas": meta["name"],
            "Deskripsi": meta["display"],
            "Organ": meta["organ"],
            "Status": meta["status"],
            "Probabilitas (%)": float(prob * 100.0),
        })

    proba_df = pd.DataFrame(proba_rows).sort_values("Probabilitas (%)", ascending=False).reset_index(drop=True)
    confidence = float(proba_map[pred_id] * 100.0)
    return pred_id, CLASS_METADATA[pred_id], confidence, proba_df


def classify_tomato_image(
    image,
    model,
    scaler,
    max_size_bytes: int = MAX_IMAGE_SIZE_BYTES,
    min_object_ratio: float = MIN_OBJECT_RATIO_PERCENT,
    min_confidence: float = MIN_CONFIDENCE_PERCENT,
) -> dict:
    """Antarmuka utama Backend sesuai PRD: menerima parameter `image` dan mengembalikan hasil siap tampil."""
    if image is None:
        return {
            "ok": False,
            "error": "Tidak ada foto yang dikirim. Silakan unggah foto daun atau buah tomat.",
        }

    # Validasi ukuran file bila input berupa bytes atau UploadedFile
    raw_bytes = None
    if isinstance(image, (bytes, bytearray)):
        raw_bytes = bytes(image)
    elif hasattr(image, "getvalue"):
        raw_bytes = image.getvalue()

    if raw_bytes is not None and len(raw_bytes) > max_size_bytes:
        return {
            "ok": False,
            "error": "Ukuran foto melebihi batas maksimal 5 MB. Unggah ulang foto dengan ukuran lebih kecil.",
        }

    try:
        pil_img = open_rgb_image(raw_bytes if raw_bytes is not None else image)
    except (UnidentifiedImageError, OSError, ValueError):
        return {
            "ok": False,
            "error": "Foto gagal diproses atau format tidak valid. Unggah ulang foto JPG, JPEG, atau PNG yang lebih jelas.",
        }

    _, img_256 = prepare_rgb_image(pil_img, target_size=(256, 256))
    features, segmented_rgb, mask = extract_features_from_rgb(img_256)
    object_ratio = float((mask > 0).sum() / mask.size * 100.0)

    if object_ratio < min_object_ratio:
        return {
            "ok": False,
            "error": "Objek daun atau buah tomat tidak dikenali. Unggah ulang foto yang lebih jelas dengan latar kontras.",
        }

    pred_id, meta, confidence, proba_df = predict_from_features(features, model, scaler)
    confidence_clamped = float(max(0.0, min(100.0, confidence)))

    if confidence_clamped < min_confidence:
        return {
            "ok": False,
            "error": "Kondisi tomat pada foto belum dapat dikenali dengan pasti. Silakan unggah ulang foto yang lebih jelas.",
        }

    top3 = []
    for row in proba_df.head(3).to_dict("records"):
        cid = int(row["y"])
        cmeta = CLASS_METADATA[cid]
        top3.append({
            "class_id": cid,
            "condition_name": cmeta["condition_name"],
            "model_label": cmeta["name"],
            "probability": float(max(0.0, min(100.0, row["Probabilitas (%)"]))),
        })

    return {
        "ok": True,
        "error": None,
        "class_id": pred_id,
        "condition_name": meta["condition_name"],
        "confidence": confidence_clamped,
        "confidence_level": get_confidence_level(confidence_clamped),
        "description": meta["description"],
        "recommendation": meta["recommendation"],
        "model_label": meta["name"],
        "organ": meta["organ"],
        "status": meta["status"],
        "object_ratio": object_ratio,
        "image_256": img_256,
        "segmented_rgb": segmented_rgb,
        "top3": top3,
        "probabilities": proba_df,
    }
