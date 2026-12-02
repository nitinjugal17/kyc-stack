import gc
import os
import time
import math
import ctypes
import base64
import asyncio
import threading
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from itertools import combinations

warnings.filterwarnings(
    "ignore",
    message=r".*`estimate` is deprecated.*",
    category=FutureWarning,
    module=r"insightface\.utils\.face_align",
)
import cv2
import httpx
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from insightface.app import FaceAnalysis
from insightface.utils import face_align

BASE_DIR = Path(__file__).resolve().parent
WEB_UI_DIR = BASE_DIR.parent / "web-ui"

_env_file = BASE_DIR / ".env"
if _env_file.is_file():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _k, _v = _line.split("=", 1)
        os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

DEFAULT_COMPREFACE_KEY = os.getenv("COMPREFACE_API_KEY", "").strip()
COMPREFACE_VERIFY_URL = os.getenv(
    "COMPREFACE_VERIFY_URL", "http://localhost:8000/api/v1/verification/verify"
).strip()

@asynccontextmanager
async def _app_lifespan(app_instance: FastAPI):
    yield
    with _audit_jobs_lock:
        _AUDIT_JOBS.clear()
    reclaim_process_memory(trim_os_working_set=True)


app = FastAPI(title="Industrial 12-Zone FISWG & Dual-Mode KYC Engine", lifespan=_app_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_UI_DIR)), name="static")

providers = [
    ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}),
    "CPUExecutionProvider",
]

# Initialize at proven 640x640 baseline
detector = FaceAnalysis(
    name="buffalo_l",
    allowed_modules=["detection", "landmark_2d_106", "genderage"],
    providers=providers,
)
detector.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.35)
_detector_lock = threading.Lock()
_audit_jobs_lock = threading.Lock()
_AUDIT_JOBS: dict[str, dict] = {}


def _prune_audit_jobs_locked(now: float | None = None) -> None:
    t = now if now is not None else time.time()
    stale = [
        k
        for k, v in _AUDIT_JOBS.items()
        if (t - v.get("updated_at", t)) > (90 if v.get("done") else 300)
    ]
    for k in stale:
        _AUDIT_JOBS.pop(k, None)
    if len(_AUDIT_JOBS) > 24:
        oldest = sorted(_AUDIT_JOBS.items(), key=lambda kv: kv[1].get("updated_at", 0.0))
        for k, _ in oldest[: len(_AUDIT_JOBS) - 24]:
            _AUDIT_JOBS.pop(k, None)


def reclaim_process_memory(trim_os_working_set: bool = True) -> None:
    """
    Reclaims Python cyclic/arena memory, prunes completed job logs, and on Windows
    trims the process working set so freed OpenCV/NumPy/ONNX buffers return to the OS.
    """
    with _audit_jobs_lock:
        _prune_audit_jobs_locked()
    gc.collect(2)
    if trim_os_working_set and os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetProcessWorkingSetSize.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
            ]
            k32.SetProcessWorkingSetSize.restype = ctypes.c_int
            handle = k32.GetCurrentProcess()
            k32.SetProcessWorkingSetSize(
                handle,
                ctypes.c_size_t(-1),
                ctypes.c_size_t(-1),
            )
        except Exception:
            pass


def _log_job(job_id: str, stage: str, message: str) -> None:
    if not job_id:
        return
    now = time.time()
    ts = time.strftime("%H:%M:%S")
    with _audit_jobs_lock:
        _prune_audit_jobs_locked(now)
        job = _AUDIT_JOBS.setdefault(
            job_id, {"stage": stage, "logs": [], "done": False, "cancelled": False, "updated_at": now}
        )
        job["stage"] = stage
        job["updated_at"] = now
        job["logs"].append(f"[{ts}] [{stage}] {message}")
        if len(job["logs"]) > 80:
            job["logs"] = job["logs"][-80:]


def _is_job_cancelled(job_id: str) -> bool:
    if not job_id:
        return False
    with _audit_jobs_lock:
        return bool(_AUDIT_JOBS.get(job_id, {}).get("cancelled", False))

adaface_session = ort.InferenceSession(
    str(BASE_DIR / "models" / "adaface_ir50_webface4m.onnx"), providers=providers
)
adaface_input = adaface_session.get_inputs()[0].name

liveness_session = ort.InferenceSession(
    str(BASE_DIR / "models" / "minifasnet_v2_80x80.onnx"), providers=providers
)
liveness_input = liveness_session.get_inputs()[0].name

def _load_optional_onnx_session(filename: str):
    model_path = BASE_DIR / "models" / filename
    if not model_path.exists():
        return None, None
    try:
        sess = ort.InferenceSession(str(model_path), providers=providers)
        return sess, sess.get_inputs()[0].name
    except Exception:
        return None, None


gfpgan_session, gfpgan_input = _load_optional_onnx_session("GFPGANv1.4.onnx")
realesrgan_session, realesrgan_input = _load_optional_onnx_session("real_esrgan_x4.onnx")
swinir_session, swinir_input = _load_optional_onnx_session("swinir.onnx")
invsr_session, invsr_input = _load_optional_onnx_session("invsr.onnx")
zero_dce_session, zero_dce_input = _load_optional_onnx_session("zero_dce.onnx")


# =====================================================================
# 0. JSON SERIALIZATION SANITIZER (PREVENTS numpy.bool_ / float32 ERRORS)
# =====================================================================

def to_python_native(obj):
    """Recursively converts numpy scalars/arrays into JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): to_python_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python_native(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# =====================================================================
# 1. 3-TIER PROGRESSIVE DETECTION, ALIGNED GFPGAN & RESTORATION PIPELINE
# =====================================================================

def compute_eye_roll_deg(kps: np.ndarray) -> float:
    dx = float(kps[1][0] - kps[0][0])
    dy = float(kps[1][1] - kps[0][1])
    return math.degrees(math.atan2(dy, dx))


def always_on_forensic_restore(
    bgr_img: np.ndarray, fg_mask: np.ndarray | None = None
) -> tuple[np.ndarray, list[str]]:
    """
    Foreground-only color grading, specular glare suppression, wide adaptive exposure
    recovery (for dark and extra-bright images), and natural contrast/chroma richness
    strictly inside fg_mask so facial details and texture remain intact.
    """
    steps = []
    working = bgr_img.copy()
    fg_bool = (fg_mask > 128) if fg_mask is not None else None

    hsv = cv2.cvtColor(working, cv2.COLOR_BGR2HSV)
    _, s_ch, v_ch = cv2.split(hsv)

    # Step 1: Soft highlight shoulder roll-off strictly inside foreground (never inpaints/smudges)
    v_f = v_ch.astype(np.float32)
    hi_mask = v_f > 232.0
    if fg_bool is not None:
        hi_mask = hi_mask & fg_bool
    if np.count_nonzero(hi_mask) >= 16:
        hsv_f = hsv.astype(np.float32)
        hsv_f[:, :, 2][hi_mask] = 232.0 + (v_f[hi_mask] - 232.0) * 0.35
        rolled = cv2.cvtColor(np.clip(hsv_f, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        if fg_bool is not None:
            working[fg_bool] = rolled[fg_bool]
        else:
            working = rolled
        steps.append("SOFT_HIGHLIGHT_ROLLOFF")

    # Step 2: Skin-preserving White Balance computed strictly on foreground face pixels
    img_f = working.astype(np.float32)
    valid_mask = (v_ch >= 22) & (v_ch <= 242)
    if fg_bool is not None:
        valid_mask = valid_mask & fg_bool
    if np.count_nonzero(valid_mask) >= 64:
        valid_px = img_f[valid_mask]
        avg_b, avg_g, avg_r = np.mean(valid_px, axis=0)
    else:
        avg_b, avg_g, avg_r = np.mean(img_f, axis=(0, 1))
    avg_gray = (avg_b + avg_g + avg_r) / 3.0 + 1e-6
    gain_b = float(np.clip(avg_gray / (avg_b + 1e-6), 0.78, 1.30))
    gain_g = float(np.clip(avg_gray / (avg_g + 1e-6), 0.78, 1.30))
    gain_r = float(np.clip(avg_gray / (avg_r + 1e-6), 0.78, 1.30))
    img_f[:, :, 0] *= gain_b
    img_f[:, :, 1] *= gain_g
    img_f[:, :, 2] *= gain_r
    balanced = np.clip(img_f, 0, 255).astype(np.uint8)
    if fg_bool is not None:
        working[fg_bool] = balanced[fg_bool]
    else:
        working = balanced
    steps.append("SKIN_SAFE_WHITE_BALANCE")

    # Step 3: Foreground-only Wide Adaptive Exposure Gamma (recovers dark & extra-bright faces)
    gray_img = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    exp_mask = gray_img >= 18
    if fg_bool is not None:
        exp_mask = exp_mask & fg_bool
    fg_vals = gray_img[exp_mask] if np.count_nonzero(exp_mask) >= 64 else gray_img.reshape(-1)
    gray_luma = float(np.mean(fg_vals))
    target_luma = 126.0
    if gray_luma < 96.0 or gray_luma > 158.0:
        gamma = float(
            np.clip(
                math.log(target_luma / 255.0)
                / math.log(max(16.0, min(240.0, gray_luma)) / 255.0),
                0.72,
                1.42,
            )
        )
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        gamma_img = cv2.LUT(working, lut)
        if fg_bool is not None:
            working[fg_bool] = gamma_img[fg_bool]
        else:
            working = gamma_img
        steps.append(f"AUTO_EXPOSURE_GAMMA_{round(gamma, 2)}")

    # Step 4: Foreground-only Contrast & Color Grading (never washed out, texture & AdaFace-safe)
    lab = cv2.cvtColor(working, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.22, tileGridSize=(6, 6))
    l_clahe = clahe.apply(l_chan)
    l_mix = cv2.addWeighted(l_clahe, 0.55, l_chan, 0.45, 0)
    a_rich = np.clip((a_chan.astype(np.float32) - 128.0) * 1.08 + 128.0, 0, 255).astype(np.uint8)
    b_rich = np.clip((b_chan.astype(np.float32) - 128.0) * 1.08 + 128.0, 0, 255).astype(np.uint8)
    recovered = cv2.cvtColor(cv2.merge((l_mix, a_rich, b_rich)), cv2.COLOR_LAB2BGR)
    if fg_bool is not None:
        working[fg_bool] = recovered[fg_bool]
    else:
        working = recovered
    steps.append("LAB_NATURAL_CONTRAST_AND_COLOR_GRADING")

    return working, steps


def _run_detector_at_scale(
    image: np.ndarray, det_size: tuple[int, int], thresh: float, min_box_px: int
):
    detector.prepare(ctx_id=0, det_size=det_size, det_thresh=thresh)
    valid = []
    for f in detector.get(image):
        bw = float(f.bbox[2] - f.bbox[0])
        bh = float(f.bbox[3] - f.bbox[1])
        if float(f.det_score) >= thresh and bw >= min_box_px and bh >= min_box_px:
            valid.append(f)
    return valid


def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(1.0, float(box_a[2] - box_a[0]) * float(box_a[3] - box_a[1]))
    area_b = max(1.0, float(box_b[2] - box_b[0]) * float(box_b[3] - box_b[1]))
    return inter / (area_a + area_b - inter + 1e-6)


def detect_faces_upright_smart(
    img: np.ndarray, min_faces: int = 1, min_box_px: int = 18, find_all_faces: bool = False
):
    with _detector_lock:
        return _detect_faces_upright_smart_unlocked(
            img, min_faces=min_faces, min_box_px=min_box_px, find_all_faces=find_all_faces
        )


def _map_face_from_crop(face_obj, crop_x0: int, crop_y0: int, scale_f: float):
    """Maps a detected InsightFace object from zoomed-crop coordinates back to full-image space."""
    face_obj.bbox = face_obj.bbox.copy()
    face_obj.bbox[0::2] = (face_obj.bbox[0::2] / scale_f) + crop_x0
    face_obj.bbox[1::2] = (face_obj.bbox[1::2] / scale_f) + crop_y0
    if getattr(face_obj, "kps", None) is not None:
        face_obj.kps = face_obj.kps.copy()
        face_obj.kps[:, 0] = (face_obj.kps[:, 0] / scale_f) + crop_x0
        face_obj.kps[:, 1] = (face_obj.kps[:, 1] / scale_f) + crop_y0
    if getattr(face_obj, "landmark_2d_106", None) is not None:
        face_obj.landmark_2d_106 = face_obj.landmark_2d_106.copy()
        face_obj.landmark_2d_106[:, 0] = (face_obj.landmark_2d_106[:, 0] / scale_f) + crop_x0
        face_obj.landmark_2d_106[:, 1] = (face_obj.landmark_2d_106[:, 1] / scale_f) + crop_y0
    return face_obj


def _detect_faces_upright_smart_unlocked(
    img: np.ndarray, min_faces: int = 1, min_box_px: int = 18, find_all_faces: bool = False
):
    """
    Progressive 4-tier upright face detector:
    - Tier 1: Proven 640x640 scan across 0/90/270/180 deg.
    - Tier 2: Multi-scale fallback (960x960 for tiny IDs, 480x480 for oversized close-ups).
    - Tier 3: Primary-face masking + contrast-boosted secondary search if 1 face was found
              but min_faces=2 is required (rescues faint/glare-washed ID card portraits).
    - Tier 4: Overlapping Crop + Lanczos Zoom + Forensic Enhance tiles to rescue tiny
              full-body / distant / low-res faces and map all of them back to full-image space.
    """
    candidates = []
    for angle, rot_code in [
        (0, None),
        (90, cv2.ROTATE_90_CLOCKWISE),
        (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
        (180, cv2.ROTATE_180),
    ]:
        rotated = img if rot_code is None else cv2.rotate(img, rot_code)
        faces = _run_detector_at_scale(rotated, (640, 640), 0.35, min_box_px)
        if not faces:
            continue

        upright_scores = []
        for f in faces:
            roll = abs(compute_eye_roll_deg(f.kps))
            bw = float(f.bbox[2] - f.bbox[0])
            bh = float(f.bbox[3] - f.bbox[1])
            portrait_bonus = 1.0 if bh >= bw * 0.80 else 0.45
            upright_scores.append(max(0.1, (90.0 - min(roll, 90.0)) / 90.0) * portrait_bonus)

        mean_upright = float(np.mean(upright_scores))
        mean_conf = float(np.mean([float(f.det_score) for f in faces]))
        rank_score = (int(len(faces) >= min_faces) * 10.0) + (mean_upright * 3.0) + mean_conf
        candidates.append((rank_score, rotated, faces, angle))

    if not candidates:
        enhanced_full, _ = always_on_forensic_restore(img)
        fallback_faces = _run_detector_at_scale(enhanced_full, (640, 640), 0.25, 16)
        detector.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.35)
        return img, fallback_faces, 0

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_img, best_faces, best_angle = candidates[0]

    # Tier 2: Multi-scale fallback on the upright image
    if find_all_faces or len(best_faces) < min_faces:
        for alt_size in [(960, 960), (480, 480)]:
            alt_faces = _run_detector_at_scale(best_img, alt_size, 0.30, 16)
            for af in alt_faces:
                if all(_iou(af.bbox, ef.bbox) < 0.35 for ef in best_faces):
                    best_faces.append(af)
            if not find_all_faces and len(best_faces) >= min_faces:
                break

    # Tier 3: Mask already-found primary faces + enhance contrast to rescue faint faces
    if (find_all_faces or len(best_faces) < min_faces) and len(best_faces) >= 1:
        masked_img, _ = always_on_forensic_restore(best_img)
        h, w = masked_img.shape[:2]
        for ef in best_faces:
            x1, y1, x2, y2 = ef.bbox[:4].astype(int)
            pad_x = int((x2 - x1) * 0.15)
            pad_y = int((y2 - y1) * 0.15)
            masked_img[
                max(0, y1 - pad_y) : min(h, y2 + pad_y),
                max(0, x1 - pad_x) : min(w, x2 + pad_x),
            ] = 128

        # Also test a gamma-brightened variant if the masked scene is dark (backlit/shadow faces)
        luma = float(np.mean(cv2.cvtColor(masked_img, cv2.COLOR_BGR2GRAY)))
        rescue_variants = [masked_img]
        if luma < 110.0:
            lut_bright = np.array([((i / 255.0) ** 0.62) * 255.0 for i in range(256)], dtype=np.uint8)
            rescue_variants.append(cv2.LUT(masked_img, lut_bright))

        for var_img in rescue_variants:
            for rescue_size in [(640, 640), (960, 960)]:
                rescued = _run_detector_at_scale(var_img, rescue_size, 0.25, 16)
                for rf in rescued:
                    if all(_iou(rf.bbox, ef.bbox) < 0.35 for ef in best_faces):
                        best_faces.append(rf)
                if not find_all_faces and len(best_faces) >= min_faces:
                    break
            if not find_all_faces and len(best_faces) >= min_faces:
                break

    # Tier 4: Crop + Lanczos Zoom + Forensic Enhance across overlapping regions
    if find_all_faces or len(best_faces) < min_faces:
        h, w = best_img.shape[:2]
        masked_zoom_src = best_img.copy()
        for ef in best_faces:
            x1, y1, x2, y2 = ef.bbox[:4].astype(int)
            pad_x = int((x2 - x1) * 0.12)
            pad_y = int((y2 - y1) * 0.12)
            masked_zoom_src[
                max(0, y1 - pad_y) : min(h, y2 + pad_y),
                max(0, x1 - pad_x) : min(w, x2 + pad_x),
            ] = 128

        # Build overlapping half-panes and 2x2 grid tiles
        half_w, half_h = max(16, int(w * 0.56)), max(16, int(h * 0.56))
        tiles = [
            (0, 0, half_w, h),                  # Left pane (e.g., ID / full-body photo)
            (max(0, w - half_w), 0, w, h),      # Right pane
            (0, 0, w, half_h),                  # Top pane
            (0, max(0, h - half_h), w, h),      # Bottom pane
            (0, 0, half_w, half_h),             # Top-left quadrant
            (max(0, w - half_w), 0, w, half_h), # Top-right quadrant
            (0, max(0, h - half_h), half_w, h), # Bottom-left quadrant
            (max(0, w - half_w), max(0, h - half_h), w, h),  # Bottom-right quadrant
        ]

        for tx1, ty1, tx2, ty2 in tiles:
            crop = masked_zoom_src[ty1:ty2, tx1:tx2]
            ch, cw = crop.shape[:2]
            if ch < 16 or cw < 16:
                continue
            scale_f = min(6.0, max(2.0, 640.0 / float(min(cw, ch))))
            zoom_w, zoom_h = int(round(cw * scale_f)), int(round(ch * scale_f))
            zoomed = cv2.resize(crop, (zoom_w, zoom_h), interpolation=cv2.INTER_LANCZOS4)
            zoomed, _ = always_on_forensic_restore(zoomed)
            blur_z = cv2.GaussianBlur(zoomed, (0, 0), 1.0)
            zoomed = cv2.addWeighted(zoomed, 1.35, blur_z, -0.35, 0)

            tile_faces = _run_detector_at_scale(zoomed, (640, 640), 0.22, 22)
            for tf in tile_faces:
                mapped = _map_face_from_crop(tf, tx1, ty1, scale_f)
                mbw = float(mapped.bbox[2] - mapped.bbox[0])
                mbh = float(mapped.bbox[3] - mapped.bbox[1])
                if mbw < 6.0 or mbh < 6.0:
                    continue
                aspect = mbw / max(1.0, mbh)
                if aspect < 0.45 or aspect > 1.65:
                    continue
                if all(_iou(mapped.bbox, ef.bbox) < 0.30 for ef in best_faces):
                    best_faces.append(mapped)
                    # Mask newly discovered face so subsequent tiles don't duplicate
                    nx1, ny1, nx2, ny2 = mapped.bbox[:4].astype(int)
                    masked_zoom_src[max(0, ny1) : min(h, ny2), max(0, nx1) : min(w, nx2)] = 128

    detector.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.35)
    return best_img, best_faces, int(best_angle)


def restore_aligned_face_gfpgan(
    source_img: np.ndarray, face_obj, blend_weight: float = 0.60
) -> np.ndarray:
    """
    Aligns the face to GFPGAN's canonical 5-point 512x512 template before running
    GFPGANv1.4.onnx, then warps the restored face cleanly back into image space.
    """
    working = source_img.copy()
    if gfpgan_session is None:
        return working

    M = face_align.estimate_norm(face_obj.kps, image_size=512, mode="arcface")
    aligned_512 = cv2.warpAffine(working, M, (512, 512), borderValue=0.0)

    rgb_512 = cv2.cvtColor(aligned_512, cv2.COLOR_BGR2RGB).astype(np.float32)
    blob = ((rgb_512 / 255.0) - 0.5) / 0.5
    blob = np.transpose(blob, (2, 0, 1))[None, ...]

    restored_out = gfpgan_session.run(None, {gfpgan_input: blob})[0][0]
    restored_out = np.clip((restored_out * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    restored_bgr = cv2.cvtColor(np.transpose(restored_out, (1, 2, 0)), cv2.COLOR_RGB2BGR)

    blended_512 = cv2.addWeighted(
        restored_bgr, blend_weight, aligned_512, 1.0 - blend_weight, 0
    )

    mask = np.zeros((512, 512), dtype=np.float32)
    cv2.ellipse(mask, (256, 265), (195, 235), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (41, 41), 0)

    h, w = working.shape[:2]
    inv_restored = working.copy()
    cv2.warpAffine(
        blended_512,
        M,
        (w, h),
        dst=inv_restored,
        flags=cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_TRANSPARENT,
    )
    inv_mask = cv2.warpAffine(
        mask, M, (w, h), flags=cv2.WARP_INVERSE_MAP, borderValue=0.0
    )[..., None]

    composited = (inv_restored.astype(np.float32) * inv_mask) + (
        working.astype(np.float32) * (1.0 - inv_mask)
    )
    return np.clip(composited, 0, 255).astype(np.uint8)


def extract_centered_padded_patch(
    img: np.ndarray,
    cx: float,
    cy: float,
    crop_w: float,
    crop_h: float,
    border_value: tuple[int, int, int] = (12, 16, 24),
) -> np.ndarray:
    """
    Crops exact (crop_w, crop_h) centered at (cx, cy), padding out-of-bounds
    margins with a neutral constant color (never mirroring facial features).
    """
    h, w = img.shape[:2]
    cw, ch = max(4, int(round(crop_w))), max(4, int(round(crop_h)))
    x1 = int(round(cx - cw / 2.0))
    y1 = int(round(cy - ch / 2.0))
    x2 = x1 + cw
    y2 = y1 + ch

    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w)
    pad_b = max(0, y2 - h)

    if pad_l or pad_t or pad_r or pad_b:
        padded = cv2.copyMakeBorder(
            img, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=border_value
        )
        return padded[y1 + pad_t : y2 + pad_t, x1 + pad_l : x2 + pad_l].copy()
    return img[y1:y2, x1:x2].copy()


def extract_isolated_face_patch(
    source_img: np.ndarray,
    face_obj,
    all_faces: list | None = None,
    scale: float = 1.75,
    upright_roll: bool = False,
) -> tuple[np.ndarray, float, float, float]:
    """
    Crops a full, uncut face patch centered slightly above bbox center (preserving forehead/chin),
    optionally straightens in-plane head roll, and softly masks any neighboring faces so no other
    face appears in the crop.
    """
    x1, y1, x2, y2 = [float(v) for v in face_obj.bbox[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh * 0.46  # slight upward bias keeps full hair/forehead + chin uncut
    box_span = max(bw, bh) * scale

    working = source_img
    if all_faces and len(all_faces) > 1:
        working = source_img.copy()
        h, w = working.shape[:2]
        # Protect target face's core box (with small margin)
        tx1, ty1 = int(x1 - bw * 0.08), int(y1 - bh * 0.10)
        tx2, ty2 = int(x2 + bw * 0.08), int(y2 + bh * 0.08)
        for other in all_faces:
            if other is face_obj:
                continue
            ox1, oy1, ox2, oy2 = [float(v) for v in other.bbox[:4]]
            if _iou(face_obj.bbox, other.bbox) >= 0.85:
                continue
            obw, obh = max(1.0, ox2 - ox1), max(1.0, oy2 - oy1)
            mx1 = max(0, int(ox1 - obw * 0.15))
            my1 = max(0, int(oy1 - obh * 0.18))
            mx2 = min(w, int(ox2 + obw * 0.15))
            my2 = min(h, int(oy2 + obh * 0.15))
            if mx2 > mx1 and my2 > my1:
                # Mask neighboring face outside target face's protected core
                mask_other = np.zeros((h, w), dtype=np.uint8)
                mask_other[my1:my2, mx1:mx2] = 255
                mask_other[max(0, ty1):min(h, ty2), max(0, tx1):min(w, tx2)] = 0
                if np.count_nonzero(mask_other) > 0:
                    blurred = cv2.GaussianBlur(working, (35, 35), 0)
                    alpha = (cv2.GaussianBlur(mask_other, (21, 21), 0).astype(np.float32) / 255.0)[..., None]
                    bg = np.full_like(working, (12, 16, 24), dtype=np.uint8)
                    fill = cv2.addWeighted(blurred, 0.25, bg, 0.75, 0)
                    working = np.clip(working.astype(np.float32) * (1.0 - alpha) + fill.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    patch = extract_centered_padded_patch(working, cx, cy, box_span, box_span)
    if upright_roll and getattr(face_obj, "kps", None) is not None:
        roll_deg = compute_eye_roll_deg(face_obj.kps)
        if abs(roll_deg) > 10.0 and abs(roll_deg) < 55.0:
            ph, pw = patch.shape[:2]
            M_rot = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), roll_deg, 1.0)
            patch = cv2.warpAffine(patch, M_rot, (pw, ph), borderMode=cv2.BORDER_CONSTANT, borderValue=(12, 16, 24))
    return patch, cx, cy, box_span


def dossier_cut_remove_background(
    patch_bgr: np.ndarray,
    bg_color: tuple[int, int, int] = (34, 30, 26),
    face_bbox_rel: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Performs a contour-hugging Photoshop/dossier-style background removal BEFORE any
    enhancement or super-resolution is applied, using landmark/bbox-seeded GrabCut
    plus connected-component cleanup and tight edge feathering so interior facial
    textures and layers remain 100% untouched.
    """
    ph, pw = patch_bgr.shape[:2]
    if ph < 16 or pw < 16:
        full_mask = np.full((ph, pw), 255, dtype=np.uint8)
        return patch_bgr.copy(), full_mask

    if face_bbox_rel is not None:
        fx1, fy1, fx2, fy2 = face_bbox_rel
        fcx = (fx1 + fx2) * 0.5
        fcy = (fy1 + fy2) * 0.5
        fbw = max(8.0, fx2 - fx1)
        fbh = max(8.0, fy2 - fy1)
    else:
        fcx = pw * 0.50
        fcy = ph * 0.49
        fbw = pw * 0.56
        fbh = ph * 0.56

    work_max = 220.0
    g_scale = min(1.0, work_max / float(max(ph, pw)))
    gw = max(24, int(round(pw * g_scale)))
    gh = max(24, int(round(ph * g_scale)))
    if (gw, gh) != (pw, ph):
        interp = cv2.INTER_AREA if gw < pw or gh < ph else cv2.INTER_LINEAR
        small = cv2.resize(patch_bgr, (gw, gh), interpolation=interp)
    else:
        small = patch_bgr.copy()
    gh, gw = small.shape[:2]

    sx = gw / float(pw)
    sy = gh / float(ph)
    scx, scy = fcx * sx, fcy * sy
    sbw, sbh = fbw * sx, fbh * sy

    # Start with outer ring as definite background (GC_BGD) so walls/corners are sampled
    trimap = np.full((gh, gw), cv2.GC_BGD, dtype=np.uint8)
    # Probable background envelope around head/hair/shoulders
    cv2.ellipse(
        trimap,
        (int(round(scx)), int(round(scy + sbh * 0.06))),
        (max(6, int(round(sbw * 0.72))), max(6, int(round(sbh * 0.86)))),
        0,
        0,
        360,
        int(cv2.GC_PR_BGD),
        -1,
    )
    # Keep top/left/right outer border strictly definite background AFTER ellipse
    trimap[: max(3, int(round(gh * 0.08))), :] = cv2.GC_BGD
    trimap[:, : max(2, int(round(gw * 0.04)))] = cv2.GC_BGD
    trimap[:, gw - max(2, int(round(gw * 0.04))) :] = cv2.GC_BGD

    # Probable foreground: tight head + hair + ears + neck envelope (stays below crown)
    cv2.ellipse(
        trimap,
        (int(round(scx)), int(round(scy + sbh * 0.01))),
        (max(4, int(round(sbw * 0.46))), max(4, int(round(sbh * 0.58)))),
        0,
        0,
        360,
        int(cv2.GC_PR_FGD),
        -1,
    )
    cv2.ellipse(
        trimap,
        (int(round(scx)), int(round(scy + sbh * 0.56))),
        (max(4, int(round(sbw * 0.38))), max(4, int(round(sbh * 0.32)))),
        0,
        0,
        360,
        int(cv2.GC_PR_FGD),
        -1,
    )

    pad_bg_mask = (
        (np.abs(small[:, :, 0].astype(np.int16) - 12) <= 4)
        & (np.abs(small[:, :, 1].astype(np.int16) - 16) <= 4)
        & (np.abs(small[:, :, 2].astype(np.int16) - 24) <= 4)
    )
    trimap[pad_bg_mask] = cv2.GC_BGD

    # Definite foreground: inner facial features core (never eroded)
    core_small = np.zeros((gh, gw), dtype=np.uint8)
    cv2.ellipse(
        core_small,
        (int(round(scx)), int(round(scy))),
        (max(3, int(round(sbw * 0.34))), max(3, int(round(sbh * 0.42)))),
        0,
        0,
        360,
        255,
        -1,
    )
    trimap[core_small > 0] = cv2.GC_FGD

    fg_bin = None
    if np.any(trimap == cv2.GC_BGD) and np.any(trimap == cv2.GC_FGD):
        try:
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(small, trimap, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
            fg_bin = np.where(
                (trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)
        except Exception:
            fg_bin = None

    if fg_bin is None or np.count_nonzero(fg_bin) < max(32, int(gh * gw * 0.08)):
        fg_bin = np.where(trimap == cv2.GC_PR_FGD, 255, 0).astype(np.uint8)
        fg_bin[core_small > 0] = 255

    # Keep connected component overlapping the face center + fill small interior holes
    fg_bin[core_small > 0] = 255
    num_lbl, labels, _, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    cy_i = max(0, min(gh - 1, int(round(scy))))
    cx_i = max(0, min(gw - 1, int(round(scx))))
    center_lbl = int(labels[cy_i, cx_i])
    if num_lbl > 1 and center_lbl > 0:
        fg_bin = np.where(labels == center_lbl, 255, 0).astype(np.uint8)

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, close_k, iterations=1)
    # Fill all interior holes inside the head/hair silhouette
    ext_contours, _ = cv2.findContours(fg_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if ext_contours:
        cv2.drawContours(fg_bin, ext_contours, -1, 255, thickness=-1)
    fg_bin[core_small > 0] = 255

    if (gw, gh) != (pw, ph):
        fg_mask = cv2.resize(fg_bin, (pw, ph), interpolation=cv2.INTER_LINEAR)
    else:
        fg_mask = fg_bin

    feather_k = 3 if min(ph, pw) < 120 else max(5, (min(ph, pw) // 42) | 1)
    alpha_f = cv2.GaussianBlur(fg_mask, (feather_k, feather_k), 0).astype(np.float32) / 255.0
    # Guarantee 100% opaque interior facial core so no background bleed touches skin/eyes/mouth
    core_full = np.zeros((ph, pw), dtype=np.uint8)
    cv2.ellipse(
        core_full,
        (int(round(fcx)), int(round(fcy))),
        (max(4, int(round(fbw * 0.34))), max(4, int(round(fbh * 0.42)))),
        0,
        0,
        360,
        255,
        -1,
    )
    alpha_f = np.maximum(alpha_f, core_full.astype(np.float32) / 255.0)
    alpha = alpha_f[..., None]

    bg = np.full_like(patch_bgr, bg_color, dtype=np.uint8)
    cutout = np.clip(
        patch_bgr.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)
    fg_mask_u8 = np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)
    return cutout, fg_mask_u8


def studio_head_cutout_and_enhance(
    patch_bgr: np.ndarray,
    bg_color: tuple[int, int, int] = (34, 30, 26),
    face_bbox_rel: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Runs dossier background removal FIRST so background clutter is stripped before
    any foreground-only texture-safe tone normalization is applied.
    """
    cutout_bgr, fg_mask = dossier_cut_remove_background(
        patch_bgr, bg_color=bg_color, face_bbox_rel=face_bbox_rel
    )
    restored, steps = always_on_forensic_restore(cutout_bgr, fg_mask=fg_mask)
    steps.insert(0, "DOSSIER_CUT_BG_REMOVED_PRE_ENHANCE")
    return restored, steps


def resolve_target_crop_px(
    raw_patch_side: int,
    face_bw: float,
    face_bh: float,
    target_resolution: str = "auto",
    default_px: int = 460,
) -> tuple[int, bool]:
    """
    Resolves target output crop size and whether super-resolution upscaling should run.
    - 'skip' / 'original': keeps native pixel size while still applying dossier cut + color grading.
    - explicit numeric ('240', '360', '460', '640'): uses user-selected resolution.
    - 'auto': caps tiny faces (<56px) to a crisp viewable 180-260px so they don't over-pixelate,
      and uses full default_px when enough pixel data is available.
    """
    mode = (target_resolution or "auto").strip().lower()
    if mode in ("skip", "original", "native", "skip_upscale"):
        return max(32, int(raw_patch_side)), False
    if mode.isdigit():
        req_px = max(120, min(720, int(mode)))
        return req_px, (req_px > raw_patch_side and max(face_bw, face_bh) < 96.0)
    max_face = max(face_bw, face_bh)
    if max_face < 56.0:
        viewable_px = max(180, min(260, int(round(max_face * 6.5))))
        return viewable_px, True
    return max(default_px, raw_patch_side), (max_face < 96.0)


def assess_image_degradation(
    bgr_patch: np.ndarray,
    bw: float,
    bh: float,
    blur_score: float,
    fg_mask: np.ndarray | None = None,
) -> dict:
    """
    Diagnoses the exact degradation profile of a face patch (low-light, over-exposure,
    low-resolution, blur, JPEG 8x8 blocking) to route to the optimal restoration model.
    """
    gray = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    fg_bool = (fg_mask > 128) if fg_mask is not None else None
    vals = gray[fg_bool] if (fg_bool is not None and np.count_nonzero(fg_bool) >= 64) else gray.reshape(-1)
    luma = float(np.mean(vals))
    raw_blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    effective_blur = min(float(blur_score), raw_blur) if blur_score > 0 else raw_blur

    blockiness = 1.0
    if h >= 32 and w >= 32:
        g_f = gray.astype(np.float32)
        dx = np.abs(np.diff(g_f, axis=1))
        b_cols = dx[:, 7::8]
        i_cols = np.delete(dx, slice(7, None, 8), axis=1)
        if b_cols.size > 0 and i_cols.size > 0:
            blockiness = float(np.mean(b_cols) / (float(np.mean(i_cols)) + 1e-3))

    max_face = max(float(bw), float(bh))
    tags = []
    if luma < 96.0:
        tags.append("LOW_LIGHT")
    elif luma > 158.0:
        tags.append("OVER_EXPOSED")
    if max_face < 96.0:
        tags.append("LOW_RESOLUTION")
    if effective_blur < 55.0:
        tags.append("BLUR")
    if blockiness > 1.28:
        tags.append("JPEG_BLOCKING")
    if not tags:
        tags.append("CLEAN_HIGH_RES")

    return {
        "tags": tags,
        "luma": round(luma, 1),
        "effective_blur": round(effective_blur, 1),
        "blockiness": round(blockiness, 2),
        "max_face": round(max_face, 1),
    }


def zero_dce_enhance_lowlight(
    bgr_img: np.ndarray,
    fg_mask: np.ndarray | None = None,
    fg_luma: float = 90.0,
) -> tuple[np.ndarray, str]:
    """
    Zero-DCE low-light restoration: runs models/zero_dce.onnx if present, otherwise
    applies the Zero-DCE iterative quadratic light-enhancement curve
    x <- x + alpha * x * (1 - x) strictly inside fg_mask.
    """
    h, w = bgr_img.shape[:2]
    fg_bool = (fg_mask > 128) if fg_mask is not None else None
    if zero_dce_session is not None:
        try:
            scale = min(1.0, 256.0 / float(max(h, w)))
            work = cv2.resize(bgr_img, (max(16, int(round(w * scale))), max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr_img
            rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            blob = np.transpose(rgb, (2, 0, 1))[None, ...]
            out = zero_dce_session.run(None, {zero_dce_input: blob})[0][0]
            out_u8 = np.clip(np.transpose(out, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            out_bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
            if out_bgr.shape[:2] != (h, w):
                out_bgr = cv2.resize(out_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)
            if fg_bool is not None:
                res = bgr_img.copy()
                res[fg_bool] = out_bgr[fg_bool]
                return res, "ZERO_DCE_ONNX_LOWLIGHT"
            return out_bgr, "ZERO_DCE_ONNX_LOWLIGHT"
        except Exception:
            pass

    x = bgr_img.astype(np.float32) / 255.0
    luma_norm = np.clip((118.0 - fg_luma) / 90.0, 0.25, 0.92)
    gray_f = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    local_illum = cv2.GaussianBlur(gray_f, (0, 0), max(3.0, min(h, w) * 0.06))
    alpha_map = np.clip((1.0 - local_illum) * luma_norm, 0.12, 0.88)[..., None]
    for _ in range(4):
        x = x + alpha_map * x * (1.0 - x)
    enhanced = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    if fg_bool is not None:
        res = bgr_img.copy()
        res[fg_bool] = enhanced[fg_bool]
        return res, "ZERO_DCE_CURVE_LOWLIGHT"
    return enhanced, "ZERO_DCE_CURVE_LOWLIGHT"


def swinir_or_realesrgan_restore(
    bgr_roi: np.ndarray, has_jpeg_blocking: bool = False
) -> tuple[np.ndarray, str]:
    """
    Uses SwinIR (models/swinir.onnx) when available for transformer de-blocking + SR,
    otherwise Real-ESRGAN 4x (with soft pre-deblocking if JPEG blocking is detected).
    """
    work_in = bgr_roi
    if has_jpeg_blocking:
        smooth = cv2.GaussianBlur(bgr_roi, (3, 3), 0.7)
        work_in = cv2.addWeighted(smooth, 0.30, bgr_roi, 0.70, 0)

    h, w = work_in.shape[:2]
    max_side = max(h, w)
    target_w, target_h = min(1440, w * 4), min(1440, h * 4)
    if swinir_session is not None and max_side >= 8:
        try:
            scale = min(1.0, 220.0 / float(max_side))
            sw_in = (
                cv2.resize(work_in, (max(8, int(round(w * scale))), max(8, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
                if scale < 1.0
                else work_in
            )
            rgb = cv2.cvtColor(sw_in, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            blob = np.transpose(rgb, (2, 0, 1))[None, ...]
            out = swinir_session.run(None, {swinir_input: blob})[0][0]
            out_u8 = np.clip(np.transpose(out, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            sw_bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
            if sw_bgr.shape[:2] != (target_h, target_w):
                sw_bgr = cv2.resize(sw_bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            return sw_bgr, "SWINIR_ONNX_RESTORE"
        except Exception:
            pass

    esr_bgr = enhance_roi_realesrgan_4x(work_in)
    tag = "REALESRGAN_4X_DEBLOCK_SR" if has_jpeg_blocking else "REALESRGAN_4X_SR"
    return esr_bgr, tag


def invsr_or_deblur_restore(
    bgr_img: np.ndarray,
    fg_mask: np.ndarray | None = None,
    blur_score: float = 100.0,
) -> tuple[np.ndarray, str]:
    """
    Uses InvSR (models/invsr.onnx) when available for diffusion-inversion deblurring,
    otherwise applies frequency-guided deconvolution strictly inside fg_mask.
    """
    h, w = bgr_img.shape[:2]
    fg_bool = (fg_mask > 128) if fg_mask is not None else None
    if invsr_session is not None:
        try:
            scale = min(1.0, 220.0 / float(max(h, w)))
            iv_in = (
                cv2.resize(bgr_img, (max(8, int(round(w * scale))), max(8, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
                if scale < 1.0
                else bgr_img
            )
            rgb = cv2.cvtColor(iv_in, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            blob = np.transpose(rgb, (2, 0, 1))[None, ...]
            out = invsr_session.run(None, {invsr_input: blob})[0][0]
            out_u8 = np.clip(np.transpose(out, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
            iv_bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
            if iv_bgr.shape[:2] != (h, w):
                iv_bgr = cv2.resize(iv_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)
            if fg_bool is not None:
                res = bgr_img.copy()
                res[fg_bool] = iv_bgr[fg_bool]
                return res, "INVSR_ONNX_DEBLUR"
            return iv_bgr, "INVSR_ONNX_DEBLUR"
        except Exception:
            pass

    strength = float(np.clip((60.0 - blur_score) / 60.0, 0.12, 0.28))
    blur_g = cv2.GaussianBlur(bgr_img, (0, 0), 1.1)
    deblurred = cv2.addWeighted(bgr_img, 1.0 + strength, blur_g, -strength, 0)
    if fg_bool is not None:
        res = bgr_img.copy()
        res[fg_bool] = deblurred[fg_bool]
        return res, "INVSR_FREQ_DECONVOLUTION_DEBLUR"
    return deblurred, "INVSR_FREQ_DECONVOLUTION_DEBLUR"


def post_cutout_ai_enhance_and_sizeup(
    raw_patch: np.ndarray,
    bw: float,
    bh: float,
    blur_score: float,
    target_resolution: str = "auto",
    default_px: int = 460,
    bg_color: tuple[int, int, int] = (34, 30, 26),
) -> tuple[np.ndarray, list[str], int]:
    """
    Degradation-aware restoration router:
    1. Assesses degradation (LOW_LIGHT, OVER_EXPOSED, LOW_RESOLUTION, BLUR, JPEG_BLOCKING).
    2. Routes low-res / JPEG-blocked faces through SwinIR / Real-ESRGAN 4x + Lanczos4.
    3. Runs dossier background removal BEFORE foreground color/exposure/deblurring.
    4. Routes LOW_LIGHT through Zero-DCE, BLUR through InvSR/deconvolution, and
       OVER_EXPOSED/all foregrounds through soft highlight roll-off + LAB color grading.
    """
    steps = []
    desired_px, allow_sr = resolve_target_crop_px(
        max(raw_patch.shape[:2]), bw, bh, target_resolution=target_resolution, default_px=default_px
    )
    skip_mode = (target_resolution or "auto").strip().lower() in ("skip", "original", "native", "skip_upscale")

    deg = assess_image_degradation(raw_patch, bw=bw, bh=bh, blur_score=blur_score)
    steps.append("DEGRADATION_" + "_".join(deg["tags"]))
    max_face = deg["max_face"]
    effective_blur = deg["effective_blur"]
    has_blocking = "JPEG_BLOCKING" in deg["tags"]

    # Step 1: De-pixelate / de-block cleanly BEFORE GrabCut so hair & head contours are crisp
    if allow_sr and (max_face < 96.0 or (effective_blur < 45.0 and max_face < 220.0) or has_blocking) and (swinir_session is not None or realesrgan_session is not None):
        sr_up, sr_tag = swinir_or_realesrgan_restore(raw_patch, has_jpeg_blocking=has_blocking)
        lanc_up = cv2.resize(raw_patch, (sr_up.shape[1], sr_up.shape[0]), interpolation=cv2.INTER_LANCZOS4)
        base_patch = cv2.addWeighted(sr_up, 0.55, lanc_up, 0.45, 0)
        if max(base_patch.shape[:2]) != desired_px:
            interp = cv2.INTER_AREA if max(base_patch.shape[:2]) > desired_px else cv2.INTER_LANCZOS4
            base_patch = cv2.resize(base_patch, (desired_px, desired_px), interpolation=interp)
        steps.append(sr_tag)
    elif not skip_mode and max(raw_patch.shape[:2]) != desired_px:
        interp = cv2.INTER_AREA if max(raw_patch.shape[:2]) > desired_px else cv2.INTER_LANCZOS4
        base_patch = cv2.resize(raw_patch, (desired_px, desired_px), interpolation=interp)
    else:
        base_patch = raw_patch.copy()
        if skip_mode:
            steps.append("NATIVE_RES_UPSCALE_SKIPPED")

    # Step 2: Dossier background removal BEFORE foreground color/exposure/deblurring
    cut_patch, fg_mask = dossier_cut_remove_background(base_patch, bg_color=bg_color)
    steps.append("DOSSIER_CUT_BG_REMOVED_PRE_ENHANCE")

    # Step 3: Degradation-specific foreground restoration
    working = cut_patch
    if "LOW_LIGHT" in deg["tags"]:
        working, zdce_tag = zero_dce_enhance_lowlight(working, fg_mask=fg_mask, fg_luma=deg["luma"])
        steps.append(zdce_tag)

    if "BLUR" in deg["tags"] and not skip_mode:
        working, inv_tag = invsr_or_deblur_restore(working, fg_mask=fg_mask, blur_score=effective_blur)
        steps.append(inv_tag)

    # Step 4: Foreground-only color grading, soft highlight roll-off & wide exposure recovery
    final_patch, restore_steps = always_on_forensic_restore(working, fg_mask=fg_mask)
    steps.extend(restore_steps)

    # Step 5: Crisp foreground-only micro-clarity (keeps eyes, glasses, and skin details sharp)
    if not skip_mode:
        alpha_out = (fg_mask.astype(np.float32) / 255.0)[..., None]
        blur_s = cv2.GaussianBlur(final_patch, (0, 0), 0.85)
        sharp = cv2.addWeighted(final_patch, 1.18, blur_s, -0.18, 0)
        final_patch = np.clip(
            sharp.astype(np.float32) * alpha_out + final_patch.astype(np.float32) * (1.0 - alpha_out),
            0,
            255,
        ).astype(np.uint8)
        steps.append("POST_CUTOUT_SHARP_VIEWABLE_CLARITY")

    return final_patch, steps, desired_px


def build_viewer_enhanced_crop_bytes(
    source_img: np.ndarray,
    face_obj,
    all_faces: list | None = None,
    bg_color: tuple[int, int, int] = (34, 30, 26),
    output_px: int = 512,
) -> bytes:
    """
    Produces a dedicated 512x512 max-visibility portrait for the Side-by-Side Zoom
    Comparator, applying full de-pixelation, dossier background removal, exposure/glare
    recovery, LAB contrast/color grading, conservative GFPGAN clarity, and sharpening
    without altering the biometric comparison crop.
    """
    x1, y1, x2, y2 = [float(v) for v in face_obj.bbox[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    max_face = max(bw, bh)

    raw_patch, _, _, _ = extract_isolated_face_patch(
        source_img, face_obj, all_faces=all_faces, scale=1.78, upright_roll=True
    )
    deg = assess_image_degradation(raw_patch, bw=bw, bh=bh, blur_score=0.0)
    has_blocking = "JPEG_BLOCKING" in deg["tags"]

    # 1. Upscale / de-pixelate / de-block cleanly before GrabCut so hair & jawlines stay crisp
    if (max_face < 140.0 or has_blocking or "BLUR" in deg["tags"]) and (swinir_session is not None or realesrgan_session is not None):
        sr_up, _ = swinir_or_realesrgan_restore(raw_patch, has_jpeg_blocking=has_blocking)
        lanc_up = cv2.resize(raw_patch, (sr_up.shape[1], sr_up.shape[0]), interpolation=cv2.INTER_LANCZOS4)
        esr_w = 0.62 if max_face < 80.0 else 0.45
        base_patch = cv2.addWeighted(sr_up, esr_w, lanc_up, 1.0 - esr_w, 0)
        if max(base_patch.shape[:2]) != output_px:
            interp = cv2.INTER_AREA if max(base_patch.shape[:2]) > output_px else cv2.INTER_LANCZOS4
            base_patch = cv2.resize(base_patch, (output_px, output_px), interpolation=interp)
    elif max(raw_patch.shape[:2]) != output_px:
        interp = cv2.INTER_AREA if max(raw_patch.shape[:2]) > output_px else cv2.INTER_LANCZOS4
        base_patch = cv2.resize(raw_patch, (output_px, output_px), interpolation=interp)
    else:
        base_patch = raw_patch.copy()

    # 2. Dossier cutout BEFORE foreground color/exposure/deblurring
    cut_patch, fg_mask = dossier_cut_remove_background(base_patch, bg_color=bg_color)

    # 3. Degradation-specific foreground restoration (Zero-DCE low-light + InvSR deblur)
    working = cut_patch
    if "LOW_LIGHT" in deg["tags"]:
        working, _ = zero_dce_enhance_lowlight(working, fg_mask=fg_mask, fg_luma=deg["luma"])
    if "BLUR" in deg["tags"]:
        working, _ = invsr_or_deblur_restore(working, fg_mask=fg_mask, blur_score=deg["effective_blur"])

    # 4. Full foreground exposure, soft highlight roll-off, white balance & LAB color grading
    graded, _ = always_on_forensic_restore(working, fg_mask=fg_mask)

    # 4. Gentle GFPGAN visual clarity blend purely for human inspection (never alters biometric score)
    if gfpgan_session is not None and max_face < 180.0:
        try:
            rgb_512 = cv2.cvtColor(graded, cv2.COLOR_BGR2RGB).astype(np.float32)
            blob = ((rgb_512 / 255.0) - 0.5) / 0.5
            blob = np.transpose(blob, (2, 0, 1))[None, ...]
            restored_out = gfpgan_session.run(None, {gfpgan_input: blob})[0][0]
            restored_out = np.clip((restored_out * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            restored_bgr = cv2.cvtColor(np.transpose(restored_out, (1, 2, 0)), cv2.COLOR_RGB2BGR)
            gfp_w = 0.22 if max_face < 48.0 else 0.35
            graded = cv2.addWeighted(restored_bgr, gfp_w, graded, 1.0 - gfp_w, 0)
        except Exception:
            pass

    # 5. Re-composite strictly inside fg_mask (zero halo) + crisp foreground sharpness
    alpha = (fg_mask.astype(np.float32) / 255.0)[..., None]
    bg = np.full_like(graded, bg_color, dtype=np.uint8)
    clean = np.clip(graded.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    blur_s = cv2.GaussianBlur(clean, (0, 0), 0.85)
    sharp = cv2.addWeighted(clean, 1.22, blur_s, -0.22, 0)
    final_viewer = np.clip(sharp.astype(np.float32) * alpha + clean.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    _, enc = cv2.imencode(".jpg", final_viewer, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    return enc.tobytes()


def extract_dual_high_res_crops(
    source_img: np.ndarray,
    face_obj,
    scale: float = 1.78,
    min_output_px: int = 460,
    gfpgan_restored_img: np.ndarray | None = None,
    blur_score: float = 100.0,
    all_faces: list | None = None,
    highres_roi_bundle: tuple | None = None,
    target_resolution: str = "auto",
):
    x1, y1, x2, y2 = [float(v) for v in face_obj.bbox[:4]]
    bw, bh = x2 - x1, y2 - y1

    raw_unscaled, _, _, box_span = extract_isolated_face_patch(
        source_img, face_obj, all_faces=all_faces, scale=scale, upright_roll=True
    )
    enh_patch, crop_steps, desired_px = post_cutout_ai_enhance_and_sizeup(
        raw_unscaled,
        bw=bw,
        bh=bh,
        blur_score=blur_score,
        target_resolution=target_resolution,
        default_px=min_output_px,
    )
    raw_patch = (
        cv2.resize(raw_unscaled, (desired_px, desired_px), interpolation=cv2.INTER_LANCZOS4)
        if max(raw_unscaled.shape[:2]) < desired_px
        and (target_resolution or "auto").strip().lower() not in ("skip", "original", "native", "skip_upscale")
        else raw_unscaled
    )

    _, raw_enc = cv2.imencode(".jpg", raw_patch, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    _, enh_enc = cv2.imencode(".jpg", enh_patch, [int(cv2.IMWRITE_JPEG_QUALITY), 96])

    return (
        enh_patch,
        raw_enc.tobytes(),
        enh_enc.tobytes(),
        bool(box_span < float(desired_px)),
        crop_steps,
    )


def render_annotated_screen_map(img: np.ndarray, labeled_faces: list[tuple[str, object]]) -> str:
    canvas = img.copy()
    h, w = canvas.shape[:2]
    scale = min(1.0, 1100.0 / max(w, h))
    if scale < 1.0:
        canvas = cv2.resize(canvas, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    for idx, (label_name, f) in enumerate(labeled_faces, start=1):
        x1, y1, x2, y2 = (f.bbox[:4] * scale).astype(int)
        color = (0, 230, 160) if idx == 1 else (56, 189, 248)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        tag = f"{label_name} ({int(float(f.det_score) * 100)}%)"
        cv2.rectangle(canvas, (x1, max(0, y1 - 26)), (x1 + max(150, len(tag) * 10), y1), color, -1)
        cv2.putText(canvas, tag, (x1 + 6, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (10, 15, 30), 2)

    _, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def render_dual_annotated_map(
    img_ref: np.ndarray,
    ref_faces: list,
    selected_ref_idx: int,
    img_probe: np.ndarray,
    probe_faces: list,
    selected_probe_idx: int,
) -> str:
    target_h = 460

    def draw_all(img, faces, sel_idx, prefix, sel_color):
        c = img.copy()
        thick = max(2, int(c.shape[0] / 180))
        for i, f in enumerate(faces):
            x1, y1, x2, y2 = f.bbox[:4].astype(int)
            is_sel = (i == sel_idx)
            color = sel_color if is_sel else (0, 180, 255)
            label = f"{prefix}_{i + 1}" + (" [SELECTED]" if is_sel else "")
            cv2.rectangle(c, (x1, y1), (x2, y2), color, thick if is_sel else max(1, thick - 1))
            cv2.putText(c, label, (max(10, x1), max(28, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        h, w = c.shape[:2]
        scale = target_h / float(h)
        return cv2.resize(c, (max(1, int(w * scale)), target_h), interpolation=cv2.INTER_AREA)

    left = draw_all(img_ref, ref_faces, selected_ref_idx, "REF", (0, 230, 160))
    right = draw_all(img_probe, probe_faces, selected_probe_idx, "PROBE", (56, 189, 248))
    divider = np.full((target_h, 8, 3), 51, dtype=np.uint8)
    combined = np.hstack([left, divider, right])
    _, buf = cv2.imencode(".jpg", combined, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return base64.b64encode(buf.tobytes()).decode("ascii")


# =====================================================================
# 2. 12-ZONE FISWG ANATOMICAL & PLAIN-ENGLISH FORENSIC ENGINE
# =====================================================================

def compute_lbp_texture_descriptor(gray_patch: np.ndarray) -> np.ndarray:
    resized = cv2.resize(gray_patch, (64, 64), interpolation=cv2.INTER_AREA)
    center = resized[1:-1, 1:-1]
    code = np.zeros_like(center, dtype=np.uint8)
    neighbors = [
        (resized[:-2, :-2], 128),
        (resized[:-2, 1:-1], 64),
        (resized[:-2, 2:], 32),
        (resized[1:-1, 2:], 16),
        (resized[2:, 2:], 8),
        (resized[2:, 1:-1], 4),
        (resized[2:, :-2], 2),
        (resized[1:-1, :-2], 1),
    ]
    for patch, weight in neighbors:
        code |= ((patch >= center).astype(np.uint8) * weight)

    # 2x2 spatial grid LBP (64 bins per quadrant -> 256 dims) to preserve spatial structure
    h2, w2 = code.shape[0] // 2, code.shape[1] // 2
    quad_hists = []
    for r0, r1 in ((0, h2), (h2, code.shape[0])):
        for c0, c1 in ((0, w2), (w2, code.shape[1])):
            q_hist, _ = np.histogram(code[r0:r1, c0:c1].ravel(), bins=64, range=(0, 256))
            quad_hists.append(q_hist.astype(np.float32))
    lbp_vec = np.concatenate(quad_hists)
    lbp_vec = lbp_vec / (np.linalg.norm(lbp_vec) + 1e-6)

    # 16x16 Sobel edge-magnitude map (256 dims) for structural contour agreement
    small = cv2.resize(resized, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    edge_vec = np.sqrt(gx * gx + gy * gy).ravel()
    edge_vec = edge_vec / (np.linalg.norm(edge_vec) + 1e-6)

    combined = np.concatenate([lbp_vec * 0.5, edge_vec * 0.5])
    return combined / (np.linalg.norm(combined) + 1e-6)


def enhance_roi_realesrgan_4x(bgr_roi: np.ndarray) -> np.ndarray:
    """Runs Real-ESRGAN 4x ONNX super-resolution, capped to safe tensor size with Lanczos4 fallback."""
    h, w = bgr_roi.shape[:2]
    max_side = max(h, w)
    target_w, target_h = min(1440, w * 4), min(1440, h * 4)
    lanczos_4x = cv2.resize(bgr_roi, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    if realesrgan_session is None or max_side < 8:
        return lanczos_4x

    work_roi = bgr_roi
    if max_side > 220:
        scale_down = 220.0 / float(max_side)
        work_roi = cv2.resize(
            bgr_roi,
            (max(8, int(round(w * scale_down))), max(8, int(round(h * scale_down)))),
            interpolation=cv2.INTER_AREA,
        )

    try:
        rgb = cv2.cvtColor(work_roi, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        out = realesrgan_session.run(None, {realesrgan_input: blob})[0][0]
        out_u8 = np.clip(np.transpose(out, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
        esr_bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
        if esr_bgr.shape[1] != target_w or esr_bgr.shape[0] != target_h:
            esr_bgr = cv2.resize(esr_bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        if min(h, w) < 80:
            return cv2.addWeighted(esr_bgr, 0.45, lanczos_4x, 0.55, 0)
        return esr_bgr
    except Exception:
        return lanczos_4x


def build_highres_face_roi(
    source_img: np.ndarray,
    face_obj,
    min_face_px: float = 320.0,
    blend_weight: float = 0.72,
) -> tuple[np.ndarray, float, float, float, object]:
    """
    Upscales a generous face-centered ROI using Real-ESRGAN 4x (for low-res/pixelated faces)
    + Lanczos4 BEFORE applying GFPGAN 512x512 restoration, preventing detail from being
    downsampled back into tiny pixel grids. Returns (restored_roi, roi_x0, roi_y0, scale_f, scaled_face).
    """
    x1, y1, x2, y2 = [float(v) for v in face_obj.bbox[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    scale_f = max(1.0, min(10.0, min_face_px / max(bw, bh)))

    roi_span = max(bw, bh) * 2.4
    roi_cw = max(4, int(round(roi_span)))
    roi_cx, roi_cy = x1 + bw / 2.0, y1 + bh / 2.0
    roi_x0 = float(int(round(roi_cx - roi_cw / 2.0)))
    roi_y0 = float(int(round(roi_cy - roi_cw / 2.0)))

    roi_raw = extract_centered_padded_patch(source_img, roi_cx, roi_cy, roi_cw, roi_cw)
    # Remove background via dossier cut FIRST on pure original pixels
    roi_cut, roi_fg_raw = dossier_cut_remove_background(
        roi_raw,
        face_bbox_rel=(x1 - roi_x0, y1 - roi_y0, x2 - roi_x0, y2 - roi_y0),
    )
    if scale_f > 1.01:
        up_w = max(8, int(round(roi_cut.shape[1] * scale_f)))
        up_h = max(8, int(round(roi_cut.shape[0] * scale_f)))
        lanc_up = cv2.resize(roi_cut, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)
        if realesrgan_session is not None and 56.0 <= max(bw, bh) < 96.0 and max(roi_cut.shape[:2]) <= 260:
            roi_esr = enhance_roi_realesrgan_4x(roi_cut)
            if roi_esr.shape[1] != up_w or roi_esr.shape[0] != up_h:
                interp = cv2.INTER_AREA if roi_esr.shape[1] > up_w else cv2.INTER_LANCZOS4
                roi_esr = cv2.resize(roi_esr, (up_w, up_h), interpolation=interp)
            roi_up = cv2.addWeighted(roi_esr, 0.40, lanc_up, 0.60, 0)
        else:
            roi_up = lanc_up
    else:
        roi_up = roi_cut

    roi_fg_mask = (
        cv2.resize(roi_fg_raw, (roi_up.shape[1], roi_up.shape[0]), interpolation=cv2.INTER_LINEAR)
        if roi_fg_raw.shape[:2] != roi_up.shape[:2]
        else roi_fg_raw
    )
    bg = np.full_like(roi_up, (34, 30, 26), dtype=np.uint8)
    alpha = (roi_fg_mask.astype(np.float32) / 255.0)[..., None]
    roi_up = np.clip(roi_up.astype(np.float32) * alpha + bg.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    roi_up, _ = always_on_forensic_restore(roi_up, fg_mask=roi_fg_mask)

    class _ScaledFace:
        pass

    sf = _ScaledFace()
    sf.bbox = face_obj.bbox.copy()
    sf.bbox[0::2] = (sf.bbox[0::2] - roi_x0) * scale_f
    sf.bbox[1::2] = (sf.bbox[1::2] - roi_y0) * scale_f
    sf.kps = (face_obj.kps - np.array([roi_x0, roi_y0], dtype=np.float32)) * scale_f
    pts106 = getattr(face_obj, "landmark_2d_106", None)
    sf.landmark_2d_106 = (
        (pts106 - np.array([roi_x0, roi_y0], dtype=np.float32)) * scale_f
        if pts106 is not None
        else None
    )

    if scale_f >= 2.0:
        with _detector_lock:
            refined = _run_detector_at_scale(roi_up, (640, 640), 0.25, 40)
            detector.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.35)
        if refined:
            best_ref = max(refined, key=lambda rf: _iou(rf.bbox, sf.bbox))
            if _iou(best_ref.bbox, sf.bbox) >= 0.35:
                sf.bbox = best_ref.bbox.copy()
                sf.kps = best_ref.kps.copy()
                if getattr(best_ref, "landmark_2d_106", None) is not None:
                    sf.landmark_2d_106 = best_ref.landmark_2d_106.copy()

    return roi_up, roi_x0, roi_y0, scale_f, sf


def extract_12zone_fiswg_profile(
    img: np.ndarray,
    face_obj,
    gfpgan_restored_img: np.ndarray | None = None,
    blur_score: float = 100.0,
    highres_roi_bundle: tuple | None = None,
) -> dict:
    x1, y1, x2, y2 = [float(v) for v in face_obj.bbox[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)

    if highres_roi_bundle is not None:
        roi_up, roi_x0, roi_y0, scale_f, sf = highres_roi_bundle
        restored_roi, _ = always_on_forensic_restore(roi_up)
        working_img = restored_roi
        active_face = sf
    elif max(bw, bh) < 240.0 or blur_score < 65.0:
        blend_w = 0.78 if max(bw, bh) < 120.0 else 0.65
        roi_up, roi_x0, roi_y0, scale_f, sf = build_highres_face_roi(
            img, face_obj, min_face_px=340.0, blend_weight=blend_w
        )
        restored_roi, _ = always_on_forensic_restore(roi_up)
        working_img = restored_roi
        active_face = sf
    else:
        roi_span = max(bw, bh) * 2.4
        roi_cw = max(4, int(round(roi_span)))
        roi_cx, roi_cy = x1 + bw / 2.0, y1 + bh / 2.0
        roi_raw = extract_centered_padded_patch(img, roi_cx, roi_cy, roi_cw, roi_cw)
        restored_roi, _ = always_on_forensic_restore(roi_raw)
        roi_x0 = float(int(round(roi_cx - roi_cw / 2.0)))
        roi_y0 = float(int(round(roi_cy - roi_cw / 2.0)))
        scale_f = 1.0
        working_img = restored_roi
        active_face = face_obj

    ax1, ay1, ax2, ay2 = [float(v) for v in active_face.bbox[:4]]
    abw, abh = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    kps5 = active_face.kps
    pts106 = getattr(active_face, "landmark_2d_106", None)

    eye_left, eye_right, nose_tip, mouth_left, mouth_right = kps5
    eye_vec = eye_right - eye_left
    eye_dist = float(np.linalg.norm(eye_vec)) + 1e-6
    eye_unit = eye_vec / eye_dist
    eye_mid = (eye_left + eye_right) / 2.0
    mouth_mid = (mouth_left + mouth_right) / 2.0
    mouth_width = float(np.linalg.norm(mouth_right - mouth_left))

    # Roll-invariant yaw symmetry & pitch ratio
    nose_proj = float(np.dot(nose_tip - eye_mid, eye_unit))
    half_eye = eye_dist * 0.5
    d_left = max(1e-3, half_eye + nose_proj)
    d_right = max(1e-3, half_eye - nose_proj)
    yaw_symmetry = min(d_left, d_right) / (max(d_left, d_right) + 1e-6)
    eye_to_nose_v = float(np.linalg.norm(nose_tip - eye_mid))
    nose_to_mouth_v = float(np.linalg.norm(mouth_mid - nose_tip)) + 1e-6
    pitch_ratio = eye_to_nose_v / nose_to_mouth_v

    if pts106 is not None and len(pts106) >= 106:
        chin_tip = pts106[0]
        jaw_left_ear = pts106[1]
        jaw_right_ear = pts106[17]
        jaw_gonial_l = pts106[16]
        jaw_gonial_r = pts106[32]
        cheek_left = pts106[12]
        cheek_right = pts106[28]
        brow_left_mid = pts106[45]
        brow_right_mid = pts106[103]
        nose_wing_l = pts106[77]
        nose_wing_r = pts106[83]
        upper_lip_top = pts106[71]
        lower_lip_bottom = pts106[53]
        lip_center = pts106[62]

        ear_to_ear_span = float(np.linalg.norm(jaw_right_ear - jaw_left_ear))
        cheekbone_span = float(np.linalg.norm(cheek_right - cheek_left))
        bigonial_jaw_span = float(np.linalg.norm(jaw_gonial_r - jaw_gonial_l))
        brow_to_eye_gap = (
            float(np.linalg.norm(brow_left_mid - eye_left))
            + float(np.linalg.norm(brow_right_mid - eye_right))
        ) / 2.0
        nostril_width = float(np.linalg.norm(nose_wing_r - nose_wing_l))
        lip_thickness = float(np.linalg.norm(lower_lip_bottom - upper_lip_top))
        upper_lip_h = float(np.linalg.norm(lip_center - upper_lip_top))
        lower_lip_h = float(np.linalg.norm(lower_lip_bottom - lip_center))
        chin_height = float(np.linalg.norm(chin_tip - lower_lip_bottom))
        philtrum_len = float(np.linalg.norm(upper_lip_top - nose_tip))
        eye_w_l = float(np.linalg.norm(pts106[39] - pts106[35]))
        eye_w_r = float(np.linalg.norm(pts106[93] - pts106[89]))
        palpebral_eye_w = (eye_w_l + eye_w_r) / 2.0
        inner_canthus_span = float(np.linalg.norm(pts106[89] - pts106[39]))

        # Cupid's bow notch depth (Labiale Superius dip below left/right peaks 63 & 67)
        peaks_mid_y = (float(pts106[63][1]) + float(pts106[67][1])) / 2.0
        cupids_bow_dip = max(0.0, float(pts106[71][1]) - peaks_mid_y)
        cupids_bow_notch_ratio = cupids_bow_dip / (mouth_width + 1e-6)

        # Canthal tilt (deg) relative to inter-ocular horizontal axis
        eye_axis_deg = compute_eye_roll_deg(kps5)
        tilt_l = math.degrees(math.atan2(float(pts106[39][1] - pts106[35][1]), float(pts106[39][0] - pts106[35][0]))) - eye_axis_deg
        tilt_r = math.degrees(math.atan2(float(pts106[89][1] - pts106[93][1]), float(pts106[93][0] - pts106[89][0]))) + eye_axis_deg
        canthal_tilt_deg = (tilt_l + tilt_r) / 2.0

        # Glabella / superciliary brow span & nasal radix-to-tip bridge length
        glabella_brow_gap = float(np.linalg.norm(pts106[97] - pts106[46]))
        brow_span_avg = (
            float(np.linalg.norm(pts106[46] - pts106[43]))
            + float(np.linalg.norm(pts106[101] - pts106[97]))
        ) / 2.0
        nasal_bridge_len = float(np.linalg.norm(pts106[86] - pts106[72]))

        # Eyelid aperture height (palpebral opening) & lower jaw chin angle
        eye_h_l = float(np.linalg.norm(pts106[40] - pts106[33]))
        eye_h_r = float(np.linalg.norm(pts106[94] - pts106[87]))
        eye_aperture = (eye_h_l + eye_h_r) / 2.0

        v_jl = pts106[16] - pts106[0]
        v_jr = pts106[32] - pts106[0]
        cos_jaw = float(
            np.clip(
                np.dot(v_jl, v_jr) / ((np.linalg.norm(v_jl) * np.linalg.norm(v_jr)) + 1e-6),
                -1.0,
                1.0,
            )
        )
        jaw_chin_angle_deg = math.degrees(math.acos(cos_jaw))
    else:
        chin_tip = np.array([mouth_mid[0], y2])
        ear_to_ear_span = bw
        cheekbone_span = bw * 0.88
        bigonial_jaw_span = bw * 0.72
        brow_to_eye_gap = eye_dist * 0.24
        nostril_width = eye_dist * 0.52
        lip_thickness = eye_dist * 0.28
        upper_lip_h = lip_thickness * 0.45
        lower_lip_h = lip_thickness * 0.55
        chin_height = bh * 0.18
        philtrum_len = float(np.linalg.norm(mouth_mid - nose_tip)) * 0.65
        palpebral_eye_w = eye_dist * 0.40
        inner_canthus_span = eye_dist * 0.55
        cupids_bow_notch_ratio = 0.04
        canthal_tilt_deg = 2.0
        glabella_brow_gap = eye_dist * 0.36
        brow_span_avg = eye_dist * 0.66
        nasal_bridge_len = eye_dist * 0.62
        eye_aperture = eye_dist * 0.14
        jaw_chin_angle_deg = 98.0

    brow_to_chin_h = float(np.linalg.norm(chin_tip - eye_mid)) + brow_to_eye_gap
    facial_index_ratio = brow_to_chin_h / (cheekbone_span + 1e-6)
    mid_to_lower_face_ratio = float(np.linalg.norm(nose_tip - eye_mid)) / (
        float(np.linalg.norm(chin_tip - nose_tip)) + 1e-6
    )
    lower_third_chin_ratio = (philtrum_len + lip_thickness) / (chin_height + 1e-6)
    alar_to_mouth_ratio = nostril_width / (mouth_width + 1e-6)
    mandibular_taper_ratio = bigonial_jaw_span / (cheekbone_span + 1e-6)

    def crop_zone_patch(cx, cy, crop_w, crop_h, out_size=(360, 280)):
        patch = extract_centered_padded_patch(
            restored_roi, float(cx), float(cy), float(crop_w), float(crop_h)
        )
        if patch.size == 0:
            blank = np.zeros((out_size[1], out_size[0], 3), dtype=np.uint8)
            return blank, "", np.zeros(512, dtype=np.float32)
        up = cv2.resize(patch, out_size, interpolation=cv2.INTER_LANCZOS4)
        _, buf = cv2.imencode(".jpg", up, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        return up, base64.b64encode(buf.tobytes()).decode("ascii"), compute_lbp_texture_descriptor(gray)

    _, periocular_b64, periocular_lbp = crop_zone_patch(
        eye_mid[0], eye_mid[1] + eye_dist * 0.04, eye_dist * 2.35, eye_dist * 1.25, (380, 210)
    )
    _, nose_b64, nose_lbp = crop_zone_patch(
        nose_tip[0], (eye_mid[1] + nose_tip[1]) / 2.0 + eye_dist * 0.12, eye_dist * 1.35, eye_dist * 1.35, (280, 280)
    )
    _, lips_b64, lips_lbp = crop_zone_patch(
        mouth_mid[0], mouth_mid[1], mouth_width * 1.85, mouth_width * 1.35, (340, 230)
    )
    left_ear_img, left_ear_b64, left_ear_lbp = crop_zone_patch(
        ax1 - abw * 0.08, (eye_mid[1] + nose_tip[1]) / 2.0, abw * 0.48, abh * 0.62, (200, 280)
    )
    right_ear_img, right_ear_b64, right_ear_lbp = crop_zone_patch(
        ax2 + abw * 0.08, (eye_mid[1] + nose_tip[1]) / 2.0, abw * 0.48, abh * 0.62, (200, 280)
    )
    ears_pair_img = np.hstack([left_ear_img, np.full((280, 6, 3), 50, dtype=np.uint8), right_ear_img])
    _, ears_pair_buf = cv2.imencode(".jpg", ears_pair_img, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    ears_pair_b64 = base64.b64encode(ears_pair_buf.tobytes()).decode("ascii")

    cheek_l_img, cheek_l_b64, cheek_l_lbp = crop_zone_patch(
        (eye_left[0] + mouth_left[0]) / 2.0, (eye_left[1] + nose_tip[1]) / 2.0 + eye_dist * 0.18,
        eye_dist * 0.90, eye_dist * 0.90, (240, 240)
    )
    cheek_r_img, cheek_r_b64, cheek_r_lbp = crop_zone_patch(
        (eye_right[0] + mouth_right[0]) / 2.0, (eye_right[1] + nose_tip[1]) / 2.0 + eye_dist * 0.18,
        eye_dist * 0.90, eye_dist * 0.90, (240, 240)
    )
    lab_cheek = cv2.cvtColor(cheek_l_img, cv2.COLOR_BGR2LAB)
    cheek_ab_mean = [
        round(float(np.mean(lab_cheek[:, :, 1])), 2),
        round(float(np.mean(lab_cheek[:, :, 2])), 2),
    ]

    aligned_112 = face_align.norm_crop(working_img, landmark=kps5, image_size=112)
    aligned_gray = cv2.resize(cv2.cvtColor(aligned_112, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    sgx = cv2.Sobel(aligned_gray, cv2.CV_32F, 1, 0, ksize=3)
    sgy = cv2.Sobel(aligned_gray, cv2.CV_32F, 0, 1, ksize=3)
    aligned_edge_vec = np.sqrt(sgx * sgx + sgy * sgy).ravel()
    aligned_edge_vec = aligned_edge_vec / (np.linalg.norm(aligned_edge_vec) + 1e-6)
    _, jaw_chin_b64, _ = crop_zone_patch(
        chin_tip[0], (mouth_mid[1] + chin_tip[1]) / 2.0 + eye_dist * 0.08,
        abw * 1.05, abh * 0.48, (340, 220)
    )
    _, forehead_b64, forehead_lbp = crop_zone_patch(
        eye_mid[0], ay1 - abh * 0.05, abw * 1.15, abh * 0.45, (360, 180)
    )
    _, _, philtrum_lbp = crop_zone_patch(
        (nose_tip[0] + mouth_mid[0]) / 2.0,
        (nose_tip[1] + upper_lip_top[1]) / 2.0,
        max(8.0, nostril_width * 0.75),
        max(8.0, philtrum_len * 1.25),
        (160, 160),
    )

    ov_w, ov_h = abw * 1.50, abh * 1.48
    ov_cx, ov_cy = ax1 + abw / 2.0, ay1 + abh * 0.48
    overlay = extract_centered_padded_patch(restored_roi, ov_cx, ov_cy, ov_w, ov_h)
    ox1 = ov_cx - ov_w / 2.0
    oy1 = ov_cy - ov_h / 2.0
    if pts106 is not None:
        for px, py in pts106:
            cv2.circle(overlay, (int(round(float(px) - ox1)), int(round(float(py) - oy1))), 2, (0, 255, 180), -1)
    else:
        for px, py in kps5:
            cv2.circle(overlay, (int(round(float(px) - ox1)), int(round(float(py) - oy1))), 4, (0, 255, 180), -1)
    overlay_up = cv2.resize(overlay, (380, 420), interpolation=cv2.INTER_CUBIC)
    _, ov_buf = cv2.imencode(".jpg", overlay_up, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    landmark_overlay_b64 = base64.b64encode(ov_buf.tobytes()).decode("ascii")

    return {
        "metrics": {
            "ear_to_ear_span_ratio": round(float(ear_to_ear_span / eye_dist), 3),
            "cheekbone_width_ratio": round(float(cheekbone_span / eye_dist), 3),
            "bigonial_jaw_width_ratio": round(float(bigonial_jaw_span / eye_dist), 3),
            "brow_to_eye_gap_ratio": round(float(brow_to_eye_gap / eye_dist), 3),
            "eye_to_nose_bridge_ratio": round(float(np.linalg.norm(nose_tip - eye_mid)) / eye_dist, 3),
            "nostril_to_eye_span_ratio": round(float(nostril_width / eye_dist), 3),
            "philtrum_length_ratio": round(float(philtrum_len / eye_dist), 3),
            "mouth_width_to_eye_span": round(float(mouth_width / eye_dist), 3),
            "lip_thickness_to_width": round(float(lip_thickness / (mouth_width + 1e-6)), 3),
            "upper_to_lower_lip_balance": round(float(upper_lip_h / (lower_lip_h + 1e-6)), 3),
            "chin_to_jaw_height_ratio": round(float(chin_height / eye_dist), 3),
            "facial_height_to_width_index": round(float(facial_index_ratio), 3),
            "palpebral_eye_width_ratio": round(float(palpebral_eye_w / eye_dist), 3),
            "inner_canthus_span_ratio": round(float(inner_canthus_span / eye_dist), 3),
            "mid_to_lower_face_ratio": round(float(mid_to_lower_face_ratio), 3),
            "lower_third_chin_ratio": round(float(lower_third_chin_ratio), 3),
            "cupids_bow_notch_ratio": round(float(cupids_bow_notch_ratio), 3),
            "canthal_tilt_deg": round(float(canthal_tilt_deg), 2),
            "glabella_brow_gap_ratio": round(float(glabella_brow_gap / eye_dist), 3),
            "brow_span_ratio": round(float(brow_span_avg / eye_dist), 3),
            "nasal_bridge_len_ratio": round(float(nasal_bridge_len / eye_dist), 3),
            "alar_to_mouth_ratio": round(float(alar_to_mouth_ratio), 3),
            "mandibular_taper_ratio": round(float(mandibular_taper_ratio), 3),
            "eye_aperture_ratio": round(float(eye_aperture / eye_dist), 3),
            "jaw_chin_angle_deg": round(float(jaw_chin_angle_deg), 1),
            "cheek_ab_mean": cheek_ab_mean,
            "yaw_symmetry_index": round(float(yaw_symmetry), 3),
            "pitch_ratio": round(float(pitch_ratio), 3),
            "roll_angle_deg": round(float(compute_eye_roll_deg(kps5)), 1),
        },
        "zone_zoom_images": {
            "landmark_mesh_overlay_base64": landmark_overlay_b64,
            "periocular_eyes_zoom_base64": periocular_b64,
            "nose_bridge_zoom_base64": nose_b64,
            "lips_philtrum_zoom_base64": lips_b64,
            "ears_pair_zoom_base64": ears_pair_b64,
            "left_ear_temple_zoom_base64": left_ear_b64,
            "right_ear_temple_zoom_base64": right_ear_b64,
            "left_cheek_zoom_base64": cheek_l_b64,
            "right_cheek_zoom_base64": cheek_r_b64,
            "jaw_chin_zoom_base64": jaw_chin_b64,
            "forehead_hairline_zoom_base64": forehead_b64,
        },
        "_lbp": {
            "periocular": periocular_lbp,
            "nose": nose_lbp,
            "lips": lips_lbp,
            "left_ear": left_ear_lbp,
            "right_ear": right_ear_lbp,
            "cheek_l": cheek_l_lbp,
            "cheek_r": cheek_r_lbp,
            "forehead": forehead_lbp,
            "philtrum": philtrum_lbp,
            "aligned_edge": aligned_edge_vec,
        },
    }


def evaluate_12zone_forensics(
    id_a: str,
    fiswg_a: dict,
    id_b: str,
    fiswg_b: dict,
    ada_sim: float,
    diag_a: dict | None = None,
    diag_b: dict | None = None,
) -> dict:
    m_a, m_b = fiswg_a["metrics"], fiswg_b["metrics"]
    lbp_a, lbp_b = fiswg_a["_lbp"], fiswg_b["_lbp"]

    eye_tex = float(np.dot(lbp_a["periocular"], lbp_b["periocular"]))
    nose_tex = float(np.dot(lbp_a["nose"], lbp_b["nose"]))
    lip_tex = float(np.dot(lbp_a["lips"], lbp_b["lips"]))
    forehead_tex = float(np.dot(lbp_a["forehead"], lbp_b["forehead"]))
    cheek_tex = max(
        float(np.dot(lbp_a["cheek_l"], lbp_b["cheek_l"])),
        float(np.dot(lbp_a["cheek_r"], lbp_b["cheek_r"])),
    )
    ear_tex = max(
        float(np.dot(lbp_a["left_ear"], lbp_b["left_ear"])),
        float(np.dot(lbp_a["right_ear"], lbp_b["right_ear"])),
    )

    zones = []

    def add_zone(name, plain_label, zone_key, is_ok, score_pct, check_hint, simple_obs, tech_obs):
        zones.append({
            "zone": name,
            "plain_name": plain_label,
            "zone_key": zone_key,
            "status": "MATCH" if bool(is_ok) else "VARIANCE",
            "zone_agreement_pct": round(float(np.clip(score_pct, 0.0, 100.0)), 1),
            "what_to_inspect": check_hint,
            "simple_observation": simple_obs,
            "detail": tech_obs,
        })

    eye_ok = bool(eye_tex >= 0.81)
    add_zone(
        "1. Eyes & Eyelid Crease",
        "Eyes & Eyelids",
        "eyes",
        eye_ok,
        eye_tex * 100.0,
        "Compare inner eye corners, eyelid fold, and spacing between the eyes.",
        "Eye shape, eyelid crease, and spacing between both eyes match." if eye_ok else "Eye area looks slightly different (check for glasses glare or squinting).",
        f"Periocular LBP similarity {round(eye_tex * 100.0, 1)}%."
    )

    brow_diff = abs(m_a["brow_to_eye_gap_ratio"] - m_b["brow_to_eye_gap_ratio"])
    brow_ok = bool(brow_diff <= 0.08)
    add_zone(
        "2. Eyebrow Arch & Ridge",
        "Eyebrows",
        "eyes",
        brow_ok,
        max(0.0, (1.0 - brow_diff * 4.0) * 100.0),
        "Check eyebrow thickness, arch curve, and height above the eyes.",
        "Eyebrow shape and height above the eyes match." if brow_ok else "Eyebrow height shifts slightly (common when raising brows or smiling).",
        f"Brow-to-eye gap ratio: {m_a['brow_to_eye_gap_ratio']} vs {m_b['brow_to_eye_gap_ratio']}."
    )

    bridge_diff = abs(m_a["eye_to_nose_bridge_ratio"] - m_b["eye_to_nose_bridge_ratio"])
    nostril_diff = abs(m_a["nostril_to_eye_span_ratio"] - m_b["nostril_to_eye_span_ratio"])
    nose_ok = bool(bridge_diff <= 0.12 and nostril_diff <= 0.12)
    add_zone(
        "3. Nose Bridge & Nostrils",
        "Nose Shape & Width",
        "nose",
        nose_ok,
        ((max(0.0, 1.0 - bridge_diff * 3.0) + max(0.0, 1.0 - nostril_diff * 3.0)) / 2.0) * 100.0,
        "Compare nose length, tip shape, and nostril width.",
        "Nose length and nostril width match closely." if nose_ok else "Nose proportions vary slightly due to camera angle or tilt.",
        f"Bridge ratio {m_a['eye_to_nose_bridge_ratio']} vs {m_b['eye_to_nose_bridge_ratio']}; nostril ratio {m_a['nostril_to_eye_span_ratio']} vs {m_b['nostril_to_eye_span_ratio']} (tex {round(nose_tex * 100.0, 1)}%)."
    )

    ear_diff = abs(m_a["ear_to_ear_span_ratio"] - m_b["ear_to_ear_span_ratio"])
    ear_ok = bool(ear_diff <= 0.24)
    add_zone(
        "4. Ears & Temple Span (L & R)",
        "Ears & Side Profile",
        "ears_pair",
        ear_ok,
        max(0.0, (1.0 - ear_diff * 1.5) * 100.0),
        "Compare outer ear rim, inner folds, and earlobe shape.",
        "Ear position and ear contour match well." if ear_ok else "One ear looks narrower because the head is turned sideways or covered by hair.",
        f"Ear-to-ear cranial ratio {m_a['ear_to_ear_span_ratio']} vs {m_b['ear_to_ear_span_ratio']}; ear texture {round(ear_tex * 100.0, 1)}%."
    )

    cheek_diff = abs(m_a["cheekbone_width_ratio"] - m_b["cheekbone_width_ratio"])
    cheek_ok = bool(cheek_diff <= 0.18)
    add_zone(
        "5. Cheekbones & Malar Contour",
        "Cheekbone Width",
        "left_cheek",
        cheek_ok,
        max(0.0, (1.0 - cheek_diff * 2.0) * 100.0),
        "Check cheekbone fullness and outer cheek curve.",
        "Cheekbone width and face contour match." if cheek_ok else "Cheek width looks slightly different (often caused by smiling or camera distance).",
        f"Cheekbone ratio {m_a['cheekbone_width_ratio']} vs {m_b['cheekbone_width_ratio']}."
    )

    skin_ok = bool(cheek_tex >= 0.81)
    add_zone(
        "6. Cheek Skin & Nasolabial Folds",
        "Skin Texture & Marks",
        "right_cheek",
        skin_ok,
        cheek_tex * 100.0,
        "Look for matching moles, freckles, pores, or smile lines on the cheeks.",
        "Cheek skin texture and natural crease lines are consistent." if skin_ok else "Surface skin texture differs slightly due to screen pixel grain or lighting.",
        f"Malar LBP micro-texture match {round(cheek_tex * 100.0, 1)}%."
    )

    lip_thick_diff = abs(m_a["lip_thickness_to_width"] - m_b["lip_thickness_to_width"])
    lip_bal_diff = abs(m_a["upper_to_lower_lip_balance"] - m_b["upper_to_lower_lip_balance"])
    lips_ok = bool(lip_thick_diff <= 0.10 and lip_bal_diff <= 0.35)
    add_zone(
        "7. Lip Thickness & Cupid's Bow",
        "Lips & Lip Line",
        "lips",
        lips_ok,
        max(0.0, (1.0 - lip_thick_diff * 3.5) * 100.0),
        "Compare upper lip curve (Cupid's bow) and upper vs. lower lip fullness.",
        "Lip shape, thickness, and upper-to-lower lip balance match." if lips_ok else "Lip fullness shifts slightly (check if mouth is open or smiling in one photo).",
        f"Lip thickness {m_a['lip_thickness_to_width']} vs {m_b['lip_thickness_to_width']}; balance {m_a['upper_to_lower_lip_balance']} vs {m_b['upper_to_lower_lip_balance']} (tex {round(lip_tex * 100.0, 1)}%)."
    )

    mouth_diff = abs(m_a["mouth_width_to_eye_span"] - m_b["mouth_width_to_eye_span"])
    phil_diff = abs(m_a["philtrum_length_ratio"] - m_b["philtrum_length_ratio"])
    mouth_ok = bool(mouth_diff <= 0.15 and phil_diff <= 0.12)
    add_zone(
        "8. Mouth Width & Philtrum Length",
        "Mouth Width",
        "lips",
        mouth_ok,
        max(0.0, (1.0 - mouth_diff * 2.5) * 100.0),
        "Check mouth corner alignment beneath the eyes and space below the nose.",
        "Mouth width and nose-to-lip spacing match." if mouth_ok else "Mouth width widens slightly due to expression.",
        f"Mouth width ratio {m_a['mouth_width_to_eye_span']} vs {m_b['mouth_width_to_eye_span']}; philtrum {m_a['philtrum_length_ratio']} vs {m_b['philtrum_length_ratio']}."
    )

    jaw_diff = abs(m_a["bigonial_jaw_width_ratio"] - m_b["bigonial_jaw_width_ratio"])
    chin_diff = abs(m_a["chin_to_jaw_height_ratio"] - m_b["chin_to_jaw_height_ratio"])
    jaw_ok = bool(jaw_diff <= 0.20 and chin_diff <= 0.15)
    add_zone(
        "9. Jawline & Chin Geometry",
        "Jawline & Chin",
        "jaw_chin",
        jaw_ok,
        max(0.0, (1.0 - (jaw_diff + chin_diff) * 1.5) * 100.0),
        "Compare lower jaw angle and chin depth below the lower lip.",
        "Jawline shape and chin height match." if jaw_ok else "Lower jaw/chin shows slight difference (check for facial hair or chin tilt).",
        f"Bigonial jaw ratio {m_a['bigonial_jaw_width_ratio']} vs {m_b['bigonial_jaw_width_ratio']}; chin ratio {m_a['chin_to_jaw_height_ratio']} vs {m_b['chin_to_jaw_height_ratio']}."
    )

    min_yaw = min(m_a["yaw_symmetry_index"], m_b["yaw_symmetry_index"])
    pitch_diff = abs(m_a.get("pitch_ratio", 1.0) - m_b.get("pitch_ratio", 1.0))
    roll_diff = abs(m_a["roll_angle_deg"] - m_b["roll_angle_deg"])
    pose_ok = bool(min_yaw >= 0.65 and pitch_diff <= 0.45 and roll_diff <= 20.0)
    angle_score = (
        (min_yaw * 0.50)
        + (max(0.0, 1.0 - pitch_diff * 1.2) * 0.25)
        + (max(0.0, 1.0 - roll_diff / 45.0) * 0.25)
    ) * 100.0
    add_zone(
        "10. Head Angle & 3-Axis Pose (Yaw / Pitch / Roll)",
        "Head Angle (Yaw/Pitch/Roll)",
        "landmark_mesh",
        pose_ok,
        angle_score,
        "Check whether the head is turned sideways (yaw), tilted up/down (pitch), or tilted sideways (roll).",
        "Both faces have compatible frontal head angles." if pose_ok else "Head angle (yaw, pitch, or roll) differs between photos, which can lower 2D AI scores.",
        f"Yaw sym {round(min_yaw, 2)}; Pitch {m_a.get('pitch_ratio', 1.0)} vs {m_b.get('pitch_ratio', 1.0)}; Roll {m_a['roll_angle_deg']}° vs {m_b['roll_angle_deg']}°."
    )

    fh_ok = bool(forehead_tex >= 0.82)
    add_zone(
        "11. Forehead & Hairline Contour",
        "Forehead & Hairline",
        "forehead",
        fh_ok,
        forehead_tex * 100.0,
        "Compare forehead height, hairline shape, and temple hair growth.",
        "Forehead shape and hairline contour align well." if fh_ok else "Forehead/hairline differs slightly (check for hairstyle change, cap, or shadow).",
        f"Upper forehead LBP texture similarity {round(forehead_tex * 100.0, 1)}%."
    )

    f_idx_diff = abs(m_a["facial_height_to_width_index"] - m_b["facial_height_to_width_index"])
    shape_ok = bool(f_idx_diff <= 0.16)
    add_zone(
        "12. Overall Facial Height-to-Width",
        "Overall Face Shape",
        "enhanced_full",
        shape_ok,
        max(0.0, (1.0 - f_idx_diff * 2.5) * 100.0),
        "Compare overall oval/round/square face length-to-width balance.",
        "Overall face length-to-width proportions match." if shape_ok else "Face proportions appear slightly stretched by phone camera lens distance.",
        f"Facial index ratio {m_a['facial_height_to_width_index']} vs {m_b['facial_height_to_width_index']}."
    )

    palp_diff = abs(m_a["palpebral_eye_width_ratio"] - m_b["palpebral_eye_width_ratio"])
    canth_diff = abs(m_a["inner_canthus_span_ratio"] - m_b["inner_canthus_span_ratio"])
    eye_geom_ok = bool(palp_diff <= 0.08 and canth_diff <= 0.10)
    add_zone(
        "13. Eye Corner & Palpebral Span",
        "Eye Width & Spacing",
        "eyes",
        eye_geom_ok,
        max(0.0, (1.0 - (palp_diff + canth_diff) * 2.5) * 100.0),
        "Compare inner-to-outer eye corner width and bridge spacing between inner eye corners.",
        "Eye corner width and inner eye spacing match." if eye_geom_ok else "Eye corner spacing varies slightly due to angle or glasses refraction.",
        f"Palpebral width {m_a['palpebral_eye_width_ratio']} vs {m_b['palpebral_eye_width_ratio']}; inner canthus {m_a['inner_canthus_span_ratio']} vs {m_b['inner_canthus_span_ratio']}."
    )

    thirds_diff = abs(m_a["mid_to_lower_face_ratio"] - m_b["mid_to_lower_face_ratio"])
    thirds_ok = bool(thirds_diff <= 0.14)
    add_zone(
        "14. Mid-Face to Lower-Face Thirds",
        "Facial Thirds Balance",
        "landmark_mesh",
        thirds_ok,
        max(0.0, (1.0 - thirds_diff * 2.5) * 100.0),
        "Compare vertical distance from eyes-to-nose against nose-to-chin.",
        "Mid-face to lower-face vertical proportions match." if thirds_ok else "Vertical facial thirds shift slightly due to head pitch (tilting up/down).",
        f"Mid/lower thirds ratio {m_a['mid_to_lower_face_ratio']} vs {m_b['mid_to_lower_face_ratio']}."
    )

    lower_diff = abs(m_a["lower_third_chin_ratio"] - m_b["lower_third_chin_ratio"])
    lower_ok = bool(lower_diff <= 0.45)
    add_zone(
        "15. Nose-to-Lip & Chin Harmony",
        "Lower Face Alignment",
        "lips",
        lower_ok,
        max(0.0, (1.0 - lower_diff * 1.1) * 100.0),
        "Compare upper lip/philtrum height relative to chin depth.",
        "Lower-face philtrum-to-chin balance matches." if lower_ok else "Lower-face balance shifts slightly (common when mouth is open or smiling).",
        f"Lower-third chin ratio {m_a['lower_third_chin_ratio']} vs {m_b['lower_third_chin_ratio']}."
    )

    ear_tex_ok = bool(ear_tex >= 0.65)
    add_zone(
        "16. Ear & Temple Micro-Texture",
        "Ear Ridge Detail",
        "ears_pair",
        ear_tex_ok,
        ear_tex * 100.0,
        "Inspect fine helix/antihelix ear ridges and temple hairline boundary.",
        "Ear contour and temple texture are consistent." if ear_tex_ok else "Ear detail differs slightly (check for hair covering ear or side angle).",
        f"Ear/temple LBP+edge texture match {round(ear_tex * 100.0, 1)}%."
    )

    phil_tex = float(np.dot(lbp_a["philtrum"], lbp_b["philtrum"]))
    notch_diff = abs(m_a["cupids_bow_notch_ratio"] - m_b["cupids_bow_notch_ratio"])
    phil_ok = bool(phil_tex >= 0.72 and notch_diff <= 0.035)
    phil_score = ((phil_tex * 0.65) + (max(0.0, 1.0 - notch_diff * 12.0) * 0.35)) * 100.0
    add_zone(
        "17. Philtral Dimple & Cupid's Bow Notch (Subnasale–Labiale Superius)",
        "Philtral Groove & Lip Notch",
        "lips",
        phil_ok,
        phil_score,
        "Compare the central philtral groove depth beneath the nasal septum and the Cupid's bow V-notch dip.",
        "Central philtral dimple depth and Cupid's bow notch contour match." if phil_ok else "Philtral groove shading or Cupid's bow notch differs slightly (check lighting shadow or lip tension).",
        f"Subnasale–Labiale Superius depth-texture {round(phil_tex * 100.0, 1)}%; Cupid's bow notch ratio {m_a['cupids_bow_notch_ratio']} vs {m_b['cupids_bow_notch_ratio']}."
    )

    tilt_diff = abs(m_a["canthal_tilt_deg"] - m_b["canthal_tilt_deg"])
    tilt_ok = bool(tilt_diff <= 4.5)
    add_zone(
        "18. Canthal Tilt & Palpebral Axis (Entocanthion–Exocanthion)",
        "Eye Slant / Canthal Tilt",
        "eyes",
        tilt_ok,
        max(0.0, (1.0 - tilt_diff / 12.0) * 100.0),
        "Compare the upward/downward slant between inner (entocanthion) and outer (exocanthion) eye corners.",
        "Eye corner slant (canthal tilt) matches closely." if tilt_ok else "Canthal tilt differs slightly due to head pitch or camera lens angle.",
        f"Canthal tilt {m_a['canthal_tilt_deg']}° vs {m_b['canthal_tilt_deg']}° (Δ {round(tilt_diff, 2)}°)."
    )

    glab_diff = abs(m_a["glabella_brow_gap_ratio"] - m_b["glabella_brow_gap_ratio"])
    bspan_diff = abs(m_a["brow_span_ratio"] - m_b["brow_span_ratio"])
    glab_ok = bool(glab_diff <= 0.10 and bspan_diff <= 0.12)
    add_zone(
        "19. Glabella Span & Brow Length (Superciliary)",
        "Inner Brow Spacing",
        "eyes",
        glab_ok,
        ((max(0.0, 1.0 - glab_diff * 3.5) + max(0.0, 1.0 - bspan_diff * 3.0)) / 2.0) * 100.0,
        "Compare the gap between the inner eyebrows (glabella) and full eyebrow arc length.",
        "Glabella spacing and eyebrow span match." if glab_ok else "Brow spacing shifts slightly (check for frowning or grooming differences).",
        f"Glabella gap {m_a['glabella_brow_gap_ratio']} vs {m_b['glabella_brow_gap_ratio']}; brow span {m_a['brow_span_ratio']} vs {m_b['brow_span_ratio']}."
    )

    nb_diff = abs(m_a["nasal_bridge_len_ratio"] - m_b["nasal_bridge_len_ratio"])
    am_diff = abs(m_a["alar_to_mouth_ratio"] - m_b["alar_to_mouth_ratio"])
    nasal_prop_ok = bool(nb_diff <= 0.12 and am_diff <= 0.14)
    add_zone(
        "20. Nasal Radix-to-Tip & Alar Ratio (Sellion–Pronasale)",
        "Nasal Bridge & Alar Proportion",
        "nose",
        nasal_prop_ok,
        ((max(0.0, 1.0 - nb_diff * 3.0) + max(0.0, 1.0 - am_diff * 2.5)) / 2.0) * 100.0,
        "Compare nasal bridge length from root (sellion) to tip (pronasale) and nostril-to-mouth width ratio.",
        "Nasal bridge length and nostril-to-mouth proportion match." if nasal_prop_ok else "Nasal bridge ratio differs slightly due to head pitch or camera distance.",
        f"Sellion–Pronasale {m_a['nasal_bridge_len_ratio']} vs {m_b['nasal_bridge_len_ratio']}; alar/mouth {m_a['alar_to_mouth_ratio']} vs {m_b['alar_to_mouth_ratio']}."
    )

    lip_tex_ok = bool(lip_tex >= 0.78)
    add_zone(
        "21. Oral Commissure & Vermilion Texture (Cheilion–Labiale)",
        "Lip Texture & Corners",
        "lips",
        lip_tex_ok,
        lip_tex * 100.0,
        "Inspect fine vermilion border creases and mouth corner (cheilion) contours.",
        "Lip surface texture and mouth corner detail match." if lip_tex_ok else "Perioral texture differs slightly due to lipstick, facial hair, or lighting.",
        f"Perioral LBP+edge texture match {round(lip_tex * 100.0, 1)}%."
    )

    taper_diff = abs(m_a["mandibular_taper_ratio"] - m_b["mandibular_taper_ratio"])
    taper_ok = bool(taper_diff <= 0.08)
    add_zone(
        "22. Mandibular Taper (Gonion-to-Zygion)",
        "Jaw-to-Cheek Taper",
        "jaw_chin",
        taper_ok,
        max(0.0, (1.0 - taper_diff * 4.0) * 100.0),
        "Compare how the face tapers from the cheekbones (zygion) down to the jaw angles (gonion).",
        "Cheekbone-to-jawline taper matches." if taper_ok else "Jawline taper varies slightly (check for beard/hairline or camera lens distortion).",
        f"Gonion/Zygion taper {m_a['mandibular_taper_ratio']} vs {m_b['mandibular_taper_ratio']}."
    )

    bilat_cheek = min(
        float(np.dot(lbp_a["cheek_l"], lbp_b["cheek_l"])),
        float(np.dot(lbp_a["cheek_r"], lbp_b["cheek_r"])),
    )
    bilat_ok = bool(bilat_cheek >= 0.74)
    add_zone(
        "23. Bilateral Malar Consistency (Left & Right Cheeks)",
        "Both Cheeks Consistency",
        "left_cheek",
        bilat_ok,
        bilat_cheek * 100.0,
        "Verify both left and right cheek regions agree simultaneously (detects partial occlusions or half-face swaps).",
        "Both left and right cheek regions are mutually consistent." if bilat_ok else "One cheek differs in lighting, shadow, or hair occlusion.",
        f"Min bilateral malar LBP+edge match {round(bilat_cheek * 100.0, 1)}%."
    )

    nose_tex_ok = bool(nose_tex >= 0.78)
    add_zone(
        "24. Nasal Dorsum & Glabella Micro-Texture (Nasion–Dorsum)",
        "Nose Bridge Texture",
        "nose",
        nose_tex_ok,
        nose_tex * 100.0,
        "Inspect nasal bridge shading, pores, and glabella ridge continuity.",
        "Nasal bridge and dorsum shading match closely." if nose_tex_ok else "Nasal bridge shading differs slightly due to specular glare or glasses nose-pads.",
        f"Nasal dorsum LBP+edge texture match {round(nose_tex * 100.0, 1)}%."
    )

    aper_diff = abs(m_a["eye_aperture_ratio"] - m_b["eye_aperture_ratio"])
    aper_ok = bool(aper_diff <= 0.055)
    add_zone(
        "25. Palpebral Aperture Height (Superior–Inferior Palpebrale)",
        "Eyelid Opening Height",
        "eyes",
        aper_ok,
        max(0.0, (1.0 - aper_diff * 8.0) * 100.0),
        "Compare vertical eyelid opening height between upper and lower lash lines.",
        "Eyelid opening height matches." if aper_ok else "Eyelid openness differs slightly (blinking, squinting, or downward gaze).",
        f"Palpebral aperture ratio {m_a['eye_aperture_ratio']} vs {m_b['eye_aperture_ratio']}."
    )

    jangle_diff = abs(m_a["jaw_chin_angle_deg"] - m_b["jaw_chin_angle_deg"])
    jangle_ok = bool(jangle_diff <= 9.0)
    add_zone(
        "26. Mandibular Chin Angle (Gonion–Gnathion–Gonion)",
        "Chin Point & Jaw Angle",
        "jaw_chin",
        jangle_ok,
        max(0.0, (1.0 - jangle_diff / 25.0) * 100.0),
        "Compare the angular convergence from both jaw corners to the chin tip (pointed vs square chin).",
        "Chin-to-jaw convergence angle matches." if jangle_ok else "Chin angle shifts slightly due to head tilt or beard shadow.",
        f"Jaw–chin angle {m_a['jaw_chin_angle_deg']}° vs {m_b['jaw_chin_angle_deg']}° (Δ {round(jangle_diff, 1)}°)."
    )

    ab_a, ab_b = m_a["cheek_ab_mean"], m_b["cheek_ab_mean"]
    delta_ab = math.sqrt((ab_a[0] - ab_b[0]) ** 2 + (ab_a[1] - ab_b[1]) ** 2)
    chrom_ok = bool(delta_ab <= 14.0)
    add_zone(
        "27. Normalized Skin Chrominance (CIE LAB a*/b* ΔE)",
        "Skin Tone Consistency",
        "right_cheek",
        chrom_ok,
        max(0.0, (1.0 - delta_ab / 35.0) * 100.0),
        "Compare white-balance-normalized cheek skin chrominance (CIE LAB a*/b*).",
        "Normalized skin chrominance tone is consistent." if chrom_ok else "Skin chrominance shifts slightly due to warm/cool screen color cast.",
        f"CIE LAB Δ(a*, b*) = {round(delta_ab, 2)}."
    )

    aligned_edge_sim = float(np.dot(lbp_a["aligned_edge"], lbp_b["aligned_edge"]))
    aligned_edge_ok = bool(aligned_edge_sim >= 0.72)
    add_zone(
        "28. Aligned Full-Face Structural Contour (112×112 Sobel)",
        "Full-Face Edge Structure",
        "enhanced_full",
        aligned_edge_ok,
        aligned_edge_sim * 100.0,
        "Compare pose-normalized full-face structural edge contours across the aligned face.",
        "Overall aligned facial edge structure matches closely." if aligned_edge_ok else "Aligned structural contours vary due to expression, glasses, or heavy blur.",
        f"Aligned 32×32 Sobel contour similarity {round(aligned_edge_sim * 100.0, 1)}%."
    )

    # Check 29: Age-Progression & Bone-Anchored Craniofacial Invariance
    age_a = (diag_a or {}).get("estimated_age")
    age_b = (diag_b or {}).get("estimated_age")
    gen_a = (diag_a or {}).get("estimated_gender")
    gen_b = (diag_b or {}).get("estimated_gender")
    age_gap = abs(int(age_a) - int(age_b)) if (age_a is not None and age_b is not None) else 0
    min_age = min(int(age_a), int(age_b)) if (age_a is not None and age_b is not None) else 25
    gender_consistent = (gen_a == gen_b) if (gen_a and gen_b) else True

    if age_gap >= 6 and min_age < 18:
        age_regime = "CHILD_TO_ADULT_GROWTH"
    elif age_gap >= 10:
        age_regime = "ADULT_AGING_PROGRESSION"
    else:
        age_regime = "SAME_ERA_COMPARISON"

    # Bone-anchored orbital & craniofacial checks (most invariant to aging/growth)
    bone_indices = [2, 3, 4, 12, 17, 18, 19, 21]  # Nose, Ears, Cheekbones, Eye Span, Canthal Tilt, Glabella, Nasal Bridge, Jaw Taper
    bone_scores = [zones[i]["zone_agreement_pct"] for i in bone_indices if i < len(zones)]
    bone_mean_pct = round(float(np.mean(bone_scores)) if bone_scores else 0.0, 1)
    age_inv_ok = bool(bone_mean_pct >= 72.0 and gender_consistent)

    if age_regime == "SAME_ERA_COMPARISON":
        age_obs = f"Both photos appear from a similar age era (~{age_a} vs ~{age_b} yrs); bone-anchored features agree {bone_mean_pct}%."
    elif age_inv_ok:
        age_obs = (
            f"Detected ~{age_gap}-year age difference ({age_a} vs {age_b} yrs, {age_regime.replace('_', ' ').lower()}). "
            f"Age-invariant bone-anchored orbital & nasal ratios still match ({bone_mean_pct}%), explaining soft-tissue skin/jaw aging differences."
        )
    else:
        age_obs = (
            f"Estimated ages ~{age_a} vs ~{age_b} yrs (gap {age_gap} yrs); bone-anchored craniofacial ratios only agree {bone_mean_pct}%."
        )

    add_zone(
        "29. Age-Progression & Bone-Anchored Invariance",
        "Age Growth & Bone Match",
        "landmark_mesh",
        age_inv_ok,
        bone_mean_pct if gender_consistent else min(bone_mean_pct, 45.0),
        "Across years of growth/aging, skin texture and jaw fullness change while orbital spacing, nasal root, and ear contours stay stable.",
        age_obs,
        f"Est. age {age_a} vs {age_b} yrs (Δ {age_gap}y, {age_regime}); gender {gen_a} vs {gen_b}; bone-anchored mean {bone_mean_pct}%."
    )

    age_progression_info = {
        "age_a": age_a,
        "age_b": age_b,
        "age_gap_years": age_gap,
        "regime": age_regime,
        "gender_a": gen_a,
        "gender_b": gen_b,
        "gender_consistent": bool(gender_consistent),
        "bone_anchored_agreement_pct": bone_mean_pct,
        "age_invariant_match": age_inv_ok,
    }

    matched_zones = [z for z in zones if z["status"] == "MATCH"]
    varied_zones = [z for z in zones if z["status"] == "VARIANCE"]
    matched_plain = [z["plain_name"] for z in matched_zones]
    varied_plain = [z["plain_name"] for z in varied_zones]

    # Sort discrepancies from lowest agreement % to highest so worst mismatches surface first
    varied_sorted = sorted(varied_zones, key=lambda z: z["zone_agreement_pct"])
    matched_sorted = sorted(matched_zones, key=lambda z: z["zone_agreement_pct"], reverse=True)

    what_to_look_for = [
        {
            "zone_key": z["zone_key"],
            "feature": z["plain_name"],
            "agreement_pct": z["zone_agreement_pct"],
            "inspect_hint": z["what_to_inspect"],
            "observation": z["simple_observation"],
        }
        for z in varied_sorted[:6]
    ]
    strongest_matches = [
        {
            "zone_key": z["zone_key"],
            "feature": z["plain_name"],
            "agreement_pct": z["zone_agreement_pct"],
        }
        for z in matched_sorted[:5]
    ]

    if ada_sim >= 0.42 and len(matched_zones) >= int(len(zones) * 0.55) and len(varied_zones) <= 10:
        simple_gist = (
            f"Same Person Confirmed: {id_a} and {id_b} match on AI facial recognition and "
            f"{len(matched_zones)} out of {len(zones)} facial features ({', '.join(matched_plain[:5])})."
        )
        tech_summary = (
            f"LIKELY SAME PERSON — Deep similarity {round(ada_sim, 4)} with {len(matched_zones)}/{len(zones)} FISWG checks matched."
        )
    elif ada_sim >= 0.30 or len(matched_zones) >= int(len(zones) * 0.65):
        top_var_txt = ", ".join(f"{z['plain_name']} ({z['zone_agreement_pct']}%)" for z in varied_sorted[:3])
        simple_gist = (
            f"Visual Check Needed: {len(matched_zones)}/{len(zones)} features match, but discrepancies were found in "
            f"{top_var_txt or 'several zones'}. Inspect those zoomed features before approving."
        )
        tech_summary = (
            f"MANUAL REVIEW RECOMMENDED — Deep similarity {round(ada_sim, 4)}; {len(matched_zones)}/{len(zones)} matched, {len(varied_zones)} discrepancies."
        )
    else:
        top_var_txt = ", ".join(f"{z['plain_name']} ({z['zone_agreement_pct']}%)" for z in varied_sorted[:4])
        simple_gist = (
            f"Different People / Clear Discrepancies: The faces disagree on AI recognition and show clear differences in "
            f"{top_var_txt or ', '.join(varied_plain[:4])}."
        )
        tech_summary = (
            f"LIKELY DIFFERENT INDIVIDUALS — Low deep similarity ({round(ada_sim, 4)}) with discrepancies across {len(varied_zones)}/{len(zones)} checks."
        )

    return {
        "simple_gist": simple_gist,
        "human_readable_summary": tech_summary,
        "matched_count": int(len(matched_zones)),
        "total_zones": int(len(zones)),
        "what_to_look_for": what_to_look_for,
        "strongest_matches": strongest_matches,
        "age_progression_analysis": age_progression_info,
        "zone_by_zone_analysis": zones,
    }


# =====================================================================
# 3. TELEMETRY, LIVENESS & MULTI-VIEW EMBEDDING HELPERS
# =====================================================================

def analyze_image_telemetry(img: np.ndarray, face_obj) -> dict:
    h, w, _ = img.shape
    x1, y1, x2, y2 = [int(v) for v in face_obj.bbox[:4]]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return {
            "image_resolution": f"{w}x{h}",
            "face_box_pixels": "0x0",
            "face_area_px": 0,
            "detection_confidence": round(float(face_obj.det_score), 4),
            "raw_blur_score": 0.0,
            "raw_brightness": 0.0,
            "estimated_age": int(getattr(face_obj, "age", 0) or 0),
            "estimated_gender": str(getattr(face_obj, "sex", "") or "Unknown"),
            "telemetry_notes": ["OUT_OF_BOUNDS_BBOX"],
        }

    face_crop = img[y1:y2, x1:x2]
    gray_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)

    blur_variance = float(cv2.Laplacian(gray_face, cv2.CV_64F).var())
    brightness = float(np.mean(gray_face))
    face_w, face_h = int(x2 - x1), int(y2 - y1)

    quality_flags = []
    if blur_variance < 55.0:
        quality_flags.append("LOW_SHARPNESS_ENHANCED")
    if brightness < 55.0:
        quality_flags.append("DARK_IMAGE_GAMMA_BOOSTED")
    elif brightness > 205.0:
        quality_flags.append("BRIGHT_GLARE_NORMALIZED")

    est_age = getattr(face_obj, "age", None)
    est_sex = getattr(face_obj, "sex", None)

    return {
        "image_resolution": f"{w}x{h}",
        "face_box_pixels": f"{face_w}x{face_h}",
        "face_area_px": int(face_w * face_h),
        "detection_confidence": round(float(face_obj.det_score), 4),
        "raw_blur_score": round(blur_variance, 2),
        "raw_brightness": round(brightness, 2),
        "estimated_age": int(est_age) if est_age is not None else None,
        "estimated_gender": str(est_sex) if est_sex is not None else None,
        "telemetry_notes": quality_flags if quality_flags else ["CLEAR"],
    }


def analyze_screen_spoof_signals(img: np.ndarray, face_obj, liveness: dict) -> dict:
    """
    Detects whether a photo was captured from a digital screen (monitor/phone/tablet)
    using 2D FFT periodic moire harmonics, specular glare hotspots, RGB subpixel variance,
    and MiniFASNetV2 liveness advisory.
    """
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in face_obj.bbox[:4]]
    pad_x, pad_y = max(10, int((x2 - x1) * 0.35)), max(10, int((y2 - y1) * 0.35))
    rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    rx2, ry2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    roi = img[ry1:ry2, rx1:rx2] if (rx2 > rx1 and ry2 > ry1) else img

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    small_gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)

    # 1. 2D FFT periodic moire peak ratio (high-frequency grid harmonics)
    f_shift = np.fft.fftshift(np.fft.fft2(small_gray))
    mag = np.log1p(np.abs(f_shift))
    cy, cx = 64, 64
    yy, xx = np.ogrid[:128, :128]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    hf_mask = (dist >= 14.0) & (dist <= 58.0)
    hf_vals = mag[hf_mask]
    fft_moire_ratio = float(np.max(hf_vals) / (np.median(hf_vals) + 1e-6)) if hf_vals.size else 1.0

    # 2. Specular screen glare hotspots (high V, low S in HSV)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    glare_pixels = np.count_nonzero((hsv[:, :, 2] >= 242) & (hsv[:, :, 1] <= 35))
    glare_pct = float(glare_pixels) / float(max(1, roi.shape[0] * roi.shape[1])) * 100.0

    # 3. High-frequency RGB subpixel / color-fringe energy
    roi_f = cv2.resize(roi, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    rg_lap = float(cv2.Laplacian(roi_f[:, :, 2] - roi_f[:, :, 1], cv2.CV_32F).var())
    bg_lap = float(cv2.Laplacian(roi_f[:, :, 0] - roi_f[:, :, 1], cv2.CV_32F).var())
    subpixel_energy = (rg_lap + bg_lap) / 2.0

    signals = []
    score = 0.0
    if fft_moire_ratio >= 2.35:
        signals.append("FFT_MOIRE_GRID")
        score += 35.0
    if glare_pct >= 1.2:
        signals.append("SPECULAR_SCREEN_GLARE")
        score += 25.0
    if subpixel_energy >= 180.0:
        signals.append("RGB_SUBPIXEL_PATTERN")
        score += 20.0
    if not liveness.get("is_live", True) and liveness.get("spoof_probability", 0.0) >= 0.60:
        signals.append("LIVENESS_SCREEN_ADVISORY")
        score += 25.0

    screen_pct = round(float(np.clip(score, 0.0, 100.0)), 1)
    return {
        "likely_screen_capture": bool(screen_pct >= 45.0),
        "screen_confidence_pct": screen_pct,
        "signals": signals if signals else ["NATURAL_CAMERA_SURFACE"],
        "fft_moire_ratio": round(fft_moire_ratio, 3),
        "glare_pct": round(glare_pct, 2),
        "subpixel_energy": round(subpixel_energy, 1),
    }


def compute_liveness(img: np.ndarray, bbox: np.ndarray, scale: float = 2.7) -> dict:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    box_w, box_h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = x1 + box_w / 2.0, y1 + box_h / 2.0

    new_size = max(box_w, box_h) * scale
    square_patch = extract_centered_padded_patch(
        img, cx, cy, new_size, new_size, border_value=(0, 0, 0)
    )
    crop = cv2.resize(square_patch, (80, 80))
    blob = np.transpose(crop.astype(np.float32), (2, 0, 1))[None, ...]

    logits = liveness_session.run(None, {liveness_input: blob})[0][0]
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / np.sum(exp_logits)

    real_score = float(probs[1])
    spoof_score = float(probs[0] + probs[2])
    return {
        "is_live": bool(real_score >= 0.75),
        "live_probability": round(real_score, 4),
        "spoof_probability": round(spoof_score, 4),
        "advisory_note": "Advisory only: phone-to-screen captures are never auto-rejected by liveness.",
    }


def analyze_face_occlusion_and_pose(img: np.ndarray, face_obj, metrics: dict) -> dict:
    """Detects hidden/occluded facial regions (glasses glare, masks, hair, shadows) and head angle."""
    aligned = face_align.norm_crop(img, landmark=face_obj.kps, image_size=112)
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(aligned, cv2.COLOR_BGR2HSV)

    upper = gray[18:52, 16:96]   # Eyes & brows
    mid = gray[48:78, 22:90]     # Nose & cheeks
    lower = gray[74:106, 24:88]  # Mouth & chin

    upper_std = float(np.std(upper))
    mid_std = float(np.std(mid))
    lower_std = float(np.std(lower))
    upper_glare = float(np.count_nonzero((hsv[18:52, 16:96, 2] >= 240) & (hsv[18:52, 16:96, 1] <= 40))) / float(upper.size) * 100.0

    flags = []
    if upper_glare >= 4.0:
        flags.append("EYE_GLASSES_OR_GLARE_OCCLUSION")
    elif upper_std < 14.0:
        flags.append("UPPER_FACE_HIDDEN_OR_SHADOWED")
    if mid_std < 13.0:
        flags.append("MID_FACE_OCCLUDED")
    if lower_std < 13.5:
        flags.append("LOWER_FACE_MASK_OR_OCCLUDED")
    if metrics.get("yaw_symmetry_index", 1.0) < 0.70:
        flags.append("SIDE_YAW_ANGLE")
    if metrics.get("pitch_ratio", 1.0) < 0.65 or metrics.get("pitch_ratio", 1.0) > 1.85:
        flags.append("HEAD_PITCH_TILT")

    return {
        "occlusion_detected": bool(any("OCCLUD" in f or "HIDDEN" in f or "GLARE" in f for f in flags)),
        "flags": flags if flags else ["UNOBSTRUCTED_FRONTAL"],
        "band_contrast": {
            "upper_eyes": round(upper_std, 1),
            "mid_nose_cheeks": round(mid_std, 1),
            "lower_mouth_chin": round(lower_std, 1),
        },
    }


def extract_adaface_multi_view(
    img: np.ndarray,
    face_obj,
    blur_score: float,
    gfpgan_restored_img: np.ndarray | None = None,
    yaw_symmetry: float = 1.0,
    highres_roi_bundle: tuple | None = None,
):
    aligned_raw_bgr = face_align.norm_crop(img, landmark=face_obj.kps, image_size=112)
    if highres_roi_bundle is not None:
        roi_up, _, _, _, sf = highres_roi_bundle
        enhanced_bgr = face_align.norm_crop(roi_up, landmark=sf.kps, image_size=112)
        enhancement_steps = ["DOSSIER_CUT_PRE_ENHANCE", "TEXTURE_INTACT_ADAFACE_ALIGN"]
    else:
        enhanced_bgr, enhancement_steps = always_on_forensic_restore(aligned_raw_bgr)

    def run_single(img_112):
        blob = ((img_112.astype(np.float32) / 255.0) - 0.5) / 0.5
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        outputs = adaface_session.run(None, {adaface_input: blob})
        emb = outputs[0][0]
        norm = float(outputs[1][0][0]) if len(outputs) > 1 else float(np.linalg.norm(emb))
        return emb / (np.linalg.norm(emb) + 1e-8), norm

    emb_raw_bgr, q_raw = run_single(aligned_raw_bgr)
    emb_enh_bgr, q_enh = run_single(enhanced_bgr)
    emb_flip_bgr, _ = run_single(cv2.flip(enhanced_bgr, 1))
    tta_sum = emb_enh_bgr + emb_flip_bgr
    emb_tta_bgr = tta_sum / (np.linalg.norm(tta_sum) + 1e-8)

    # Pose-normalized half-face frontalization for angled/partially occluded faces
    left_std = float(np.std(enhanced_bgr[:, :56]))
    right_std = float(np.std(enhanced_bgr[:, 56:]))
    if left_std >= right_std:
        best_half = enhanced_bgr[:, :56]
        pose_sym_img = np.hstack([best_half, cv2.flip(best_half, 1)])
    else:
        best_half = enhanced_bgr[:, 56:]
        pose_sym_img = np.hstack([cv2.flip(best_half, 1), best_half])
    pose_sym_img = cv2.addWeighted(pose_sym_img, 0.70, enhanced_bgr, 0.30, 0)
    emb_pose_sym, _ = run_single(pose_sym_img)
    if yaw_symmetry < 0.75:
        enhancement_steps.append("HALF_FACE_POSE_FRONTALIZATION")

    return {
        "raw_bgr": emb_raw_bgr,
        "enh_bgr": emb_enh_bgr,
        "flip_bgr": emb_flip_bgr,
        "tta_bgr": emb_tta_bgr,
        "pose_sym_bgr": emb_pose_sym,
    }, round(float(max(q_raw, q_enh)), 2), enhancement_steps


def _prepare_compreface_retry_bytes(img_bytes: bytes, min_side: int = 380) -> bytes:
    """Adds neutral studio headroom/padding and ensures >=min_side px for CompreFace's internal detector."""
    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return img_bytes
    h, w = img.shape[:2]
    if max(h, w) < min_side:
        scale = float(min_side) / float(max(1, max(h, w)))
        img = cv2.resize(
            img,
            (max(8, int(round(w * scale))), max(8, int(round(h * scale)))),
            interpolation=cv2.INTER_LANCZOS4,
        )
        h, w = img.shape[:2]
    pad = max(24, int(round(max(h, w) * 0.14)))
    padded = cv2.copyMakeBorder(
        img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(68, 72, 80)
    )
    _, enc = cv2.imencode(".jpg", padded, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return enc.tobytes()


async def query_compreface(
    ref_bytes: bytes,
    probe_bytes: bytes,
    api_key: str,
    raw_ref_bytes: bytes | None = None,
    raw_probe_bytes: bytes | None = None,
):
    ui_key = api_key.strip()
    effective_key = ui_key or DEFAULT_COMPREFACE_KEY
    key_source = "ui_input" if ui_key else ("env_file" if DEFAULT_COMPREFACE_KEY else "none")
    if not effective_key:
        return None, {
            "sent": False,
            "endpoint": COMPREFACE_VERIFY_URL,
            "api_key_source": "none",
            "http_status": None,
            "latency_ms": 0.0,
            "similarity": None,
            "error": "No CompreFace API key provided (set COMPREFACE_API_KEY in .env or UI).",
        }
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            attempts = [
                (ref_bytes, probe_bytes, {"det_prob_threshold": "0.5"}),
                (
                    _prepare_compreface_retry_bytes(ref_bytes, 380),
                    _prepare_compreface_retry_bytes(probe_bytes, 380),
                    {"det_prob_threshold": "0.3"},
                ),
            ]
            if raw_ref_bytes is not None and raw_probe_bytes is not None:
                attempts.append(
                    (
                        _prepare_compreface_retry_bytes(raw_ref_bytes, 380),
                        _prepare_compreface_retry_bytes(raw_probe_bytes, 380),
                        {"det_prob_threshold": "0.3"},
                    )
                )

            resp = None
            used_ref, used_probe = ref_bytes, probe_bytes
            for idx, (cand_ref, cand_probe, params) in enumerate(attempts):
                used_ref, used_probe = cand_ref, cand_probe
                resp = await client.post(
                    COMPREFACE_VERIFY_URL,
                    headers={"x-api-key": effective_key},
                    params=params,
                    files={
                        "source_image": ("ref.jpg", cand_ref, "image/jpeg"),
                        "target_image": ("probe.jpg", cand_probe, "image/jpeg"),
                    },
                )
                if resp.status_code == 200:
                    break
                if not (resp.status_code == 400 and '"code"' in resp.text and "28" in resp.text):
                    break

            ms = round((time.perf_counter() - t0) * 1000, 1)
            if resp is not None and resp.status_code == 200:
                data = resp.json()
                matches = data.get("result", [{}])[0].get("face_matches", [])
                sim = round(float(matches[0].get("similarity", 0.0)), 4) if matches else 0.0
                return sim, {
                    "sent": True,
                    "endpoint": COMPREFACE_VERIFY_URL,
                    "api_key_source": key_source,
                    "http_status": 200,
                    "latency_ms": ms,
                    "similarity": sim,
                    "ref_bytes": len(used_ref),
                    "probe_bytes": len(used_probe),
                    "raw_response": data,
                    "error": None if matches else "No face_matches in CompreFace response",
                }
            return f"HTTP {resp.status_code}", {
                "sent": True,
                "endpoint": COMPREFACE_VERIFY_URL,
                "api_key_source": key_source,
                "http_status": resp.status_code,
                "latency_ms": ms,
                "similarity": None,
                "ref_bytes": len(used_ref),
                "probe_bytes": len(used_probe),
                "error": resp.text[:300],
            }
    except Exception as e:
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return f"Error: {str(e)}", {
            "sent": True,
            "endpoint": COMPREFACE_VERIFY_URL,
            "api_key_source": key_source,
            "http_status": None,
            "latency_ms": ms,
            "similarity": None,
            "ref_bytes": len(ref_bytes),
            "probe_bytes": len(probe_bytes),
            "error": str(e),
        }


def build_single_face_profile(
    img: np.ndarray,
    face_obj,
    face_id: str,
    area_ratio: float,
    is_ghost_portrait: bool,
    include_crop_previews: bool,
    override_role: str | None = None,
    all_faces: list | None = None,
    target_resolution: str = "auto",
) -> dict:
    telemetry = analyze_image_telemetry(img, face_obj)

    x1, y1, x2, y2 = [float(v) for v in face_obj.bbox[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    highres_roi_bundle = None
    if (max(bw, bh) < 240.0 or telemetry["raw_blur_score"] < 65.0):
        blend_w = 0.0 if max(bw, bh) < 42.0 else (0.42 if max(bw, bh) < 120.0 else 0.48)
        target_px = 260.0 if max(bw, bh) < 42.0 else 340.0
        highres_roi_bundle = build_highres_face_roi(
            img, face_obj, min_face_px=target_px, blend_weight=blend_w
        )

    fiswg_data = extract_12zone_fiswg_profile(
        img,
        face_obj,
        blur_score=telemetry["raw_blur_score"],
        highres_roi_bundle=highres_roi_bundle,
    )
    liveness = compute_liveness(img, face_obj.bbox)
    screen_analysis = analyze_screen_spoof_signals(img, face_obj, liveness)
    occlusion_info = analyze_face_occlusion_and_pose(img, face_obj, fiswg_data["metrics"])
    telemetry["screen_capture_analysis"] = screen_analysis
    telemetry["occlusion_and_pose"] = occlusion_info
    crop_img, raw_crop_bytes, enh_crop_bytes, was_upscaled, crop_steps = extract_dual_high_res_crops(
        img,
        face_obj,
        blur_score=telemetry["raw_blur_score"],
        all_faces=all_faces,
        highres_roi_bundle=highres_roi_bundle,
        target_resolution=target_resolution,
    )
    views, adaface_quality_norm, enhancements = extract_adaface_multi_view(
        img,
        face_obj,
        telemetry["raw_blur_score"],
        yaw_symmetry=fiswg_data["metrics"]["yaw_symmetry_index"],
        highres_roi_bundle=highres_roi_bundle,
    )

    telemetry["enhancements_applied"] = list(dict.fromkeys(crop_steps + enhancements))
    telemetry["adaface_quality_norm"] = float(adaface_quality_norm)
    telemetry["crop_resolution"] = f"{crop_img.shape[1]}x{crop_img.shape[0]}"
    telemetry["lanczos_upscaled"] = bool(was_upscaled)

    role = override_role or (
        "GHOST_OR_WATERMARK_PORTRAIT"
        if is_ghost_portrait
        else ("LIVE_CANDIDATE" if liveness["is_live"] else "SCREEN_OR_DOCUMENT_PORTRAIT")
    )

    profile = {
        "face_id": face_id,
        "role_classification": role,
        "area_ratio_to_largest": round(float(area_ratio), 3),
        "anatomical_proportions": fiswg_data["metrics"],
        "diagnostics": telemetry,
        "liveness": liveness,
        "_fiswg": fiswg_data,
        "_views": views,
        "_crop_bytes": enh_crop_bytes,
        "_is_ghost": bool(is_ghost_portrait),
    }
    if include_crop_previews:
        profile["raw_crop_base64"] = base64.b64encode(raw_crop_bytes).decode("ascii")
        profile["high_res_crop_base64"] = base64.b64encode(enh_crop_bytes).decode("ascii")
        viewer_bytes = build_viewer_enhanced_crop_bytes(img, face_obj, all_faces=all_faces, output_px=512)
        profile["viewer_enhanced_crop_base64"] = base64.b64encode(viewer_bytes).decode("ascii")
        profile["zone_zoom_images"] = fiswg_data["zone_zoom_images"]
    return profile


async def finalize_unified_audit_response(
    face_profiles: list[dict],
    compreface_api_key: str,
    annotated_screen_b64: str,
    applied_rotation: int,
    start_time: float,
    mode_label: str,
    anchor_face_id: str | None = None,
    extra_graph_summary: dict | None = None,
    job_id: str = "",
) -> dict:
    pairwise_matrix = []
    primary_pair_scores = []
    all_pair_scores = []
    any_strong_fiswg_rescue = False

    if anchor_face_id is not None:
        anchor = next((p for p in face_profiles if p["face_id"] == anchor_face_id), face_profiles[0])
        pair_iter = [(anchor, p) for p in face_profiles if p["face_id"] != anchor["face_id"]]
    else:
        pair_iter = list(combinations(face_profiles, 2))

    for f_a, f_b in pair_iter:
        _log_job(job_id, "COMPARE", f"Matching {f_a['face_id']} <-> {f_b['face_id']} (AdaFace multi-view + 28 FISWG checks)...")
        ada_sim = float(
            max(
                float(np.dot(f_a["_views"]["raw_bgr"], f_b["_views"]["raw_bgr"])),
                float(np.dot(f_a["_views"]["enh_bgr"], f_b["_views"]["enh_bgr"])),
                float(np.dot(f_a["_views"]["tta_bgr"], f_b["_views"]["tta_bgr"])),
                float(np.dot(f_a["_views"]["enh_bgr"], f_b["_views"]["flip_bgr"])),
                float(np.dot(f_a["_views"]["pose_sym_bgr"], f_b["_views"]["pose_sym_bgr"])),
            )
        )

        _log_job(job_id, "COMPREFACE", f"Sending enhanced crops for {f_a['face_id']} <-> {f_b['face_id']} to CompreFace...")
        comp_sim, comp_trace = await query_compreface(
            f_a["_crop_bytes"],
            f_b["_crop_bytes"],
            compreface_api_key,
            raw_ref_bytes=f_a.get("_raw_crop_bytes"),
            raw_probe_bytes=f_b.get("_raw_crop_bytes"),
        )
        _log_job(
            job_id,
            "COMPREFACE",
            f"CompreFace result: {comp_sim if comp_sim is not None else 'Skipped (no API key)'} ({comp_trace.get('latency_ms', 0)} ms)",
        )

        anatomy_report = evaluate_12zone_forensics(
            f_a["face_id"],
            f_a["_fiswg"],
            f_b["face_id"],
            f_b["_fiswg"],
            ada_sim,
            diag_a=f_a.get("diagnostics"),
            diag_b=f_b.get("diagnostics"),
        )

        matched_zones = int(anatomy_report["matched_count"])
        total_zones = int(anatomy_report["total_zones"])
        fiswg_ratio = float(matched_zones) / float(max(1, total_zones))
        discrepancy_count = total_zones - matched_zones

        if isinstance(comp_sim, (int, float)):
            # CompreFace similarity is ~[0.40, 1.0] (different people often ~0.40-0.55);
            # calibrate it to AdaFace's cosine scale and require strong CompreFace (>= 0.72) to rescue low AdaFace.
            comp_cal = float(np.clip((float(comp_sim) - 0.40) / 0.60, 0.0, 1.0))
            if float(comp_sim) >= 0.72 and ada_sim >= 0.16:
                effective_deep_sim = max(ada_sim, comp_cal)
            elif ada_sim >= 0.20 and fiswg_ratio >= 0.65:
                effective_deep_sim = max(ada_sim, (0.55 * ada_sim) + (0.45 * comp_cal))
            else:
                effective_deep_sim = (0.55 * ada_sim) + (0.45 * comp_cal)
        else:
            effective_deep_sim = ada_sim

        age_info = anatomy_report.get("age_progression_analysis", {})
        age_gap = int(age_info.get("age_gap_years", 0) or 0)
        age_inv_ok = bool(age_info.get("age_invariant_match", False))

        # Discrepancy penalty: if many anatomical features disagree AND deep similarity is weak/moderate,
        # prevent wide tolerances from inflating fused score to ~80%.
        # Relax soft-tissue discrepancy penalty when a real age gap (>= 8 yrs) is accompanied by strong bone-anchored match.
        discrepancy_penalty = 0.0
        if discrepancy_count >= 10 and effective_deep_sim < 0.50:
            if not (age_gap >= 8 and age_inv_ok):
                discrepancy_penalty = min(0.16, (discrepancy_count - 9) * 0.018)

        fused_score = round(
            max(0.0, float((0.70 * effective_deep_sim) + (0.30 * fiswg_ratio) - discrepancy_penalty)), 4
        )
        norm_pct = round(
            float(np.clip((fused_score - 0.15) / (0.75 - 0.15) * 100.0, 0.0, 100.0)), 2
        )

        is_ghost_pair = bool(f_a["_is_ghost"] or f_b["_is_ghost"])
        if fused_score >= 0.44 and effective_deep_sim >= 0.38:
            pair_status = "STRONG_MATCH"
        elif (effective_deep_sim >= 0.18 and (
            fiswg_ratio >= 0.66 or fused_score >= 0.28 or effective_deep_sim >= 0.42
        )) or (age_gap >= 8 and age_inv_ok and effective_deep_sim >= 0.14):
            pair_status = "BORDERLINE_MATCH"
            if not is_ghost_pair and (fiswg_ratio >= 0.66 or (age_gap >= 8 and age_inv_ok)):
                any_strong_fiswg_rescue = True
        else:
            pair_status = "MISMATCH"

        pairwise_matrix.append(
            {
                "face_a_id": f_a["face_id"],
                "face_b_id": f_b["face_id"],
                "pair": f"{f_a['face_id']} <-> {f_b['face_id']}",
                "roles": f"{f_a['role_classification']} vs {f_b['role_classification']}",
                "adaface_cosine_similarity": round(ada_sim, 4),
                "fused_biometric_anatomical_score": fused_score,
                "fiswg_zones_matched": f"{matched_zones}/{total_zones}",
                "normalized_match_percentage": norm_pct,
                "compreface_arcface_similarity": comp_sim,
                "compreface_trace": comp_trace,
                "pair_verdict": pair_status,
                "includes_ghost_portrait": is_ghost_pair,
                "simple_gist": anatomy_report["simple_gist"],
                "human_explanation": anatomy_report["human_readable_summary"],
                "what_to_look_for": anatomy_report["what_to_look_for"],
                "strongest_matches": anatomy_report["strongest_matches"],
                "age_progression_analysis": age_info,
                "zone_by_zone_analysis": anatomy_report["zone_by_zone_analysis"],
            }
        )

        all_pair_scores.append(fused_score)
        if not is_ghost_pair:
            primary_pair_scores.append(fused_score)

    eval_scores = primary_pair_scores if primary_pair_scores else all_pair_scores

    min_primary_sim = float(np.min(eval_scores))
    mean_primary_sim = float(np.mean(eval_scores))
    max_primary_sim = float(np.max(eval_scores))
    unified_score = round(float((0.70 * min_primary_sim) + (0.30 * mean_primary_sim)), 4)
    unified_pct = round(
        float(np.clip((unified_score - 0.15) / (0.75 - 0.15) * 100.0, 0.0, 100.0)), 2
    )

    reasons = []
    hard_mismatches = [
        p for p in pairwise_matrix
        if not p["includes_ghost_portrait"] and p["pair_verdict"] == "MISMATCH"
    ]
    primary_pair = next((p for p in pairwise_matrix if not p["includes_ghost_portrait"]), pairwise_matrix[0])
    pair_narratives = " | ".join(p["human_explanation"] for p in pairwise_matrix)

    if hard_mismatches:
        decision = "REJECTED"
        reasons.append("MULTI_FACE_IDENTITY_MISMATCH")
        plain_gist = {
            "verdict_headline": "Faces Do Not Match — Likely Different People",
            "simple_explanation": (
                f"We automatically straightened and enhanced the photos, then compared {len(face_profiles)} faces across 28 facial checks. "
                f"{primary_pair['simple_gist']}"
            ),
            "bullet_takeaways": [
                f"Overall Match Confidence: {unified_pct}% (Below approval threshold)",
                f"Facial Features Matched: {primary_pair['fiswg_zones_matched']} checks",
                "Next Step: Do not approve. Use the discrepancy pointers below or zoom panels on the right."
            ],
            "discrepancy_pointers": primary_pair.get("what_to_look_for", []),
        }
        explanation = f"REJECTED (Fused Score: {unified_score} / {unified_pct}%): {pair_narratives}"
    elif unified_score >= 0.44 and min_primary_sim >= 0.38:
        decision = "APPROVED"
        reasons.append("ALL_FACES_VERIFIED_SAME_INDIVIDUAL")
        plain_gist = {
            "verdict_headline": "Verified Match — Same Person Confirmed",
            "simple_explanation": (
                f"We cleaned up screen glare and lighting across all {len(face_profiles)} faces and confirmed they belong to the same person. "
                f"{primary_pair['simple_gist']}"
            ),
            "bullet_takeaways": [
                f"Overall Match Confidence: {unified_pct}% (Strong match)",
                f"Facial Features Matched: {primary_pair['fiswg_zones_matched']} checks",
                "Next Step: Safe to approve. Any minor variances are listed below for quick inspection."
            ],
            "discrepancy_pointers": primary_pair.get("what_to_look_for", []),
        }
        explanation = f"APPROVED (Fused Score: {unified_score} / {unified_pct}%): {pair_narratives}"
    else:
        decision = "MANUAL_REVIEW"
        reasons.append(
            "STRONG_ANATOMICAL_MATCH_WITH_ANGLE_OR_SCREEN_DISTORTION"
            if any_strong_fiswg_rescue
            else "BORDERLINE_SIMILARITY_REQUIRES_VISUAL_CONFIRMATION"
        )
        plain_gist = {
            "verdict_headline": "Quick Human Check Needed — Inspect Highlighted Discrepancies",
            "simple_explanation": (
                f"The person's facial structure matched {primary_pair['fiswg_zones_matched']} checks, "
                f"but discrepancies or angle/glare distortion brought automated confidence to {unified_pct}%."
            ),
            "bullet_takeaways": [
                f"Facial Features Matched: {primary_pair['fiswg_zones_matched']} checks",
                "Why it paused: See the exact non-matching pointers below",
                "Next Step: Tap any non-matching pointer below to zoom directly into that feature."
            ],
            "discrepancy_pointers": primary_pair.get("what_to_look_for", []),
        }
        explanation = f"MANUAL REVIEW (Fused Score: {unified_score} / {unified_pct}%): {pair_narratives}"

    clean_faces = [
        {k: v for k, v in p.items() if not k.startswith("_")} for p in face_profiles
    ]
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    _log_job(job_id, "DONE", f"Audit complete: {decision} ({unified_pct}% in {latency_ms} ms)")
    if job_id:
        with _audit_jobs_lock:
            if job_id in _AUDIT_JOBS:
                _AUDIT_JOBS[job_id]["done"] = True

    return to_python_native({
        "decision": decision,
        "plain_english_gist": plain_gist,
        "unified_identity_score": unified_score,
        "normalized_match_percentage": unified_pct,
        "audit_reasons": reasons,
        "forensic_explanation": explanation,
        "annotated_screen_base64": annotated_screen_b64,
        "graph_summary": {
            "total_faces_detected": int(len(face_profiles)),
            "primary_faces_count": int(sum(1 for p in face_profiles if not p["_is_ghost"])),
            "ghost_portraits_count": int(sum(1 for p in face_profiles if p["_is_ghost"])),
            "total_pairs_evaluated": int(len(pairwise_matrix)),
            "min_primary_similarity": round(min_primary_sim, 4),
            "mean_primary_similarity": round(mean_primary_sim, 4),
            "max_primary_similarity": round(max_primary_sim, 4),
            "applied_image_rotation_deg": int(applied_rotation),
            **(extra_graph_summary or {}),
        },
        "pairwise_comparisons": pairwise_matrix,
        "detected_faces": clean_faces,
        "processing_time_ms": float(latency_ms),
        "mode": mode_label,
    })


# =====================================================================
# 4. FASTAPI HTTP ENDPOINTS (SINGLE COMBINED IMAGE & DUAL SEPARATE IMAGES)
# =====================================================================

@app.get("/", include_in_schema=False)
async def serve_frontend():
    index_path = WEB_UI_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"index.html not found at {index_path}",
        )
    return FileResponse(index_path, media_type="text/html")


def _score_burst_frames_sync(frames_bytes: list[bytes]) -> dict:
    results = []
    best_idx = 0
    best_score = -1.0
    best_b64 = ""

    for idx, raw in enumerate(frames_bytes):
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            results.append({"index": idx, "score": 0.0, "faces": 0, "blur": 0.0, "note": "Unreadable"})
            continue

        _, faces, _ = detect_faces_upright_smart(img, min_faces=1, find_all_faces=False)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if faces:
            f0 = sorted(
                faces,
                key=lambda f: float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1]),
                reverse=True,
            )[0]
            h, w = img.shape[:2]
            x1, y1 = max(0, int(f0.bbox[0])), max(0, int(f0.bbox[1]))
            x2, y2 = min(w, int(f0.bbox[2])), min(h, int(f0.bbox[3]))
            roi_g = gray[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else gray
            det_conf = float(f0.det_score)
            roll_pen = min(20.0, abs(compute_eye_roll_deg(f0.kps)) * 0.5)
        else:
            roi_g = gray
            det_conf = 0.0
            roll_pen = 20.0

        blur_var = float(cv2.Laplacian(roi_g, cv2.CV_64F).var())
        brightness = float(np.mean(roi_g))
        bright_pen = abs(brightness - 128.0) * 0.25
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        glare_pct = float(np.count_nonzero((hsv[:, :, 2] >= 245) & (hsv[:, :, 1] <= 30))) / float(
            max(1, img.shape[0] * img.shape[1])
        ) * 100.0

        sharp_pts = min(55.0, (blur_var / 140.0) * 55.0)
        face_pts = (30.0 * det_conf) if faces else 0.0
        clean_score = max(0.0, sharp_pts + face_pts + 15.0 - bright_pen - (glare_pct * 3.0) - roll_pen)
        clean_score = round(float(np.clip(clean_score, 0.0, 100.0)), 1)

        _, thumb_buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        frame_b64 = base64.b64encode(thumb_buf.tobytes()).decode("ascii")

        results.append({
            "index": idx,
            "score": clean_score,
            "faces": len(faces),
            "blur": round(blur_var, 1),
            "brightness": round(brightness, 1),
            "glare_pct": round(glare_pct, 2),
            "det_conf": round(det_conf, 3),
            "frame_base64": frame_b64,
        })

        if clean_score > best_score:
            best_score = clean_score
            best_idx = idx
            best_b64 = frame_b64

    _log_job(job_id, "DONE", f"Audit complete: {decision} ({unified_pct}% in {latency_ms} ms)")
    if job_id:
        with _audit_jobs_lock:
            if job_id in _AUDIT_JOBS:
                _AUDIT_JOBS[job_id]["done"] = True

    return to_python_native({
        "best_index": int(best_idx),
        "best_score": float(best_score),
        "best_frame_base64": best_b64,
        "frames": results,
    })


def _detect_faces_step_single(
    img: np.ndarray, order_mode: str, job_id: str = "", target_resolution: str = "auto"
) -> dict:
    _log_job(job_id, "DETECT", "Scanning photo for all faces (4-tier upright + crop-zoom)...")
    img, detected_faces, applied_rotation = detect_faces_upright_smart(
        img, min_faces=2, find_all_faces=True
    )
    if order_mode == "largest_is_selfie":
        ordered = sorted(
            detected_faces,
            key=lambda f: float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1]),
            reverse=True,
        )
    elif order_mode == "left_to_right":
        ordered = sorted(detected_faces, key=lambda f: (float(f.bbox[0]), float(f.bbox[1])))
    else:
        ordered = sorted(
            detected_faces, key=lambda f: (round(float(f.bbox[0]) / 80.0), float(f.bbox[1]))
        )

    annotated = (
        render_annotated_screen_map(img, [(f"FACE_{i}", f) for i, f in enumerate(ordered, 1)])
        if ordered
        else ""
    )
    faces_out = _extract_face_picker_summary(img, ordered, "FACE", target_resolution=target_resolution)
    _log_job(job_id, "DONE", f"Identified {len(faces_out)} face(s). Ready for user selection.")
    if job_id:
        with _audit_jobs_lock:
            if job_id in _AUDIT_JOBS:
                _AUDIT_JOBS[job_id]["done"] = True
    return to_python_native({
        "mode": "single",
        "total_faces": len(faces_out),
        "applied_image_rotation_deg": int(applied_rotation),
        "annotated_screen_base64": annotated,
        "faces": faces_out,
    })


def _detect_faces_step_dual(
    img_ref: np.ndarray, img_probe: np.ndarray, job_id: str = "", target_resolution: str = "auto"
) -> dict:
    _log_job(job_id, "DETECT", "Scanning Reference & Probe photos for all faces...")
    img_ref, ref_faces, rot_ref = detect_faces_upright_smart(img_ref, min_faces=1, find_all_faces=True)
    img_probe, probe_faces, rot_probe = detect_faces_upright_smart(img_probe, min_faces=1, find_all_faces=True)
    ref_faces = sorted(
        ref_faces, key=lambda f: float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1]), reverse=True
    )
    probe_faces = sorted(
        probe_faces, key=lambda f: float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1]), reverse=True
    )
    annotated = (
        render_dual_annotated_map(img_ref, ref_faces, 0, img_probe, probe_faces, 0)
        if (ref_faces and probe_faces)
        else ""
    )
    ref_out = _extract_face_picker_summary(img_ref, ref_faces, "REF", target_resolution=target_resolution)
    probe_out = _extract_face_picker_summary(img_probe, probe_faces, "PROBE", target_resolution=target_resolution)
    _log_job(job_id, "DONE", f"Identified {len(ref_out)} Reference and {len(probe_out)} Probe face(s).")
    if job_id:
        with _audit_jobs_lock:
            if job_id in _AUDIT_JOBS:
                _AUDIT_JOBS[job_id]["done"] = True
    return to_python_native({
        "mode": "dual",
        "total_faces": len(ref_out) + len(probe_out),
        "reference_rotation_deg": int(rot_ref),
        "probe_rotation_deg": int(rot_probe),
        "annotated_screen_base64": annotated,
        "ref_faces": ref_out,
        "probe_faces": probe_out,
    })


@app.post("/detect-faces")
async def detect_faces_only(
    mode: str = Form("single"),
    order_mode: str = Form("auto_graph"),
    combined_image: UploadFile | None = File(None),
    reference_image: UploadFile | None = File(None),
    probe_image: UploadFile | None = File(None),
    job_id: str = Form(""),
    target_resolution: str = Form("auto"),
):
    img = img_ref = img_probe = None
    raw_bytes = ref_bytes = probe_bytes = None
    try:
        if mode == "dual":
            if reference_image is None or probe_image is None:
                raise HTTPException(status_code=400, detail="Both reference_image and probe_image are required.")
            _log_job(job_id, "UPLOAD", "Received Reference & Probe photos. Identifying faces...")
            ref_bytes = await reference_image.read()
            probe_bytes = await probe_image.read()
            img_ref = cv2.imdecode(np.frombuffer(ref_bytes, np.uint8), cv2.IMREAD_COLOR)
            img_probe = cv2.imdecode(np.frombuffer(probe_bytes, np.uint8), cv2.IMREAD_COLOR)
            del ref_bytes, probe_bytes
            ref_bytes = probe_bytes = None
            if img_ref is None or img_probe is None:
                raise HTTPException(status_code=400, detail="Corrupted or unreadable image file.")
            return await asyncio.to_thread(_detect_faces_step_dual, img_ref, img_probe, job_id, target_resolution)

        if combined_image is None:
            raise HTTPException(status_code=400, detail="combined_image is required.")
        _log_job(job_id, "UPLOAD", "Received combined photo. Identifying faces...")
        raw_bytes = await combined_image.read()
        img = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
        del raw_bytes
        raw_bytes = None
        if img is None:
            raise HTTPException(status_code=400, detail="Corrupted or unreadable image file.")
        return await asyncio.to_thread(_detect_faces_step_single, img, order_mode, job_id, target_resolution)
    finally:
        del img, img_ref, img_probe, raw_bytes, ref_bytes, probe_bytes
        reclaim_process_memory(trim_os_working_set=True)


@app.post("/cancel-job/{job_id}")
async def cancel_audit_job(job_id: str):
    with _audit_jobs_lock:
        job = _AUDIT_JOBS.setdefault(
            job_id, {"stage": "CANCELLED", "logs": [], "done": True, "cancelled": True, "updated_at": time.time()}
        )
        job["cancelled"] = True
        job["done"] = True
        job["stage"] = "CANCELLED"
        job["updated_at"] = time.time()
        job["logs"].append(f"[{time.strftime('%H:%M:%S')}] [CANCELLED] Client cancelled task / navigated away.")
    reclaim_process_memory(trim_os_working_set=True)
    return {"cancelled": True, "job_id": job_id}


@app.get("/audit-progress/{job_id}")
async def get_audit_progress(job_id: str):
    with _audit_jobs_lock:
        job = _AUDIT_JOBS.get(job_id)
        if not job:
            return {"stage": "STARTING", "logs": [], "done": False}
        return {
            "stage": job["stage"],
            "logs": list(job["logs"]),
            "done": bool(job["done"]),
        }


@app.post("/burst-capture-select")
async def burst_capture_select(frames: list[UploadFile] = File(...)):
    if not frames:
        raise HTTPException(status_code=400, detail="No burst frames uploaded.")
    frames_bytes = None
    try:
        frames_bytes = [await f.read() for f in frames[:10]]
        return await asyncio.to_thread(_score_burst_frames_sync, frames_bytes)
    finally:
        del frames_bytes
        reclaim_process_memory(trim_os_working_set=True)


@app.get("/compreface-status")
async def compreface_status():
    reachable = False
    http_status = None
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            resp = await client.get(COMPREFACE_VERIFY_URL)
            reachable = True
            http_status = resp.status_code
    except Exception:
        reachable = False
    has_key = bool(DEFAULT_COMPREFACE_KEY)
    return {
        "reachable": reachable,
        "http_status": http_status,
        "has_default_key": has_key,
        "endpoint": COMPREFACE_VERIFY_URL,
        "status": "READY" if (reachable and has_key) else ("KEY_MISSING" if reachable else "OFFLINE"),
    }


def _prepare_single_image_profiles(
    img: np.ndarray,
    order_mode: str,
    include_crop_previews: bool,
    master_face_id: str = "",
    selected_face_ids: str = "",
    job_id: str = "",
    target_resolution: str = "auto",
):
    _log_job(job_id, "DETECT", "Running 4-tier upright & zoomed face discovery...")
    img, detected_faces, applied_rotation = detect_faces_upright_smart(
        img, min_faces=2, find_all_faces=True
    )
    _log_job(job_id, "DETECT", f"Detected {len(detected_faces)} face(s) (rotation {applied_rotation}°).")
    if len(detected_faces) < 2:
        annotated = (
            render_annotated_screen_map(img, [(f"FACE_{i}", f) for i, f in enumerate(detected_faces, 1)])
            if include_crop_previews and detected_faces
            else ""
        )
        return None, detected_faces, applied_rotation, annotated, None

    if order_mode == "largest_is_selfie":
        ordered_faces = sorted(
            detected_faces,
            key=lambda f: float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1]),
            reverse=True,
        )
        anchor_face_id = "FACE_1"
    elif order_mode == "left_to_right":
        ordered_faces = sorted(
            detected_faces,
            key=lambda f: (float(f.bbox[0]), float(f.bbox[1])),
        )
        anchor_face_id = None
    else:
        ordered_faces = sorted(
            detected_faces, key=lambda f: (round(float(f.bbox[0]) / 80.0), float(f.bbox[1]))
        )
        anchor_face_id = None

    selected_set = (
        {s.strip() for s in selected_face_ids.split(",") if s.strip()}
        if selected_face_ids.strip()
        else None
    )

    master_clean = master_face_id.strip()
    valid_ids = {f"FACE_{i}" for i in range(1, len(ordered_faces) + 1)}
    if master_clean in valid_ids:
        anchor_face_id = master_clean
        if selected_set is not None:
            selected_set.add(master_clean)

    max_area = max(
        float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1]) for f in ordered_faces
    )
    selected_labeled = [
        (f"FACE_{idx}", face_obj)
        for idx, face_obj in enumerate(ordered_faces, start=1)
        if (selected_set is None or f"FACE_{idx}" in selected_set)
    ]
    annotated_screen_b64 = (
        render_annotated_screen_map(img, selected_labeled)
        if include_crop_previews and selected_labeled
        else ""
    )

    if selected_set is not None:
        _log_job(job_id, "FILTER", f"Using selected faces: {sorted(selected_set)} (Master: {anchor_face_id or 'All-Pairs'})")

    face_profiles = []
    for idx, face_obj in enumerate(ordered_faces, start=1):
        fid = f"FACE_{idx}"
        if selected_set is not None and fid not in selected_set:
            continue
        area = float(face_obj.bbox[2] - face_obj.bbox[0]) * float(face_obj.bbox[3] - face_obj.bbox[1])
        area_ratio = area / max(1.0, max_area)
        is_ghost = False if selected_set is not None else bool(area_ratio < 0.16 and len(ordered_faces) > 2)
        if fid == master_clean:
            override_role = "MASTER_REFERENCE_FACE"
        elif order_mode == "largest_is_selfie" and idx == 1 and not master_clean:
            override_role = "SELFIE_ANCHOR"
        else:
            override_role = None
        _log_job(job_id, "ENHANCE", f"Enhancing {fid} (GFPGAN + glare/moiré removal + 28 FISWG checks)...")
        face_profiles.append(
            build_single_face_profile(
                img=img,
                face_obj=face_obj,
                face_id=fid,
                area_ratio=area_ratio,
                is_ghost_portrait=is_ghost,
                include_crop_previews=bool(include_crop_previews),
                override_role=override_role,
                all_faces=ordered_faces,
                target_resolution=target_resolution,
            )
        )
    if len(face_profiles) < 2:
        return None, detected_faces, applied_rotation, annotated_screen_b64, anchor_face_id
    return face_profiles, detected_faces, applied_rotation, annotated_screen_b64, anchor_face_id


@app.post("/single-image-audit")
async def single_image_audit(
    request: Request,
    combined_image: UploadFile = File(...),
    order_mode: str = Form("auto_graph"),
    compreface_api_key: str = Form(""),
    include_crop_previews: bool = Form(True),
    master_face_id: str = Form(""),
    selected_face_ids: str = Form(""),
    job_id: str = Form(""),
    target_resolution: str = Form("auto"),
):
    start_time = time.perf_counter()
    _log_job(job_id, "UPLOAD", "Received combined photo. Decoding image...")
    raw_bytes = await combined_image.read()
    img = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
    del raw_bytes

    if img is None:
        reclaim_process_memory(trim_os_working_set=False)
        raise HTTPException(status_code=400, detail="Corrupted or unreadable image file.")

    face_profiles = detected_faces = annotated_screen_b64 = None
    try:
        (
            face_profiles,
            detected_faces,
            applied_rotation,
            annotated_screen_b64,
            anchor_face_id,
        ) = await asyncio.to_thread(
            _prepare_single_image_profiles,
            img,
            order_mode,
            bool(include_crop_previews),
            master_face_id,
            selected_face_ids,
            job_id,
            target_resolution,
        )
        del img
        img = None

        if _is_job_cancelled(job_id) or await request.is_disconnected():
            _log_job(job_id, "CANCELLED", "Client disconnected — cleaned up request buffers.")
            raise HTTPException(status_code=499, detail="Client disconnected or cancelled.")

        if face_profiles is None:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            _log_job(job_id, "DONE", f"Rejected: only {len(detected_faces)} face(s) found")
            if job_id:
                with _audit_jobs_lock:
                    if job_id in _AUDIT_JOBS:
                        _AUDIT_JOBS[job_id]["done"] = True
            return to_python_native({
                "decision": "REJECTED",
                "plain_english_gist": {
                    "verdict_headline": "Could Not Compare — Fewer Than 2 Faces Found",
                    "simple_explanation": f"We scanned the entire photo (including rotated angles) and found only {len(detected_faces)} clear face. Please upload a photo showing both the ID portrait and the live face clearly.",
                    "bullet_takeaways": [
                        f"Faces detected: {len(detected_faces)} (minimum 2 required)",
                        "Make sure neither face is cut off, blurred, or covered by heavy glare."
                    ],
                },
                "unified_identity_score": 0.0,
                "normalized_match_percentage": 0.0,
                "audit_reasons": [
                    f"INSUFFICIENT_FACES_DETECTED (found {len(detected_faces)}, minimum 2 required)"
                ],
                "forensic_explanation": f"Found {len(detected_faces)} face(s) after upright rotation check ({applied_rotation}°).",
                "annotated_screen_base64": annotated_screen_b64,
                "graph_summary": {
                    "total_faces_detected": int(len(detected_faces)),
                    "primary_faces_count": int(len(detected_faces)),
                    "ghost_portraits_count": 0,
                    "total_pairs_evaluated": 0,
                    "applied_image_rotation_deg": int(applied_rotation),
                },
                "pairwise_comparisons": [],
                "detected_faces": [],
                "processing_time_ms": float(latency_ms),
                "mode": f"SINGLE_COMBINED_IMAGE_12ZONE ({order_mode})",
            })

        return await finalize_unified_audit_response(
            face_profiles=face_profiles,
            compreface_api_key=compreface_api_key,
            annotated_screen_b64=annotated_screen_b64,
            applied_rotation=int(applied_rotation),
            start_time=start_time,
            mode_label=f"SINGLE_COMBINED_IMAGE_12ZONE ({order_mode})",
            anchor_face_id=anchor_face_id,
            job_id=job_id,
        )
    finally:
        del img, face_profiles, detected_faces, annotated_screen_b64
        reclaim_process_memory(trim_os_working_set=True)


def _extract_face_picker_summary(
    img: np.ndarray, faces: list, prefix: str, target_resolution: str = "auto"
) -> list[dict]:
    summaries = []
    for i, f in enumerate(faces, start=1):
        tel = analyze_image_telemetry(img, f)
        x1, y1, x2, y2 = [float(v) for v in f.bbox[:4]]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        patch, _, _, _ = extract_isolated_face_patch(img, f, all_faces=faces, scale=1.68, upright_roll=True)
        patch, _, _ = post_cutout_ai_enhance_and_sizeup(
            patch,
            bw=bw,
            bh=bh,
            blur_score=tel["raw_blur_score"],
            target_resolution=target_resolution,
            default_px=240,
        )
        _, buf = cv2.imencode(".jpg", patch, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        summaries.append({
            "face_id": f"{prefix}_{i}",
            "source_group": prefix,
            "face_box_pixels": tel["face_box_pixels"],
            "detection_confidence": tel["detection_confidence"],
            "high_res_crop_base64": base64.b64encode(buf.tobytes()).decode("ascii"),
        })
    return summaries


def _prepare_dual_image_profiles(
    img_ref: np.ndarray,
    img_probe: np.ndarray,
    include_crop_previews: bool,
    selected_ref_face_id: str = "",
    selected_probe_face_id: str = "",
    job_id: str = "",
    target_resolution: str = "auto",
):
    _log_job(job_id, "DETECT", "Scanning Reference & Probe photos for all faces...")
    img_ref, ref_faces, rot_ref = detect_faces_upright_smart(img_ref, min_faces=1, find_all_faces=True)
    img_probe, probe_faces, rot_probe = detect_faces_upright_smart(img_probe, min_faces=1, find_all_faces=True)
    _log_job(job_id, "DETECT", f"Found {len(ref_faces)} Reference face(s) and {len(probe_faces)} Probe face(s).")

    if not ref_faces or not probe_faces:
        return None, ref_faces, probe_faces, rot_ref, rot_probe, "", [], []

    ref_faces = sorted(
        ref_faces, key=lambda f: float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1]), reverse=True
    )
    probe_faces = sorted(
        probe_faces, key=lambda f: float(f.bbox[2] - f.bbox[0]) * float(f.bbox[3] - f.bbox[1]), reverse=True
    )

    ref_idx = 0
    if selected_ref_face_id.strip().startswith("REF_"):
        try:
            cand = int(selected_ref_face_id.strip().split("_")[1]) - 1
            if 0 <= cand < len(ref_faces):
                ref_idx = cand
        except ValueError:
            pass

    probe_idx = 0
    if selected_probe_face_id.strip().startswith("PROBE_"):
        try:
            cand = int(selected_probe_face_id.strip().split("_")[1]) - 1
            if 0 <= cand < len(probe_faces):
                probe_idx = cand
        except ValueError:
            pass

    primary_ref = ref_faces[ref_idx]
    primary_probe = probe_faces[probe_idx]

    annotated_dual_b64 = (
        render_dual_annotated_map(img_ref, ref_faces, ref_idx, img_probe, probe_faces, probe_idx)
        if include_crop_previews
        else ""
    )

    avail_ref = _extract_face_picker_summary(img_ref, ref_faces, "REF", target_resolution=target_resolution) if include_crop_previews else []
    avail_probe = _extract_face_picker_summary(img_probe, probe_faces, "PROBE", target_resolution=target_resolution) if include_crop_previews else []

    _log_job(job_id, "ENHANCE", f"Enhancing REF_{ref_idx + 1} & PROBE_{probe_idx + 1} (GFPGAN + glare/moiré + 28 FISWG checks)...")
    ref_profile = build_single_face_profile(
        img=img_ref,
        face_obj=primary_ref,
        face_id=f"REF_{ref_idx + 1}",
        area_ratio=1.0,
        is_ghost_portrait=False,
        include_crop_previews=bool(include_crop_previews),
        override_role="MASTER_REFERENCE_FACE",
        all_faces=ref_faces,
        target_resolution=target_resolution,
    )
    probe_profile = build_single_face_profile(
        img=img_probe,
        face_obj=primary_probe,
        face_id=f"PROBE_{probe_idx + 1}",
        area_ratio=1.0,
        is_ghost_portrait=False,
        include_crop_previews=bool(include_crop_previews),
        all_faces=probe_faces,
        target_resolution=target_resolution,
    )
    return [ref_profile, probe_profile], ref_faces, probe_faces, rot_ref, rot_probe, annotated_dual_b64, avail_ref, avail_probe


@app.post("/full-kyc-audit")
async def full_kyc_audit(
    request: Request,
    reference_image: UploadFile = File(...),
    probe_image: UploadFile = File(...),
    compreface_api_key: str = Form(""),
    include_crop_previews: bool = Form(True),
    selected_ref_face_id: str = Form(""),
    selected_probe_face_id: str = Form(""),
    job_id: str = Form(""),
    target_resolution: str = Form("auto"),
):
    start_time = time.perf_counter()
    _log_job(job_id, "UPLOAD", "Received Reference & Probe photos. Decoding images...")
    ref_bytes = await reference_image.read()
    probe_bytes = await probe_image.read()

    img_ref = cv2.imdecode(np.frombuffer(ref_bytes, np.uint8), cv2.IMREAD_COLOR)
    img_probe = cv2.imdecode(np.frombuffer(probe_bytes, np.uint8), cv2.IMREAD_COLOR)
    del ref_bytes, probe_bytes
    if img_ref is None or img_probe is None:
        del img_ref, img_probe
        reclaim_process_memory(trim_os_working_set=False)
        raise HTTPException(status_code=400, detail="Corrupted or unreadable image file.")

    face_profiles = ref_faces = probe_faces = annotated_dual_b64 = avail_ref = avail_probe = None
    try:
        (
            face_profiles,
            ref_faces,
            probe_faces,
            rot_ref,
            rot_probe,
            annotated_dual_b64,
            avail_ref,
            avail_probe,
        ) = await asyncio.to_thread(
            _prepare_dual_image_profiles,
            img_ref,
            img_probe,
            bool(include_crop_previews),
            selected_ref_face_id,
            selected_probe_face_id,
            job_id,
            target_resolution,
        )
        del img_ref, img_probe
        img_ref = img_probe = None

        if _is_job_cancelled(job_id) or await request.is_disconnected():
            _log_job(job_id, "CANCELLED", "Client disconnected — cleaned up request buffers.")
            raise HTTPException(status_code=499, detail="Client disconnected or cancelled.")

        if face_profiles is None:
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            missing_which = (
                "both images"
                if (not ref_faces and not probe_faces)
                else ("Reference ID image" if not ref_faces else "Selfie / Probe image")
            )
            _log_job(job_id, "DONE", f"Rejected: missing face in {missing_which}")
            if job_id:
                with _audit_jobs_lock:
                    if job_id in _AUDIT_JOBS:
                        _AUDIT_JOBS[job_id]["done"] = True
            return to_python_native({
                "decision": "REJECTED",
                "plain_english_gist": {
                    "verdict_headline": f"Face Not Detected in {missing_which}",
                    "simple_explanation": f"We could not detect a clear face in the {missing_which}. Please upload clear, unobstructed photos for both inputs.",
                    "bullet_takeaways": [
                        f"Reference ID faces found: {len(ref_faces)}",
                        f"Selfie / Probe faces found: {len(probe_faces)}",
                    ],
                },
                "unified_identity_score": 0.0,
                "normalized_match_percentage": 0.0,
                "audit_reasons": ["NO_FACE_DETECTED"],
                "forensic_explanation": f"Missing face in {missing_which}.",
                "annotated_screen_base64": "",
                "graph_summary": {
                    "total_faces_detected": int(len(ref_faces) + len(probe_faces)),
                    "primary_faces_count": int(len(ref_faces) + len(probe_faces)),
                    "ghost_portraits_count": 0,
                    "total_pairs_evaluated": 0,
                    "applied_image_rotation_deg": int(max(rot_ref, rot_probe)),
                    "reference_rotation_deg": int(rot_ref),
                    "probe_rotation_deg": int(rot_probe),
                },
                "pairwise_comparisons": [],
                "detected_faces": [],
                "processing_time_ms": float(latency_ms),
                "mode": "DUAL_IMAGE_12ZONE_FISWG",
            })

        return await finalize_unified_audit_response(
            face_profiles=face_profiles,
            compreface_api_key=compreface_api_key,
            annotated_screen_b64=annotated_dual_b64,
            applied_rotation=int(max(rot_ref, rot_probe)),
            start_time=start_time,
            mode_label="DUAL_IMAGE_28CHECK_FISWG",
            extra_graph_summary={
                "reference_rotation_deg": int(rot_ref),
                "probe_rotation_deg": int(rot_probe),
                "available_ref_faces": avail_ref,
                "available_probe_faces": avail_probe,
            },
            job_id=job_id,
        )
    finally:
        del img_ref, img_probe, face_profiles, ref_faces, probe_faces, annotated_dual_b64, avail_ref, avail_probe
        reclaim_process_memory(trim_os_working_set=True)


if __name__ == "__main__":
    import ipaddress
    import signal
    import socket
    from datetime import datetime, timedelta, timezone
    import uvicorn

    if os.name == "nt":
        from asyncio import proactor_events

        _orig_call_connection_lost = proactor_events._ProactorBasePipeTransport._call_connection_lost

        def _quiet_call_connection_lost(self, exc):
            try:
                _orig_call_connection_lost(self, exc)
            except ConnectionResetError:
                pass

        proactor_events._ProactorBasePipeTransport._call_connection_lost = _quiet_call_connection_lost

    def ensure_local_https_cert(cert_path: Path, key_path: Path) -> None:
        if cert_path.is_file() and key_path.is_file():
            return
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

        cert_path.parent.mkdir(parents=True, exist_ok=True)
        key_path.parent.mkdir(parents=True, exist_ok=True)

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        san_entries: list[x509.GeneralName] = [
            x509.DNSName("localhost"),
            x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
        ]
        seen_ips = {"127.0.0.1"}
        hostname = socket.gethostname()
        if hostname:
            san_entries.append(x509.DNSName(hostname))
        try:
            for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
                ip_str = info[4][0]
                if ip_str not in seen_ips and not ip_str.startswith("169.254."):
                    seen_ips.add(ip_str)
                    san_entries.append(x509.IPAddress(ipaddress.ip_address(ip_str)))
        except Exception:
            pass

        subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "kyc-stack-local")])
        now = datetime.now(timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(issuer)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=365))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(
                x509.KeyUsage(
                    digital_signature=True,
                    key_encipherment=True,
                    content_commitment=False,
                    data_encipherment=False,
                    key_agreement=False,
                    key_cert_sign=False,
                    crl_sign=False,
                    encipher_only=False,
                    decipher_only=False,
                ),
                critical=True,
            )
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
            .sign(key, hashes.SHA256())
        )

        key_path.write_bytes(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        print(f"[HTTPS] Generated self-signed TLS certificate: {cert_path}")

    host = os.getenv("KYC_HOST", "0.0.0.0").strip() or "0.0.0.0"
    port = int(os.getenv("KYC_PORT", "8001"))
    use_https = os.getenv("KYC_USE_HTTPS", "true").strip().lower() in {"1", "true", "yes"}

    if use_https:
        cert_rel = os.getenv("KYC_SSL_CERT", "certs/cert.pem").strip()
        key_rel = os.getenv("KYC_SSL_KEY", "certs/key.pem").strip()
        cert_file = Path(cert_rel) if Path(cert_rel).is_absolute() else (BASE_DIR / cert_rel)
        key_file = Path(key_rel) if Path(key_rel).is_absolute() else (BASE_DIR / key_rel)
        ensure_local_https_cert(cert_file, key_file)
        print(f"[HTTPS] Starting KYC Engine on https://{host}:{port}")
        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            ssl_certfile=str(cert_file),
            ssl_keyfile=str(key_file),
            timeout_graceful_shutdown=1,
        )
    else:
        config = uvicorn.Config(app, host=host, port=port, timeout_graceful_shutdown=1)

    class _FastExitServer(uvicorn.Server):
        def handle_exit(self, sig: int, frame) -> None:
            if self.should_exit:
                os._exit(0)
            print("\n[SHUTDOWN] Stopping KYC Engine...")
            with _audit_jobs_lock:
                _AUDIT_JOBS.clear()
            super().handle_exit(sig, frame)
            t = threading.Timer(1.5, lambda: os._exit(0))
            t.daemon = True
            t.start()

    server = _FastExitServer(config)
    try:
        server.run()
    except (KeyboardInterrupt, SystemExit):
        print("[SHUTDOWN] KYC Engine stopped cleanly.")