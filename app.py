from __future__ import annotations

import asyncio
import atexit
import base64
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import html
import json
import math
import os
from pathlib import Path
import re
import smtplib
import sys
import threading
import time
import traceback
from typing import Any
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

import cv2
import numpy as np

# Giới hạn 1 luồng OpenCV trên mỗi worker để tránh tranh chấp CPU
cv2.setNumThreads(1)

# -----------------------------------------------------------------------------
# 1. THIẾT LẬP ĐƯỜNG DẪN GỐC & NẠP BIẾN MÔI TRƯỜNG TỪ FILE .env
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_env_file(env_path: Path) -> None:
    """Đọc tệp .env (ưu tiên python-dotenv nếu có, dự phòng parser thuần Python)."""
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=env_path, override=False)
    except ImportError:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            os.environ.setdefault(key, val)


load_env_file(ROOT / ".env")

try:
    from services.model_service import FallDetectionService, get_model_service
    from services.stream_worker import StreamHub, get_stream_hub
    from services.zalo_service import ZaloAlertService
except ImportError as exc:
    raise ImportError(
        "Không tìm thấy đầy đủ các module trong thư mục 'services' (model_service.py, stream_worker.py, zalo_service.py)."
    ) from exc

PREFERRED_POSE_MODEL = os.environ.get("FALLGUARD_POSE_MODEL", "yolo11n-pose.onnx").strip()

ai_service: FallDetectionService = get_model_service(
    strict_mode=False,
    pose_filename=PREFERRED_POSE_MODEL,
)
ai_service.model_dir = ROOT / "ai_models"

pose_candidates = [
    ai_service.model_dir / PREFERRED_POSE_MODEL,
    ai_service.model_dir / "yolo11s-pose.engine",
    ai_service.model_dir / "yolo11n-pose.engine",
    ai_service.model_dir / "yolo11s-pose.onnx",
    ai_service.model_dir / "yolo11n-pose.onnx",
    ai_service.model_dir / "yolo11s-pose.pt",
    ai_service.model_dir / "yolo11n-pose.pt",
    ai_service.model_dir / "yolov8n-pose.engine",
    ai_service.model_dir / "yolov8n-pose.onnx",
    ai_service.model_dir / "yolov8n-pose.pt",
]
ai_service.pose_path = next(
    (p for p in pose_candidates if p.exists() and (p.suffix != ".engine" or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1")),
    ai_service.model_dir / PREFERRED_POSE_MODEL,
)

config_candidates = [
    ai_service.model_dir / "Best_BiGRU_Attention_Config.npy",
    ai_service.model_dir / "Best BigRU Attention Config.npy",
]
ai_service.config_path = next(
    (p for p in config_candidates if p.exists()),
    ai_service.model_dir / "Best_BiGRU_Attention_Config.npy",
)

weights_candidates = [
    ai_service.model_dir / "Best_BiGRU_Attention_Model.pth",
    ai_service.model_dir / "Best BigRU Attention Model.pth",
]
ai_service.classifier_path = next(
    (p for p in weights_candidates if p.exists()),
    ai_service.model_dir / "Best_BiGRU_Attention_Model.pth",
)

stream_hub: StreamHub = get_stream_hub()
zalo_service: ZaloAlertService = ZaloAlertService(ROOT)


# -----------------------------------------------------------------------------
# 2. CẤU HÌNH MEDIAMTX API, LƯU TRỮ BỀN VỮNG & CẢNH BÁO ZALO / GMAIL
# -----------------------------------------------------------------------------
SMTP_SERVER = os.environ.get("FALLGUARD_SMTP_SERVER", "smtp.gmail.com").strip()
SMTP_PORT = int(os.environ.get("FALLGUARD_SMTP_PORT", "587"))
SENDER_EMAIL = os.environ.get("FALLGUARD_SENDER_EMAIL", "").strip()
SENDER_PASSWORD = os.environ.get("FALLGUARD_SENDER_PASSWORD", "").replace(" ", "").strip()
DEFAULT_RECIPIENT = os.environ.get("FALLGUARD_RECIPIENT_EMAIL", "").strip()
ADMIN_API_TOKEN = os.environ.get("FALLGUARD_ADMIN_TOKEN", "").strip()

MEDIAMTX_API_URL = os.environ.get("FALLGUARD_MEDIAMTX_API", "http://127.0.0.1:9997").rstrip("/")
MEDIAMTX_RTSP_BASE = os.environ.get("FALLGUARD_MEDIAMTX_RTSP_BASE", "rtsp://127.0.0.1:8554").rstrip("/")
RTSP_STORE_PATH = ROOT / "rtsp_cameras.json"
ALERT_SETTINGS_PATH = ROOT / "alert_settings.json"

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
STREAM_ID_REGEX = re.compile(r"[^a-zA-Z0-9_-]")
ALERT_COOLDOWN_SECONDS = 30
MAX_UPLOAD_IMAGE_BYTES = 5 * 1024 * 1024

_alert_lock = threading.Lock()
_rtsp_store_lock = threading.Lock()
_last_alert_sent_at: dict[str, float] = {}
_session_last_jpeg: dict[str, bytes] = {}


def _is_local_mediamtx_url(url: str) -> bool:
    """Nhận biết đường dẫn RTSP nội bộ của MediaMTX (dùng cho Phone WHIP hoặc cấu hình cục bộ)."""
    try:
        parsed = urllib_parse.urlparse(url.strip())
        host = (parsed.hostname or "").lower()
        port = parsed.port or 554
        return host in ("127.0.0.1", "localhost", "::1") and port == 8554
    except Exception:
        return False


def _mediamtx_api_call(method: str, endpoint: str, payload: dict[str, Any] | None = None) -> tuple[int, str]:
    """Gửi yêu cầu HTTP nội bộ tới MediaMTX Control API (127.0.0.1:9997)."""
    url = f"{MEDIAMTX_API_URL}{endpoint}"
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib_request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib_request.urlopen(req, timeout=3.5) as resp:
            return resp.status, resp.read().decode("utf-8", errors="ignore")
    except urllib_error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="ignore")
        return err.code, detail
    except Exception as exc:
        return 0, str(exc)


def _mediamtx_register_path(stream_id: str, source_url: str) -> tuple[bool, str]:
    """Đăng ký hoặc cập nhật path RTSP trên MediaMTX để phát WebRTC 30 FPS."""
    encoded_id = urllib_parse.quote(stream_id, safe="")
    payloads = [
        {"source": source_url, "sourceOnDemand": False, "rtspTransport": "tcp"},
        {"source": source_url, "sourceOnDemand": False},
    ]

    last_err = ""
    for payload in payloads:
        code, detail = _mediamtx_api_call("POST", f"/v3/config/paths/add/{encoded_id}", payload)
        if code in (200, 201, 204):
            return True, "added"

        if code == 400 and ("already exists" in detail.lower() or "exist" in detail.lower()):
            p_code, p_detail = _mediamtx_api_call("PATCH", f"/v3/config/paths/patch/{encoded_id}", payload)
            if p_code in (200, 204):
                return True, "patched"
            last_err = f"PATCH {p_code}: {p_detail}"
            continue

        last_err = f"POST {code}: {detail}"
        if code == 0:
            break

    return False, last_err


def _mediamtx_delete_path(stream_id: str) -> bool:
    """Xóa path RTSP động khỏi MediaMTX."""
    encoded_id = urllib_parse.quote(stream_id, safe="")
    code, _ = _mediamtx_api_call("DELETE", f"/v3/config/paths/delete/{encoded_id}")
    return code in (200, 204, 404)


def _load_saved_rtsp_cameras() -> dict[str, dict[str, Any]]:
    """Đọc danh sách camera RTSP đã lưu bền vững trong rtsp_cameras.json."""
    with _rtsp_store_lock:
        if not RTSP_STORE_PATH.exists():
            return {}
        try:
            raw = json.loads(RTSP_STORE_PATH.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}


def _write_saved_rtsp_cameras(cameras: dict[str, dict[str, Any]]) -> None:
    tmp_path = RTSP_STORE_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(cameras, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(RTSP_STORE_PATH)


def _save_rtsp_camera(stream_id: str, label: str, rtsp_url: str, fps: float) -> None:
    with _rtsp_store_lock:
        cameras: dict[str, dict[str, Any]] = {}
        if RTSP_STORE_PATH.exists():
            try:
                raw = json.loads(RTSP_STORE_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cameras = raw
            except Exception:
                cameras = {}
        cameras[stream_id] = {
            "stream_id": stream_id,
            "label": label,
            "rtsp_url": rtsp_url,
            "fps": fps,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        _write_saved_rtsp_cameras(cameras)


def _delete_saved_rtsp_camera(stream_id: str) -> bool:
    with _rtsp_store_lock:
        if not RTSP_STORE_PATH.exists():
            return False
        try:
            raw = json.loads(RTSP_STORE_PATH.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or stream_id not in raw:
                return False
            raw.pop(stream_id, None)
            _write_saved_rtsp_cameras(raw)
            return True
        except Exception:
            return False


def _email_is_configured() -> bool:
    return bool(
        SENDER_EMAIL
        and SENDER_PASSWORD
        and "your_email" not in SENDER_EMAIL.lower()
        and "xxxx" not in SENDER_PASSWORD.lower()
    )


def _load_initial_alert_config() -> dict[str, Any]:
    default_cfg: dict[str, Any] = {
        "send_zalo": bool(zalo_service.token),
        "send_email": bool(_email_is_configured() and DEFAULT_RECIPIENT),
        "recipient": DEFAULT_RECIPIENT,
    }
    if not ALERT_SETTINGS_PATH.exists():
        return default_cfg
    try:
        saved = json.loads(ALERT_SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            default_cfg["send_zalo"] = bool(saved.get("send_zalo", default_cfg["send_zalo"]))
            default_cfg["send_email"] = bool(saved.get("send_email", default_cfg["send_email"]))
            saved_recipient = str(saved.get("recipient") or "").strip()
            if saved_recipient and EMAIL_REGEX.match(saved_recipient):
                default_cfg["recipient"] = saved_recipient
    except Exception:
        pass
    return default_cfg


_runtime_alert_config: dict[str, Any] = _load_initial_alert_config()


def _get_alert_config_snapshot() -> dict[str, Any]:
    with _alert_lock:
        return {
            "send_zalo": bool(_runtime_alert_config["send_zalo"]),
            "send_email": bool(_runtime_alert_config["send_email"]),
            "recipient": str(_runtime_alert_config["recipient"] or ""),
        }


def _update_alert_config(
    send_zalo: bool | None = None,
    send_email: bool | None = None,
    recipient: str | None = None,
) -> dict[str, Any]:
    with _alert_lock:
        if send_zalo is not None:
            _runtime_alert_config["send_zalo"] = bool(send_zalo)
        if send_email is not None:
            _runtime_alert_config["send_email"] = bool(send_email)
        if recipient is not None:
            cleaned = recipient.strip()
            if not cleaned or EMAIL_REGEX.match(cleaned):
                _runtime_alert_config["recipient"] = cleaned
        snapshot = {
            "send_zalo": bool(_runtime_alert_config["send_zalo"]),
            "send_email": bool(_runtime_alert_config["send_email"]),
            "recipient": str(_runtime_alert_config["recipient"] or ""),
        }
        try:
            tmp_path = ALERT_SETTINGS_PATH.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_path.replace(ALERT_SETTINGS_PATH)
        except Exception:
            pass
        return snapshot


def _acquire_alert_slot(slot_key: str) -> int:
    """Kiểm tra Cooldown theo từng kênh/phiên an toàn đa luồng. Trả về 0 nếu được phép gửi."""
    now = time.time()
    with _alert_lock:
        stale_keys = [
            k for k, ts in _last_alert_sent_at.items()
            if (now - ts) > (ALERT_COOLDOWN_SECONDS * 2)
        ]
        for k in stale_keys:
            _last_alert_sent_at.pop(k, None)

        last_sent = _last_alert_sent_at.get(slot_key, 0.0)
        elapsed = now - last_sent
        if elapsed < ALERT_COOLDOWN_SECONDS:
            return max(1, int(math.ceil(ALERT_COOLDOWN_SECONDS - elapsed)))

        _last_alert_sent_at[slot_key] = now
        return 0


def _clear_alert_slots_by_prefix(prefix: str) -> None:
    with _alert_lock:
        keys_to_remove = [k for k in _last_alert_sent_at if k == prefix or k.startswith(f"{prefix}:")]
        for k in keys_to_remove:
            _last_alert_sent_at.pop(k, None)


def _send_email_worker(
    recipient_email: str,
    timestamp_str: str,
    probability: float,
    source_type: str,
    video_name: str,
    video_time: str,
    image_bytes: bytes | None,
    is_test: bool = False,
) -> None:
    """Gửi email cảnh báo trên luồng nền độc lập (Non-blocking)."""
    if not _email_is_configured():
        print("[EMAIL ALERT ERROR] Chưa cấu hình FALLGUARD_SENDER_EMAIL hoặc FALLGUARD_SENDER_PASSWORD.", flush=True)
        return

    try:
        msg = MIMEMultipart("related")
        subject_prefix = "[TEST] " if is_test else "🚨 [KHẨN CẤP] "
        msg["Subject"] = f"{subject_prefix}FallGuard AI - Phát hiện sự cố té ngã ({probability:.1f}%)"
        msg["From"] = f"FallGuard AI Alert <{SENDER_EMAIL}>"
        msg["To"] = recipient_email

        safe_ts = html.escape(timestamp_str)
        safe_vname = html.escape(video_name or "Webcam")
        safe_vtime = html.escape(video_time or "00:00")

        source_html = (
            f"<li><b>Nguồn phát hiện:</b> Video Demo (<code>{safe_vname}</code>)</li>"
            f"<li><b>Mốc thời gian trong video:</b> {safe_vtime}</li>"
            if source_type == "video" and video_name
            else f"<li><b>Nguồn phát hiện:</b> Camera trực tiếp ({safe_vname})</li>"
        )

        banner_bg = "#0c84ff" if is_test else "#ff3b30"
        banner_title = "Kiểm tra kết nối cảnh báo Email" if is_test else "⚠️ CẢNH BÁO PHÁT HIỆN TÉ NGÃ"
        event_label = "kiểm tra hệ thống" if is_test else "<b>té ngã</b>"
        snapshot_block = (
            "<p><b>Hình ảnh khoảnh khắc ghi nhận:</b></p>"
            "<img src='cid:fall_snapshot' style='width: 100%; border-radius: 8px; border: 1px solid #cbd5e1;' />"
            if image_bytes
            else ""
        )

        html_body = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 600px; margin: auto; border: 1px solid #e2e8f0; border-radius: 12px; overflow: hidden;">
            <div style="background: {banner_bg}; color: #ffffff; padding: 18px 24px;">
                <h2 style="margin: 0; font-size: 18px;">{banner_title}</h2>
                <p style="margin: 4px 0 0; font-size: 13px; opacity: 0.9;">Hệ thống giám sát thông minh FallGuard AI</p>
            </div>
            <div style="padding: 20px 24px; color: #1e293b; line-height: 1.6;">
                <p>Hệ thống vừa ghi nhận một sự kiện {event_label} với các thông tin chi tiết sau:</p>
                <ul style="background: #f8fafc; padding: 14px 20px 14px 36px; border-radius: 8px; border: 1px solid #e2e8f0;">
                    <li><b>Thời gian ghi nhận:</b> {safe_ts}</li>
                    <li><b>Độ tin cậy (Xác suất Fall):</b> <span style="color: #dc2626; font-weight: bold;">{probability:.1f}%</span></li>
                    {source_html}
                </ul>
                {snapshot_block}
                <p style="font-size: 12px; color: #64748b; margin-top: 20px; border-top: 1px solid #e2e8f0; padding-top: 12px;">
                    Email được gửi tự động từ hệ thống FallGuard AI. Vui lòng kiểm tra tình trạng người được giám sát ngay lập tức.
                </p>
            </div>
        </div>
        """

        msg.attach(MIMEText(html_body, "html", "utf-8"))

        if image_bytes:
            img_part = MIMEImage(image_bytes, _subtype="jpeg")
            img_part.add_header("Content-ID", "<fall_snapshot>")
            img_part.add_header("Content-Disposition", "inline", filename="fall_snapshot.jpg")
            msg.attach(img_part)

        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=15) as server:
            server.ehlo()
            server.starttls()
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.sendmail(SENDER_EMAIL, [recipient_email], msg.as_string())

        print(f"[EMAIL ALERT] Đã gửi cảnh báo tới {recipient_email} lúc {timestamp_str}", flush=True)
    except Exception as exc:
        print(f"[EMAIL ALERT ERROR] Gửi email thất bại: {exc}", flush=True)


def _on_server_stream_fall(
    stream_id: str, label: str, result: dict[str, Any], image_bytes: bytes
) -> None:
    """Callback kích hoạt tự động trên server khi Phone Camera hoặc RTSP phát hiện té ngã 24/7."""
    cfg = _get_alert_config_snapshot()
    ts_str = time.strftime("%H:%M:%S %d/%m/%Y")
    prob = float(result.get("fall_probability", 0.0))

    if cfg["send_zalo"] and _acquire_alert_slot(f"stream_{stream_id}:zalo") == 0:
        zalo_service.send_fall_alert_async(
            timestamp_str=ts_str,
            probability=prob,
            source_label=label,
            image_bytes=image_bytes,
            is_test=False,
        )

    recipient = cfg["recipient"] or DEFAULT_RECIPIENT
    if (
        cfg["send_email"]
        and recipient
        and EMAIL_REGEX.match(recipient)
        and _email_is_configured()
        and _acquire_alert_slot(f"stream_{stream_id}:email") == 0
    ):
        threading.Thread(
            target=_send_email_worker,
            args=(recipient, ts_str, prob, "camera", label, "", image_bytes, False),
            daemon=True,
        ).start()


stream_hub.set_alert_callback(_on_server_stream_fall)


# -----------------------------------------------------------------------------
# 3. CẤU HÌNH DJANGO SERVER (HỖ TRỢ CẢ ASGI Uvicorn & WSGI)
# -----------------------------------------------------------------------------
from django.conf import settings
from django.core.asgi import get_asgi_application
from django.core.management import execute_from_command_line
from django.core.wsgi import get_wsgi_application
from django.http import HttpResponse, JsonResponse, StreamingHttpResponse
from django.shortcuts import render
from django.urls import path, re_path
from django.views.decorators.cache import never_cache
from django.views.decorators.csrf import csrf_exempt
from django.views.static import serve

if not settings.configured:
    debug_flag = os.environ.get("DJANGO_DEBUG", "1").strip().lower() in ("1", "true", "yes")
    settings.configure(
        DEBUG=debug_flag,
        SECRET_KEY=os.environ.get("DJANGO_SECRET_KEY", "sic-ai-fallguard-standalone-secret-key"),
        ROOT_URLCONF=__name__,
        ALLOWED_HOSTS=["*"],
        INSTALLED_APPS=[
            "django.contrib.staticfiles",
            "django.contrib.contenttypes",
            "django.contrib.auth",
        ],
        MIDDLEWARE=[
            "django.middleware.common.CommonMiddleware",
            "django.middleware.clickjacking.XFrameOptionsMiddleware",
        ],
        TEMPLATES=[
            {
                "BACKEND": "django.template.backends.django.DjangoTemplates",
                "DIRS": [ROOT / "templates"],
                "APP_DIRS": True,
                "OPTIONS": {
                    "context_processors": [
                        "django.template.context_processors.static",
                    ],
                },
            },
        ],
        STATIC_URL="/static/",
        STATICFILES_DIRS=[ROOT / "static"],
    )
    import django
    django.setup()


# -----------------------------------------------------------------------------
# 4. HÀM TIỆN ÍCH PARSE REQUEST & VIEWS API
# -----------------------------------------------------------------------------
def _sanitize_stream_id(raw_id: object, default: str = "phone_cam") -> str:
    cleaned = STREAM_ID_REGEX.sub("", str(raw_id or "").strip())[:48]
    return cleaned or default


def _parse_frame_ts(raw_value: object) -> float | None:
    if raw_value is None or raw_value == "":
        return None
    try:
        ts = float(raw_value)
        return ts if math.isfinite(ts) and ts >= 0.0 else None
    except (TypeError, ValueError):
        return None


def _decode_b64_image(b64_str: str) -> bytes | None:
    if not b64_str:
        return None
    payload = b64_str.split(",", 1)[1] if "," in b64_str else b64_str
    payload = "".join(payload.split())
    try:
        raw_bytes = base64.b64decode(payload)
        if len(raw_bytes) > MAX_UPLOAD_IMAGE_BYTES:
            return None
        return raw_bytes
    except Exception:
        return None


def index_view(request):
    template_path = ROOT / "templates" / "index.html"
    if template_path.exists():
        return render(request, "index.html")
    return HttpResponse("<h3>Không tìm thấy tệp index.html trong thư mục templates/</h3>", status=404)


@csrf_exempt
@never_cache
def predict_view(request):
    if request.method != "POST":
        return JsonResponse({"ok": False, "error": "Chỉ chấp nhận phương thức POST"}, status=405)

    try:
        frame_bgr = None
        session_id = "default_session"
        frame_ts: float | None = None

        if request.FILES.get("image"):
            image_file = request.FILES["image"]
            if image_file.size > MAX_UPLOAD_IMAGE_BYTES:
                return JsonResponse(
                    {"ok": False, "error": "Kích thước khung hình vượt quá giới hạn 5MB."},
                    status=413,
                )

            session_id = (request.POST.get("session_id") or "default_session").strip()[:128]
            frame_ts = _parse_frame_ts(request.POST.get("frame_ts"))

            image_np = np.frombuffer(image_file.read(), dtype=np.uint8)
            frame_bgr = cv2.imdecode(image_np, cv2.IMREAD_COLOR)

        elif request.body:
            try:
                data = json.loads(request.body.decode("utf-8"))
                session_id = str(data.get("session_id") or "default_session").strip()[:128]
                frame_ts = _parse_frame_ts(data.get("frame_ts"))
                image_bytes = _decode_b64_image(str(data.get("image", "")))
                if image_bytes:
                    image_np = np.frombuffer(image_bytes, dtype=np.uint8)
                    frame_bgr = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
            except Exception:
                pass

        if frame_bgr is None:
            return JsonResponse(
                {"ok": False, "error": "Không thể giải mã hình ảnh từ frame gửi lên."},
                status=400,
            )

        result = ai_service.predict(frame_bgr, session_id=session_id, frame_ts=frame_ts)

        ok_enc, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok_enc:
            if len(_session_last_jpeg) > 32:
                _session_last_jpeg.clear()
            jpeg_bytes = buf.tobytes()
            _session_last_jpeg[session_id] = jpeg_bytes
            _session_last_jpeg["__latest__"] = jpeg_bytes

        return JsonResponse(result)

    except Exception as exc:
        traceback.print_exc()
        return JsonResponse({"ok": False, "error": f"Lỗi xử lý server: {str(exc)}"}, status=500)


@csrf_exempt
@never_cache
def stream_push_view(request):
    if request.method != "POST":
        return JsonResponse({"ok": False, "error": "Method not allowed"}, status=405)

    try:
        image_file = request.FILES.get("image")
        if not image_file:
            return JsonResponse({"ok": False, "error": "Thiếu dữ liệu ảnh."}, status=400)
        if image_file.size > MAX_UPLOAD_IMAGE_BYTES:
            return JsonResponse({"ok": False, "error": "Ảnh vượt quá 5MB."}, status=413)

        stream_id = _sanitize_stream_id(request.POST.get("stream_id"), default="phone_cam")
        label = (request.POST.get("label") or f"Điện thoại ({stream_id})").strip()[:64]
        frame_ts = _parse_frame_ts(request.POST.get("frame_ts"))

        image_np = np.frombuffer(image_file.read(), dtype=np.uint8)
        frame_bgr = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return JsonResponse({"ok": False, "error": "Không thể giải mã khung hình JPEG."}, status=400)

        result = ai_service.predict_nonblocking(
            frame_bgr, session_id=f"stream_{stream_id}", frame_ts=frame_ts
        )
        if result is None:
            return JsonResponse({"ok": True, "dropped": True})

        stream_hub.publish_frame(
            stream_id=stream_id,
            label=label,
            source_kind="phone",
            frame_bgr=frame_bgr,
            result=result,
        )
        return JsonResponse(result)
    except Exception as exc:
        traceback.print_exc()
        return JsonResponse({"ok": False, "error": f"Lỗi xử lý luồng: {str(exc)}"}, status=500)


@never_cache
def stream_list_view(request):
    """Trả về danh sách luồng kèm cờ persistent để giao diện cho phép xóa camera thêm từ web."""
    saved_ids = set(_load_saved_rtsp_cameras().keys())
    streams = []
    for item in stream_hub.list_streams():
        enriched = dict(item)
        enriched["persistent"] = item.get("stream_id") in saved_ids
        streams.append(enriched)
    return JsonResponse({"ok": True, "streams": streams})


@csrf_exempt
@never_cache
def stream_rtsp_view(request):
    """API thêm/gỡ Camera IP (RTSP), tự động nối MediaMTX WebRTC 30 FPS và lưu vào rtsp_cameras.json."""
    if request.method not in ("POST", "DELETE"):
        return JsonResponse({"ok": False, "error": "Method not allowed"}, status=405)

    if ADMIN_API_TOKEN:
        provided_token = (
            request.headers.get("X-Admin-Token") or request.GET.get("token") or ""
        ).strip()
        if provided_token != ADMIN_API_TOKEN:
            return JsonResponse({"ok": False, "error": "Sai mã xác thực quản trị."}, status=403)

    try:
        data = json.loads(request.body.decode("utf-8")) if request.body else {}
    except Exception:
        return JsonResponse({"ok": False, "error": "Payload JSON không hợp lệ."}, status=400)

    stream_id = _sanitize_stream_id(data.get("stream_id"), default="")
    if not stream_id:
        return JsonResponse({"ok": False, "error": "Thiếu stream_id hợp lệ."}, status=400)

    if request.method == "DELETE":
        removed = stream_hub.remove_rtsp_worker(stream_id)
        ai_service.reset(f"rtsp_{stream_id}")
        _clear_alert_slots_by_prefix(f"stream_{stream_id}")
        was_saved = _delete_saved_rtsp_camera(stream_id)
        if was_saved:
            _mediamtx_delete_path(stream_id)
        return JsonResponse(
            {
                "ok": True,
                "removed": removed or was_saved,
                "stream_id": stream_id,
                "mediamtx_removed": was_saved,
            }
        )

    rtsp_url = str(data.get("rtsp_url") or "").strip()
    if not rtsp_url.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return JsonResponse({"ok": False, "error": "Đường dẫn RTSP/HTTP không hợp lệ."}, status=400)

    label = str(data.get("label") or f"RTSP: {stream_id}").strip()[:64]
    try:
        fps = max(1.0, min(20.0, float(data.get("fps", 8.0))))
    except (TypeError, ValueError):
        fps = 8.0

    existing_ids = {s.get("stream_id") for s in stream_hub.list_streams()}
    if stream_id in existing_ids:
        return JsonResponse(
            {"ok": False, "error": f"Mã luồng '{stream_id}' đã tồn tại trên hệ thống."},
            status=409,
        )

    is_local_mtx = _is_local_mediamtx_url(rtsp_url)
    should_persist = bool(data.get("persist", not is_local_mtx)) and (not is_local_mtx)

    webrtc_ready = is_local_mtx
    worker_url = rtsp_url
    mediamtx_note = ""

    if not is_local_mtx:
        ok_mtx, mtx_detail = _mediamtx_register_path(stream_id, rtsp_url)
        if ok_mtx:
            webrtc_ready = True
            worker_url = f"{MEDIAMTX_RTSP_BASE}/{stream_id}"
            mediamtx_note = "WebRTC 30 FPS (MediaMTX)"
            print(f"[MEDIAMTX] Đã đăng ký path '{stream_id}' ({mtx_detail}) -> {worker_url}", flush=True)
        else:
            mediamtx_note = f"Fallback MJPEG (MediaMTX API: {mtx_detail})"
            print(f"[MEDIAMTX WARN] Không đăng ký được path '{stream_id}': {mtx_detail}", flush=True)

    added = stream_hub.add_rtsp_worker(
        stream_id=stream_id,
        rtsp_url=worker_url,
        ai_service=ai_service,
        label=label,
        target_fps=fps,
    )
    if not added:
        if not is_local_mtx and webrtc_ready:
            _mediamtx_delete_path(stream_id)
        return JsonResponse(
            {"ok": False, "error": f"Không thể khởi tạo luồng AI cho '{stream_id}'."},
            status=409,
        )

    if should_persist:
        _save_rtsp_camera(stream_id=stream_id, label=label, rtsp_url=rtsp_url, fps=fps)

    return JsonResponse(
        {
            "ok": True,
            "stream_id": stream_id,
            "label": label,
            "webrtc_ready": webrtc_ready,
            "persistent": should_persist,
            "detail": mediamtx_note,
        }
    )


@never_cache
def stream_mjpeg_view(request):
    stream_id = _sanitize_stream_id(request.GET.get("stream_id"), default="phone_cam")
    channel = stream_hub.get_or_create_channel(stream_id, source_kind="phone")

    async def frame_generator():
        channel.acquire_viewer()
        last_seq = -1
        try:
            while True:
                if channel.seq_id != last_seq and channel.latest_jpeg:
                    last_seq = channel.seq_id
                    jpeg = channel.latest_jpeg
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
                await asyncio.sleep(0.025)
        finally:
            channel.release_viewer()

    response = StreamingHttpResponse(
        frame_generator(),
        content_type="multipart/x-mixed-replace; boundary=frame",
    )
    response["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response["X-Accel-Buffering"] = "no"
    return response


@never_cache
def stream_events_view(request):
    stream_id = _sanitize_stream_id(request.GET.get("stream_id"), default="phone_cam")
    channel = stream_hub.get_or_create_channel(stream_id, source_kind="phone")

    async def event_generator():
        last_seq = -1
        yield ": connected\n\n"
        while True:
            if channel.seq_id != last_seq:
                last_seq = channel.seq_id
                data_str = json.dumps(channel.latest_result, ensure_ascii=False)
                yield f"data: {data_str}\n\n"
            await asyncio.sleep(0.03)

    response = StreamingHttpResponse(event_generator(), content_type="text/event-stream")
    response["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response["X-Accel-Buffering"] = "no"
    return response


@csrf_exempt
@never_cache
def zalo_webhook_view(request):
    if request.method == "GET":
        ok, detail = zalo_service.setup_webhook()
        return JsonResponse(
            {
                "ok": ok,
                "zalo_configured": bool(zalo_service.token),
                "webhook": detail,
                "subscribers": len(zalo_service.get_subscribers()),
            }
        )

    if request.method != "POST":
        return JsonResponse({"ok": False, "error": "Method not allowed"}, status=405)

    if zalo_service.secret_token:
        incoming_secret = (
            request.headers.get("X-Bot-Api-Secret-Token")
            or request.headers.get("X-Zalo-Secret-Token")
            or ""
        ).strip()
        if incoming_secret != zalo_service.secret_token:
            return JsonResponse({"ok": False, "error": "Sai Secret Token xác thực Zalo."}, status=403)

    try:
        payload = json.loads(request.body.decode("utf-8")) if request.body else {}
        zalo_service.process_webhook_payload(payload)
        return HttpResponse("ok")
    except Exception as exc:
        traceback.print_exc()
        return JsonResponse({"ok": False, "error": str(exc)}, status=500)


@csrf_exempt
@never_cache
def alert_settings_view(request):
    if request.method == "GET":
        cfg = _get_alert_config_snapshot()
        return JsonResponse({"ok": True, **cfg})

    if request.method != "POST":
        return JsonResponse({"ok": False, "error": "Method not allowed"}, status=405)

    try:
        data = json.loads(request.body.decode("utf-8")) if request.body else {}
    except Exception:
        return JsonResponse({"ok": False, "error": "Payload JSON không hợp lệ."}, status=400)

    send_zalo = data["send_zalo"] if "send_zalo" in data else None
    send_email = data["send_email"] if "send_email" in data else None
    recipient = str(data["recipient"]).strip() if "recipient" in data and data["recipient"] is not None else None

    if recipient and not EMAIL_REGEX.match(recipient):
        return JsonResponse({"ok": False, "error": "Địa chỉ Gmail không hợp lệ."}, status=400)

    updated = _update_alert_config(
        send_zalo=bool(send_zalo) if send_zalo is not None else None,
        send_email=bool(send_email) if send_email is not None else None,
        recipient=recipient,
    )
    return JsonResponse({"ok": True, **updated})


@csrf_exempt
@never_cache
def send_alert_email_view(request):
    if request.method != "POST":
        return JsonResponse({"ok": False, "error": "Method not allowed"}, status=405)

    try:
        try:
            data = json.loads(request.body.decode("utf-8"))
        except Exception:
            return JsonResponse({"ok": False, "error": "Payload JSON không hợp lệ."}, status=400)

        cfg = _get_alert_config_snapshot()
        session_id = str(data.get("session_id") or "default_session").strip()[:128]
        recipient = (data.get("recipient") or cfg["recipient"] or DEFAULT_RECIPIENT).strip()
        is_test = bool(data.get("is_test", False))

        raw_channel = str(data.get("channel") or "").strip().lower()
        if raw_channel == "zalo":
            want_zalo, want_email = True, False
        elif raw_channel == "email":
            want_zalo, want_email = False, True
        elif "send_zalo" in data or "send_email" in data:
            want_zalo = bool(data.get("send_zalo", False))
            want_email = bool(data.get("send_email", False))
        else:
            want_zalo, want_email = True, True

        if not want_zalo and not want_email:
            return JsonResponse({"ok": False, "error": "Cả hai kênh Zalo Bot và Gmail đều đang tắt."}, status=400)

        if want_email and (not recipient or not EMAIL_REGEX.match(recipient)):
            return JsonResponse({"ok": False, "error": "Địa chỉ email nhận cảnh báo không hợp lệ."}, status=400)

        if want_email and not _email_is_configured():
            return JsonResponse(
                {"ok": False, "error": "Chưa cấu hình FALLGUARD_SENDER_EMAIL hoặc FALLGUARD_SENDER_PASSWORD trong file .env."},
                status=400,
            )

        if want_zalo and not zalo_service.token:
            return JsonResponse({"ok": False, "error": "Chưa cấu hình token Zalo Bot trong file .env."}, status=400)

        sent_channels: list[str] = []
        skipped_channels: list[str] = []

        if want_zalo:
            remain_zalo = 0 if is_test else _acquire_alert_slot(f"{session_id}:zalo")
            if remain_zalo > 0:
                want_zalo = False
                skipped_channels.append(f"zalo ({remain_zalo}s)")
            else:
                sent_channels.append("zalo")

        if want_email:
            remain_email = 0 if is_test else _acquire_alert_slot(f"{session_id}:email")
            if remain_email > 0:
                want_email = False
                skipped_channels.append(f"email ({remain_email}s)")
            else:
                sent_channels.append("email")

        if not sent_channels:
            return JsonResponse(
                {
                    "ok": True,
                    "skipped": True,
                    "skipped_channels": skipped_channels,
                    "message": f"Đang trong thời gian chờ chống spam ({', '.join(skipped_channels)}).",
                }
            )

        timestamp_str = str(data.get("timestamp") or time.strftime("%H:%M:%S %d/%m/%Y"))
        try:
            probability = float(data.get("probability", 0.0))
        except (TypeError, ValueError):
            probability = 0.0

        source_type = str(data.get("source_type") or "camera")
        video_name = str(data.get("video_name") or "")
        video_time = str(data.get("video_time") or "")
        image_bytes = _decode_b64_image(str(data.get("snapshot") or ""))
        if not image_bytes:
            image_bytes = _session_last_jpeg.get(session_id) or _session_last_jpeg.get("__latest__")

        print(
            f"[ALERT DISPATCH] session={session_id} | channels={sent_channels} | bytes={len(image_bytes) if image_bytes else 0}",
            flush=True,
        )

        if want_zalo:
            zalo_label = (
                f"Video: {video_name} ({video_time})"
                if source_type == "video" and video_name
                else (video_name or "Camera trực tiếp")
            )
            zalo_service.send_fall_alert_async(
                timestamp_str=timestamp_str,
                probability=probability,
                source_label=zalo_label,
                image_bytes=image_bytes,
                is_test=is_test,
            )

        if want_email:
            threading.Thread(
                target=_send_email_worker,
                args=(recipient, timestamp_str, probability, source_type, video_name, video_time, image_bytes, is_test),
                daemon=True,
            ).start()

        return JsonResponse(
            {
                "ok": True,
                "sent_channels": sent_channels,
                "skipped_channels": skipped_channels,
                "message": f"Đã kích hoạt gửi cảnh báo qua {', '.join(sent_channels)}.",
            }
        )

    except Exception as exc:
        return JsonResponse({"ok": False, "error": str(exc)}, status=500)


@csrf_exempt
@never_cache
def reset_view(request):
    if request.method != "POST":
        return JsonResponse({"ok": False, "error": "Method not allowed"}, status=405)

    payload: dict[str, Any] = {}
    if request.body:
        try:
            payload = json.loads(request.body.decode("utf-8"))
        except Exception:
            payload = {}

    session_id = str(request.POST.get("session_id") or payload.get("session_id") or "default_session").strip()[:128]
    stream_id = _sanitize_stream_id(request.POST.get("stream_id") or payload.get("stream_id"), default="")

    ai_service.reset(session_id)
    _clear_alert_slots_by_prefix(session_id)
    _session_last_jpeg.pop(session_id, None)

    if stream_id:
        ai_service.reset(f"stream_{stream_id}")
        ai_service.reset(f"rtsp_{stream_id}")
        _clear_alert_slots_by_prefix(f"stream_{stream_id}")

    return JsonResponse({"ok": True, "status": "reset_success"})


@never_cache
def status_view(request):
    health_info = ai_service.health(load=True)
    cfg = _get_alert_config_snapshot()
    streams = stream_hub.list_streams()
    online_streams = sum(1 for s in streams if s.get("online"))
    mtx_code, _ = _mediamtx_api_call("GET", "/v3/config/paths/list")

    return JsonResponse(
        {
            "ok": health_info.get("ok", True),
            "status": "ready" if health_info.get("model_loaded") else "loading",
            "model_loaded": health_info.get("model_loaded", False),
            "load_error": health_info.get("load_error"),
            "device": health_info.get("device", "CPU"),
            "pose_backend": health_info.get("pose_backend", "PyTorch"),
            "pose_model": ai_service.pose_path.name,
            "imgsz": health_info.get("imgsz", 320),
            "gpu_name": health_info.get("gpu_name"),
            "active_sessions": health_info.get("active_sessions", 0),
            "active_streams": len(streams),
            "online_streams": online_streams,
            "mediamtx_api_ready": mtx_code == 200,
            "threshold": round(ai_service.threshold * 100, 2),
            "default_email": cfg["recipient"] or DEFAULT_RECIPIENT,
            "email_configured": _email_is_configured(),
            "zalo_configured": bool(zalo_service.token),
            "zalo_subscribers": len(zalo_service.get_subscribers()),
            "send_zalo": cfg["send_zalo"],
            "send_email": cfg["send_email"],
        }
    )


# -----------------------------------------------------------------------------
# 5. DANH SÁCH URLS VÀ STATIC FILES ROUTING
# -----------------------------------------------------------------------------
urlpatterns = [
    path("", index_view, name="index"),
    path("predict/", predict_view, name="predict"),
    path("api/predict/", predict_view, name="api_predict"),
    path("detector/predict/", predict_view),
    path("api/stream/push/", stream_push_view, name="stream_push"),
    path("api/streams/", stream_list_view, name="stream_list"),
    path("api/streams/rtsp/", stream_rtsp_view, name="stream_rtsp"),
    path("api/stream/mjpeg/", stream_mjpeg_view, name="stream_mjpeg"),
    path("api/stream/events/", stream_events_view, name="stream_events"),
    path("api/zalo/webhook/", zalo_webhook_view, name="zalo_webhook"),
    path("api/alert-settings/", alert_settings_view, name="alert_settings"),
    path("api/send-alert/", send_alert_email_view, name="send_alert_email"),
    path("reset/", reset_view, name="reset"),
    path("api/reset/", reset_view, name="api_reset"),
    path("status/", status_view, name="status"),
    path("api/health/", status_view, name="api_health"),
]

static_folder = ROOT / "static"
if static_folder.exists():
    urlpatterns.append(
        re_path(r"^static/(?P<path>.*)$", serve, {"document_root": str(static_folder)})
    )


# -----------------------------------------------------------------------------
# 6. KHỞI CHẠY SERVER, NẠP LẠI CAMERA ĐÃ LƯU & XUẤT ASGI/WSGI PRODUCTION
# -----------------------------------------------------------------------------
_bootstrapped = False


def _restore_saved_rtsp_cameras() -> None:
    """Tự động đăng ký lại MediaMTX và bật AI worker cho các camera lưu trong rtsp_cameras.json."""
    saved_cameras = _load_saved_rtsp_cameras()
    if not saved_cameras:
        return

    existing_ids = {s.get("stream_id") for s in stream_hub.list_streams()}
    for sid, item in saved_cameras.items():
        clean_id = _sanitize_stream_id(sid, default="")
        rtsp_url = str(item.get("rtsp_url") or "").strip()
        label = str(item.get("label") or f"RTSP: {clean_id}").strip()[:64]
        try:
            fps = max(1.0, min(20.0, float(item.get("fps", 8.0))))
        except (TypeError, ValueError):
            fps = 8.0

        if not clean_id or not rtsp_url or clean_id in existing_ids:
            continue

        worker_url = rtsp_url
        if not _is_local_mediamtx_url(rtsp_url):
            ok_mtx, mtx_detail = _mediamtx_register_path(clean_id, rtsp_url)
            if ok_mtx:
                worker_url = f"{MEDIAMTX_RTSP_BASE}/{clean_id}"
            else:
                print(f"[RESTORE WARN] MediaMTX không nhận path '{clean_id}': {mtx_detail}", flush=True)

        added = stream_hub.add_rtsp_worker(
            stream_id=clean_id,
            rtsp_url=worker_url,
            ai_service=ai_service,
            label=label,
            target_fps=fps,
        )
        if added:
            print(f"[RESTORE RTSP] Đã khôi phục camera '{label}' ({clean_id})", flush=True)


def _bootstrap_services() -> None:
    global _bootstrapped
    if _bootstrapped:
        return
    _bootstrapped = True
    try:
        ai_service.load()
        stream_hub.start_rtsp_streams_from_env(ai_service)
        _restore_saved_rtsp_cameras()
        if zalo_service.token and zalo_service.public_url:
            zalo_service.setup_webhook()
    except Exception as boot_err:
        print(f"[CẢNH BÁO] Lỗi nạp mô hình AI, RTSP Worker hoặc Zalo Bot lúc khởi động: {boot_err}", flush=True)


_bootstrap_services()
atexit.register(stream_hub.shutdown)

application = get_asgi_application()
wsgi_application = get_wsgi_application()


if __name__ == "__main__":
    host = os.environ.get("FALLGUARD_HOST", "127.0.0.1").strip()
    port = os.environ.get("FALLGUARD_PORT", "8000").strip()

    print("\n" + "=" * 68)
    print("  FALLGUARD AI - SERVER ĐANG KHỞI CHẠY")
    print(f"  Truy cập Dashboard : http://{host}:{port}")
    print(f"  Pose Backend       : {ai_service.pose_backend} ({ai_service.pose_path.name}, imgsz={ai_service.imgsz})")
    print(
        f"  Cảnh báo Email     : {'Sẵn sàng (' + SENDER_EMAIL + ')' if _email_is_configured() else 'Chưa cấu hình (.env)'}"
    )
    print(
        f"  Cảnh báo Zalo Bot  : {'Sẵn sàng (' + str(len(zalo_service.get_subscribers())) + ' người nhận)' if zalo_service.token else 'Chưa cấu hình (.env)'}"
    )
    print("=" * 68 + "\n")

    if len(sys.argv) == 1:
        sys.argv = ["app.py", "runserver", f"{host}:{port}", "--noreload"]

    execute_from_command_line(sys.argv)
