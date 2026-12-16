from __future__ import annotations

import base64
import logging
import os
import threading
import time
from typing import Any, Callable

# Thiết lập cấu hình FFmpeg RTSP (TCP + timeout 5s) TRƯỚC khi nạp OpenCV
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|stimeout;5000000|rw_timeout;5000000",
)

import cv2
import numpy as np

# Giới hạn 1 luồng OpenCV để tránh tranh chấp CPU trên VPS 1 vCPU
cv2.setNumThreads(1)
logger = logging.getLogger(__name__)

STALE_PHONE_CHANNEL_TTL = 60 * 60  # Dọn dẹp kênh điện thoại tạm sau 60 phút không hoạt động


def render_annotated_frame(
    frame_bgr: np.ndarray,
    result: dict[str, Any],
    source_label: str = "",
) -> bytes:
    """Vẽ Bounding Box, 17 khớp xương và dấu thời gian lên khung hình, mã hóa JPEG."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    connections = result.get("connections") or []

    for person in result.get("persons") or []:
        is_fall = bool(person.get("is_fall"))
        box_color = (103, 82, 255) if is_fall else (209, 214, 52)
        joint_color = (167, 154, 255) if is_fall else (255, 255, 233)

        bbox = person.get("bbox") or []
        if len(bbox) == 4:
            x1 = max(0, min(w - 1, int(bbox[0])))
            y1 = max(0, min(h - 1, int(bbox[1])))
            x2 = max(0, min(w - 1, int(bbox[2])))
            y2 = max(0, min(h - 1, int(bbox[3])))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)

            prob_pct = int(round(float(person.get("fall_probability", 0.0)) * 100))
            angle = int(round(float(person.get("torso_angle", 0.0))))
            label = f"ID {person.get('track_id')} | {person.get('status')} ({prob_pct}% - {angle} deg)"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            tag_y = max(th + 8, y1)
            cv2.rectangle(canvas, (x1, tag_y - th - 8), (min(w, x1 + tw + 10), tag_y), box_color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 5, tag_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255) if is_fall else (15, 23, 42),
                1,
                cv2.LINE_AA,
            )

        kps = person.get("keypoints") or []
        num_kps = len(kps)
        for a, b in connections:
            if a < num_kps and b < num_kps:
                p1, p2 = kps[a], kps[b]
                if p1.get("conf", 0.0) > 0.20 and p2.get("conf", 0.0) > 0.20:
                    cv2.line(
                        canvas,
                        (int(p1["x"]), int(p1["y"])),
                        (int(p2["x"]), int(p2["y"])),
                        box_color,
                        2,
                        cv2.LINE_AA,
                    )
        for pt in kps:
            if pt.get("conf", 0.0) > 0.20:
                cv2.circle(canvas, (int(pt["x"]), int(pt["y"])), 3, joint_color, -1, cv2.LINE_AA)

    # In dấu thời gian & tên nguồn camera ở đáy khung hình phục vụ bằng chứng cảnh báo
    stamp = time.strftime("%H:%M:%S %d/%m/%Y")
    footer_text = f"{stamp} | {source_label}" if source_label else stamp
    bar_h = max(20, int(h * 0.055))
    cv2.rectangle(canvas, (0, h - bar_h), (w, h), (12, 17, 28), -1)
    cv2.putText(
        canvas,
        footer_text,
        (8, h - max(5, int(bar_h * 0.28))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (241, 245, 249),
        1,
        cv2.LINE_AA,
    )

    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
    return buf.tobytes() if ok else b""


class StreamChannel:
    """Lưu trạng thái mới nhất của 1 camera (Điện thoại hoặc RTSP) để phát cho nhiều PC."""

    def __init__(self, stream_id: str, label: str, source_kind: str) -> None:
        self.stream_id = stream_id
        self.label = label
        self.source_kind = source_kind  # "phone" | "rtsp"
        self.cond = threading.Condition()
        self.seq_id: int = 0
        self.latest_jpeg: bytes = b""
        self.latest_result: dict[str, Any] = {"ok": True, "status": "IDLE", "persons": []}
        self.updated_at: float = time.time()
        self.active_fall_ids: set[int] = set()
        self.viewer_count: int = 0
        self.connected: bool = (source_kind == "phone")

    def acquire_viewer(self) -> None:
        with self.cond:
            self.viewer_count += 1

    def release_viewer(self) -> None:
        with self.cond:
            self.viewer_count = max(0, self.viewer_count - 1)


class RTSPCameraWorker(threading.Thread):
    """Luồng nền đọc camera IP (RTSP) 24/7 và đẩy kết quả vào StreamHub."""

    def __init__(
        self,
        stream_id: str,
        label: str,
        rtsp_url: str,
        ai_service: Any,
        hub: "StreamHub",
        target_fps: float = 8.0,
    ) -> None:
        super().__init__(name=f"rtsp-{stream_id}", daemon=True)
        self.stream_id = stream_id
        self.label = label
        self.rtsp_url = rtsp_url
        self.ai_service = ai_service
        self.hub = hub
        self.target_interval = 1.0 / max(1.0, min(20.0, target_fps))
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def _open_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)
        return cap

    def run(self) -> None:
        backoff = 2.0
        ch = self.hub.get_or_create_channel(self.stream_id, label=self.label, source_kind="rtsp")

        while not self._stop_event.is_set():
            cap = self._open_capture()

            if not cap.isOpened():
                ch.connected = False
                logger.warning(
                    "[RTSP %s] Không kết nối được camera, thử lại sau %.1fs",
                    self.stream_id,
                    backoff,
                )
                cap.release()
                self._stop_event.wait(backoff)
                backoff = min(15.0, backoff * 1.5)
                continue

            ch.connected = True
            logger.info("[RTSP %s] Đã kết nối luồng giám sát 24/7.", self.stream_id)
            backoff = 2.0
            last_infer_ts = 0.0

            try:
                while not self._stop_event.is_set():
                    # Dùng grab() liên tục để xả bộ đệm RTSP cũ, tránh trễ hình
                    if not cap.grab():
                        logger.warning(
                            "[RTSP %s] Mất tín hiệu khung hình, đang kết nối lại...",
                            self.stream_id,
                        )
                        break

                    now = time.perf_counter()
                    if (now - last_infer_ts) < self.target_interval:
                        time.sleep(0.005)
                        continue

                    ok, frame = cap.retrieve()
                    if not ok or frame is None:
                        continue

                    last_infer_ts = now
                    h, w = frame.shape[:2]
                    max_dim = max(h, w)
                    if max_dim > 480:
                        scale = 480.0 / max_dim
                        frame = cv2.resize(
                            frame,
                            (int(w * scale), int(h * scale)),
                            interpolation=cv2.INTER_AREA,
                        )

                    result = self.ai_service.predict_nonblocking(
                        frame, session_id=f"rtsp_{self.stream_id}", frame_ts=now
                    )
                    if result is not None:
                        self.hub.publish_frame(
                            stream_id=self.stream_id,
                            label=self.label,
                            source_kind="rtsp",
                            frame_bgr=frame,
                            result=result,
                        )
            finally:
                ch.connected = False
                cap.release()


class StreamHub:
    """Trung tâm quản lý toàn bộ luồng Phone Camera & RTSP Camera."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._channels: dict[str, StreamChannel] = {}
        self._workers: dict[str, RTSPCameraWorker] = {}
        self._alert_callback: Callable[[str, str, dict[str, Any], bytes], None] | None = None
        self._last_cleanup: float = 0.0

    def set_alert_callback(
        self, callback: Callable[[str, str, dict[str, Any], bytes], None]
    ) -> None:
        self._alert_callback = callback

    def _cleanup_stale_channels(self, now: float) -> None:
        if (now - self._last_cleanup) < 120.0:
            return
        self._last_cleanup = now
        stale_ids = [
            sid
            for sid, ch in self._channels.items()
            if ch.source_kind == "phone"
            and ch.viewer_count == 0
            and (now - ch.updated_at) > STALE_PHONE_CHANNEL_TTL
        ]
        for sid in stale_ids:
            self._channels.pop(sid, None)

    def get_or_create_channel(
        self, stream_id: str, label: str = "", source_kind: str = "phone"
    ) -> StreamChannel:
        with self._lock:
            self._cleanup_stale_channels(time.time())
            ch = self._channels.get(stream_id)
            if ch is None:
                ch = StreamChannel(stream_id, label or stream_id, source_kind)
                self._channels[stream_id] = ch
            elif label:
                ch.label = label
            return ch

    def get_channel(self, stream_id: str) -> StreamChannel | None:
        with self._lock:
            return self._channels.get(stream_id)

    def list_streams(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            self._cleanup_stale_channels(now)
            items = []
            for sid, ch in self._channels.items():
                is_online = (
                    ch.connected
                    if ch.source_kind == "rtsp"
                    else ((now - ch.updated_at) < 15.0)
                )
                items.append({
                    "stream_id": sid,
                    "label": ch.label,
                    "source_kind": ch.source_kind,
                    "online": is_online,
                    "viewers": ch.viewer_count,
                    "status": ch.latest_result.get("status", "IDLE"),
                })
            return items

    def publish_frame(
        self,
        stream_id: str,
        label: str,
        source_kind: str,
        frame_bgr: np.ndarray,
        result: dict[str, Any],
    ) -> None:
        ch = self.get_or_create_channel(stream_id, label=label, source_kind=source_kind)
        if source_kind == "phone":
            ch.connected = True

        persons = result.get("persons") or []
        current_fall_ids = {int(p["track_id"]) for p in persons if p.get("is_fall")}
        newly_fallen = current_fall_ids - ch.active_fall_ids
        ch.active_fall_ids = current_fall_ids

        # Render-on-Demand: Chỉ vẽ khung xương & mã hóa JPEG khi có PC đang xem hoặc có té ngã mới
        need_jpeg = (ch.viewer_count > 0) or bool(newly_fallen) or (ch.seq_id == 0)
        annotated_jpeg = (
            render_annotated_frame(frame_bgr, result, source_label=ch.label)
            if need_jpeg
            else b""
        )

        payload = dict(result)
        payload["stream_id"] = stream_id
        payload["stream_label"] = ch.label
        payload["source_kind"] = source_kind

        # Đính kèm ảnh Base64 vào gói SSE chỉ khi vừa phát hiện té ngã để PC lưu lịch sử
        if newly_fallen and annotated_jpeg:
            payload["alert_snapshot_b64"] = "data:image/jpeg;base64," + base64.b64encode(
                annotated_jpeg
            ).decode("ascii")

        with ch.cond:
            ch.seq_id += 1
            if annotated_jpeg:
                ch.latest_jpeg = annotated_jpeg
            ch.latest_result = payload
            ch.updated_at = time.time()
            ch.cond.notify_all()

        # Kích hoạt gửi Email / Telegram tự động ngay trên server (không cần mở web)
        if newly_fallen and self._alert_callback is not None:
            self._alert_callback(stream_id, ch.label, payload, annotated_jpeg)

    def add_rtsp_worker(
        self,
        stream_id: str,
        rtsp_url: str,
        ai_service: Any,
        label: str = "",
        target_fps: float = 8.0,
    ) -> bool:
        """Thêm mới và khởi chạy ngay một luồng RTSP Worker 24/7."""
        with self._lock:
            if not stream_id or not rtsp_url or stream_id in self._workers:
                return False
            display_label = label.strip() or f"RTSP: {stream_id}"
            self.get_or_create_channel(stream_id, label=display_label, source_kind="rtsp")
            worker = RTSPCameraWorker(
                stream_id=stream_id,
                label=display_label,
                rtsp_url=rtsp_url,
                ai_service=ai_service,
                hub=self,
                target_fps=target_fps,
            )
            self._workers[stream_id] = worker
            worker.start()
            return True

    def remove_rtsp_worker(self, stream_id: str) -> bool:
        """Dừng và gỡ bỏ một luồng RTSP Worker."""
        with self._lock:
            worker = self._workers.pop(stream_id, None)
            self._channels.pop(stream_id, None)
        if worker is not None:
            worker.stop()
            return True
        return False

    def start_rtsp_streams_from_env(self, ai_service: Any) -> None:
        """
        Đọc danh sách RTSP từ biến môi trường FALLGUARD_RTSP_STREAMS.
        Ví dụ: FALLGUARD_RTSP_STREAMS="PhongKhach=rtsp://admin:pass@192.168.1.10:554/cam/realmonitor?channel=1&subtype=1"
        """
        raw = os.environ.get("FALLGUARD_RTSP_STREAMS", "").strip()
        if not raw:
            return
        target_fps = float(os.environ.get("FALLGUARD_RTSP_FPS", "8.0"))
        for entry in raw.split(";"):
            entry = entry.strip()
            if "=" not in entry:
                continue
            name, url = entry.split("=", 1)
            self.add_rtsp_worker(
                stream_id=name.strip(),
                rtsp_url=url.strip(),
                ai_service=ai_service,
                target_fps=target_fps,
            )

    def shutdown(self) -> None:
        """Dừng toàn bộ tiến trình RTSP nền khi tắt server."""
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for w in workers:
            w.stop()


_hub = StreamHub()


def get_stream_hub() -> StreamHub:
    return _hub