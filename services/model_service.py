from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any

# Giới hạn số luồng tính toán song song trước khi nạp NumPy / PyTorch / OpenCV
# Tránh tranh chấp context-switching trên VPS 1-2 vCPU
_CPU_THREADS = max(1, min(4, (os.cpu_count() or 2) // 2))
os.environ.setdefault("OMP_NUM_THREADS", str(_CPU_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_CPU_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_CPU_THREADS))

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(_CPU_THREADS)

try:
    import cv2
    cv2.setNumThreads(_CPU_THREADS)
except ImportError:
    cv2 = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# --- HẰNG SỐ CẤU HÌNH HỆ THỐNG ---
MAX_LEN = 16
MIN_INFER_FRAMES = 8               # Dự đoán sớm từ frame thứ 8 (bắt kịp video ngắn)
DECISION_WINDOW = 8
VOTE_THRESHOLD = 0.375             # >= 3/8 khung hình xác nhận nghi ngờ Fall
RELEASE_VOTE_THRESHOLD = 0.25      # Hysteresis chống nhấp nháy trạng thái
SESSION_TTL_SECONDS = 30 * 60
CLEANUP_INTERVAL_SECONDS = 60
MAX_ACTIVE_SESSIONS = 200
INPUT_SIZE = 102

# Chuẩn thời gian khung hình lúc huấn luyện (IMVIA Le2i: 25 FPS -> dt = 0.04s)
REF_FPS = 25.0
REF_DT = 1.0 / REF_FPS
MIN_VALID_DT = 0.015
MAX_CONTINUOUS_DT = 0.35
DT_SCALE_MIN = 0.75
DT_SCALE_MAX = 1.35

# Cấu hình phát hiện YOLO-Pose (đồng bộ stride=32 & ưu tiên YOLO11s-Pose)
DEFAULT_POSE_MODEL = "yolo11s-pose.onnx"
YOLO_IMGSZ = 384
YOLO_CONF_THRESHOLD = float(os.environ.get("FALLGUARD_YOLO_CONF", "0.28"))
YOLO_IOU_THRESHOLD = 0.45

# Cấu hình lọc chống nhận diện nhầm (Anti-Ghost 2.0) & Track Re-ID
MIN_VALID_KEYPOINTS = 6
MIN_KP_CONF = 0.35
MIN_TORSO_CONF = 0.40
MIN_LIMB_OR_HEAD_KPS = 2
MIN_SKELETON_TORSO_PX = 10.0
MIN_STATIC_MOTION_PX = 1.8
MAX_MISSED_FRAMES = 18
TRACK_REID_MAX_SECONDS = 1.25
LANDMARK_CONF_THRESHOLD = 0.20

# Ngưỡng bộ lọc hình học, sinh cơ học toàn thân & phối cảnh camera trên cao
MIN_FALL_TORSO_ANGLE = 42.0        # Góc nghiêng cột sống (vai-hông) >= 42 độ
MIN_CONFIRM_FALL_TORSO_ANGLE = 36.0  # Góc nghiêng tối thiểu bắt buộc khi chốt CONFIRMED_FALL
MAX_SEATED_TORSO_ANGLE = 28.0      # Góc nghiêng tối đa của tư thế ngồi thẳng an toàn
MIN_SEATED_TORSO_VERT = 0.84       # Tỷ lệ thẳng đứng cột sống tối thiểu khi ngồi an toàn
MAX_FALL_BBOX_RATIO = 1.15         # Tỷ lệ khung bao H/W <= 1.15
MIN_HIP_DROP_RATIO = 0.24          # Tâm hông sụt >= 24% chiều cao
MAX_COLLAPSE_RATIO = 0.62          # Tỷ lệ nén trục Y / chiều dài xương < 0.62
FORESHORTENED_SH_TORSO_RATIO = 0.76  # Bề rộng vai / chiều dài thân >= 0.76 -> bắt đầu nén phối cảnh
SEVERE_FORESHORTENED_SH_TORSO_RATIO = 0.92  # Nén phối cảnh mạnh đặc trưng khi nằm dọc trục camera
MAX_STANDING_LEG_ANGLE = 26.0      # Góc chân (hông-cổ chân) < 26 độ khi đứng cúi người
MIN_STANDING_LEG_VERT = 0.76       # Tỷ lệ duỗi thẳng đứng của chân >= 0.76 khi đứng cúi người
MAX_STANDING_FULL_ANGLE = 28.0     # Góc toàn thân (vai-cổ chân) < 28 độ khi đứng cúi người
MIN_KNEEL_HIP_ELEVATION = 0.55     # Hông cao hơn gối/cổ chân >= 0.55 * chiều dài thân -> đang khụy gối/bò
MIN_UPWARD_JUMP_RATIO = 0.20       # Cổ chân/hông bật lên >= 20% chiều cao -> đang nhảy (Parkour)
UPRIGHT_RECOVERY_FRAMES = 2        # Đứng/ngồi thẳng 2 frame liên tiếp sẽ giải phóng trạng thái Fall

# --- NGƯỠNG CHẨN ĐOÁN FSM: PHÂN BIỆT TÉ NGÃ VS. NẰM NGỦ & CỬA SỔ XÁC MINH ---
VERIFY_WINDOW_SECONDS = float(os.environ.get("FALLGUARD_VERIFY_SECONDS", "2.2"))
KINEMATIC_LOOKBACK_MIN_DT = 0.15   # Khoảng thời gian tối thiểu tính đạo hàm vận tốc (giây)
KINEMATIC_LOOKBACK_MAX_DT = 0.95   # Khoảng thời gian tối đa tính vận tốc va chạm (giây)
ABRUPT_IMPACT_MEMORY_SECONDS = 1.6 # Giữ dấu ấn va chạm đột ngột 1.6s để khớp với độ trễ BiGRU

# Ngưỡng chuyển động đột ngột của té ngã tự do
MIN_FALL_ANG_VEL = 52.0            # Vận tốc gập thân >= 52 độ/giây
MIN_FALL_HIP_DROP_VEL = 0.42       # Vận tốc hạ tâm hông >= 0.42 * chiều cao cơ thể / giây
MIN_FALL_HEIGHT_DROP_VEL = 0.48    # Vận tốc sụp khung bao >= 0.48 * chiều cao / giây (bắt ngã dọc camera)
MIN_ROLL_OFF_BED_HIP_VEL = 0.55    # Vận tốc sụt hông mạnh khi đang nằm ngủ bị lăn ngã xuống sàn

# Ngưỡng chuyển động chậm có kiểm soát (nằm ngủ / nghỉ ngơi)
SLOW_LYING_MAX_ANG_VEL = 36.0      # Ngả lưng chậm < 36 độ/giây
SLOW_LYING_MAX_HIP_VEL = 0.25      # Hạ hông chậm < 0.25 * chiều cao / giây
SLOW_LYING_MAX_HEIGHT_VEL = 0.30   # Giảm chiều cao khung bao chậm < 0.30 / giây
CONTROLLED_LYING_FRAMES = 5        # Số khung hình nằm êm xác nhận trạng thái nghỉ ngơi / ngủ

COCO_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


class BiGRUAttentionModel(nn.Module):
    """Mạng BiGRU 2 chiều kết hợp Feed-Forward Soft Attention."""

    def __init__(self, input_size: int = 102, hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.fc = nn.Linear(hidden_size * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(x)
        attention_scores = self.attention(output)
        attention_weights = torch.softmax(attention_scores, dim=1)
        context = torch.sum(output * attention_weights, dim=1)
        return self.fc(context)


class SessionByteTracker:
    """Bộ theo dõi ByteTrack độc lập cho từng phiên làm việc."""

    def __init__(self, frame_rate: int = 25) -> None:
        self._tracker = None
        self._fallback_next_id = 1
        self._fallback_boxes: dict[int, np.ndarray] = {}

        try:
            from ultralytics.trackers.byte_tracker import BYTETracker

            args = SimpleNamespace(
                track_high_thresh=0.40,
                track_low_thresh=0.15,
                new_track_thresh=0.45,
                track_buffer=35,
                match_thresh=0.80,
                fuse_score=True,
            )
            self._tracker = BYTETracker(args, frame_rate=frame_rate)
        except Exception as exc:
            logger.warning("Không thể khởi tạo BYTETracker trực tiếp (%s), dùng IoU dự phòng.", exc)

    def update(self, boxes_obj: Any, frame: np.ndarray) -> list[tuple[int, int]]:
        """Trả về danh sách cặp (detection_index, track_id) cho các đối tượng được theo dõi."""
        if boxes_obj is None or len(boxes_obj) == 0:
            if self._tracker is not None:
                try:
                    self._tracker.update(boxes_obj, frame)
                except Exception:
                    pass
            return []

        if self._tracker is not None:
            try:
                tracks = self._tracker.update(boxes_obj, frame)
                if tracks is None or len(tracks) == 0:
                    return []
                return [(int(row[7]), int(row[4])) for row in tracks]
            except Exception as exc:
                logger.debug("ByteTrack update fallback: %s", exc)

        xyxy = boxes_obj.xyxy.detach().cpu().numpy()
        assignments: list[tuple[int, int]] = []
        used_ids: set[int] = set()

        for det_idx, box in enumerate(xyxy):
            best_iou = 0.15
            best_id = None
            areaA = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))

            for tid, prev_box in self._fallback_boxes.items():
                if tid in used_ids:
                    continue
                xA = max(float(box[0]), float(prev_box[0]))
                yA = max(float(box[1]), float(prev_box[1]))
                xB = min(float(box[2]), float(prev_box[2]))
                yB = min(float(box[3]), float(prev_box[3]))
                inter = max(0.0, xB - xA) * max(0.0, yB - yA)
                areaB = max(0.0, float(prev_box[2] - prev_box[0])) * max(0.0, float(prev_box[3] - prev_box[1]))
                iou = inter / (areaA + areaB - inter + 1e-6)
                if iou > best_iou:
                    best_iou = iou
                    best_id = tid

            if best_id is None:
                best_id = self._fallback_next_id
                self._fallback_next_id += 1

            used_ids.add(best_id)
            self._fallback_boxes[best_id] = box
            assignments.append((det_idx, best_id))

        self._fallback_boxes = {tid: self._fallback_boxes[tid] for tid in used_ids}
        return assignments


@dataclass
class PersonState:
    """Động lực học chuẩn hóa, sinh cơ học toàn thân và máy trạng thái chẩn đoán 4 giai đoạn."""

    track_id: int
    strict_mode: bool = False
    stabilized_keypoints: np.ndarray | None = None
    prev_raw_flat: np.ndarray | None = None
    prev_velocity: np.ndarray | None = None
    prev_timestamp: float | None = None
    prev_hip_center: np.ndarray | None = None
    prev_height: float | None = None
    standing_height_ref: float | None = None
    standing_aspect_ref: float | None = None
    last_keypoints: np.ndarray | None = None
    last_confs: np.ndarray | None = None
    skeleton_buffer: deque = field(default_factory=lambda: deque(maxlen=MAX_LEN))
    hip_y_history: deque = field(default_factory=lambda: deque(maxlen=MAX_LEN))
    ankle_y_history: deque = field(default_factory=lambda: deque(maxlen=MAX_LEN))
    height_history: deque = field(default_factory=lambda: deque(maxlen=MAX_LEN))
    raw_kp_history: deque = field(default_factory=lambda: deque(maxlen=MAX_LEN))
    decision_buffer: deque = field(default_factory=lambda: deque(maxlen=DECISION_WINDOW))
    # Lịch sử động lực học thời gian thực: (ts, hip_y, torso_angle, box_h)
    kinematic_history: deque = field(default_factory=lambda: deque(maxlen=36))

    fall_probability: float = 0.0
    is_fall: bool = False
    previous_is_fall: bool = False
    fall_count: int = 0
    lying_streak: int = 0
    upright_streak: int = 0
    controlled_lying_streak: int = 0

    # Máy trạng thái chẩn đoán: NORMAL | LYING_CONTROLLED | SUSPECTED_FALL | CONFIRMED_FALL
    diagnosis_state: str = "NORMAL"
    suspected_since: float | None = None
    last_abrupt_motion_ts: float | None = None
    had_upright_before: bool = False
    verify_remaining_sec: float = 0.0
    last_ang_vel: float = 0.0
    last_hip_drop_vel: float = 0.0
    last_height_drop_vel: float = 0.0

    last_box: np.ndarray | None = None
    missed_frames: int = 0
    lost_since: float | None = None
    last_torso_angle: float = 0.0

    def reset_sequence(self, reset_diagnosis: bool = False) -> None:
        """Reset chuỗi BiGRU và đạo hàm khi gián đoạn khung hình kéo dài."""
        self.stabilized_keypoints = None
        self.prev_raw_flat = None
        self.prev_velocity = None
        self.prev_timestamp = None
        self.prev_hip_center = None
        self.prev_height = None
        self.skeleton_buffer.clear()
        self.hip_y_history.clear()
        self.ankle_y_history.clear()
        self.height_history.clear()
        self.raw_kp_history.clear()
        self.decision_buffer.clear()
        self.fall_probability = 0.0
        self.lying_streak = 0
        self.upright_streak = 0

        if reset_diagnosis:
            self.kinematic_history.clear()
            self.diagnosis_state = "NORMAL"
            self.suspected_since = None
            self.last_abrupt_motion_ts = None
            self.controlled_lying_streak = 0
            self.verify_remaining_sec = 0.0
            self.is_fall = False
            self.previous_is_fall = False

    def _stabilize_keypoints(
        self, keypoints: np.ndarray, confs: np.ndarray, box: np.ndarray | None = None
    ) -> np.ndarray:
        """Khử rung vi sai theo tỷ lệ kích thước người."""
        if self.stabilized_keypoints is None:
            self.stabilized_keypoints = keypoints.copy()
            return self.stabilized_keypoints

        box_h = float(box[3] - box[1]) if box is not None else 150.0
        deadzone = 1.9 if box_h < 95.0 else (1.4 if box_h < 140.0 else 1.1)

        diff = keypoints - self.stabilized_keypoints
        dist_sq = np.sum(diff * diff, axis=1, keepdims=True)
        valid_mask = (confs > LANDMARK_CONF_THRESHOLD)[:, None]
        moved_mask = valid_mask & (dist_sq >= (deadzone * deadzone))
        self.stabilized_keypoints = np.where(moved_mask, keypoints, self.stabilized_keypoints)
        return self.stabilized_keypoints

    def is_static_background_ghost(self) -> bool:
        """Kiểm tra vật thể đứng yên tuyệt đối (cánh cửa, tủ) suốt cửa sổ quan sát."""
        if len(self.raw_kp_history) < 10:
            return False
        stack = np.asarray(self.raw_kp_history, dtype=np.float32)
        motion_std = float(np.mean(np.std(stack, axis=0)))
        return motion_std < MIN_STATIC_MOTION_PX

    def has_recent_upward_jump(self) -> bool:
        """Kiểm tra xem đối tượng có vừa bật nhảy lên không trung hay không (Parkour / nhảy)."""
        if len(self.height_history) < 5:
            return False
        ref_h = max(float(np.percentile(self.height_history, 75)), 35.0)

        if len(self.ankle_y_history) >= 5:
            ay = np.asarray(self.ankle_y_history, dtype=np.float32)
            peak_idx = int(np.argmin(ay))
            if 0 < peak_idx < len(ay) - 1:
                upward_lift = float(np.max(ay[:peak_idx]) - ay[peak_idx])
                if (upward_lift / ref_h) >= MIN_UPWARD_JUMP_RATIO:
                    return True

        if len(self.hip_y_history) >= 5:
            hy = np.asarray(self.hip_y_history, dtype=np.float32)
            peak_idx = int(np.argmin(hy))
            if 0 < peak_idx < len(hy) - 1:
                upward_lift = float(np.max(hy[:peak_idx]) - hy[peak_idx])
                if (upward_lift / ref_h) >= (MIN_UPWARD_JUMP_RATIO + 0.04):
                    return True

        return False

    def is_recovering_upward(self) -> bool:
        """Kiểm tra tâm hông đang nâng dần lên (tư thế chống tay khụy gối đứng dậy)."""
        if len(self.hip_y_history) < 4 or len(self.height_history) < 4:
            return False
        hy = np.asarray(self.hip_y_history, dtype=np.float32)
        ref_h = max(float(np.percentile(self.height_history, 75)), 35.0)
        rise_px = float(hy[-4] - hy[-1])
        return (rise_px / ref_h) >= 0.08

    def has_significant_hip_drop(self) -> bool:
        """Kiểm tra độ sụt tâm hông đột ngột (loại trừ trường hợp vừa bật nhảy lên)."""
        if len(self.hip_y_history) < 4 or len(self.height_history) < 4:
            return False
        if self.has_recent_upward_jump():
            return False
        y_arr = np.asarray(self.hip_y_history, dtype=np.float32)
        ref_h = max(float(np.percentile(self.height_history, 75)), 30.0)
        drop_px = float(y_arr[-1] - np.min(y_arr))
        return (drop_px / ref_h) >= MIN_HIP_DROP_RATIO

    def update_kinematic_dynamics(
        self, now: float, box: np.ndarray | None
    ) -> tuple[float, float, float, bool]:
        """
        Đo vận tốc gập thân (độ/s), vận tốc hạ hông và vận tốc sụp khung bao (chiều cao/s)
        trong cửa sổ 0.15s - 0.95s để phân biệt ngã tự do với nằm ngủ từ từ.
        """
        curr_hip_y = float(self.hip_y_history[-1]) if self.hip_y_history else 0.0
        curr_box_h = max(float(box[3] - box[1]), 1.0) if box is not None else 100.0
        curr_angle = float(self.last_torso_angle)

        if self.kinematic_history and now < self.kinematic_history[-1][0]:
            self.kinematic_history.clear()

        self.kinematic_history.append((now, curr_hip_y, curr_angle, curr_box_h))

        ref_candidates = [curr_box_h, 35.0]
        if self.standing_height_ref is not None:
            ref_candidates.append(float(self.standing_height_ref))
        if self.height_history:
            ref_candidates.append(float(np.percentile(self.height_history, 75)))
        ref_h = max(ref_candidates)

        peak_ang_vel = 0.0
        peak_hip_drop_vel = 0.0
        peak_height_drop_vel = 0.0

        for old_ts, old_hip_y, old_angle, old_box_h in self.kinematic_history:
            dt = now - old_ts
            if dt < KINEMATIC_LOOKBACK_MIN_DT or dt > KINEMATIC_LOOKBACK_MAX_DT:
                continue

            ang_vel = max(0.0, curr_angle - old_angle) / dt
            hip_drop_vel = max(0.0, curr_hip_y - old_hip_y) / (ref_h * dt)
            height_drop_vel = max(0.0, old_box_h - curr_box_h) / (ref_h * dt)

            if ang_vel > peak_ang_vel:
                peak_ang_vel = ang_vel
            if hip_drop_vel > peak_hip_drop_vel:
                peak_hip_drop_vel = hip_drop_vel
            if height_drop_vel > peak_height_drop_vel:
                peak_height_drop_vel = height_drop_vel

        self.last_ang_vel = peak_ang_vel
        self.last_hip_drop_vel = peak_hip_drop_vel
        self.last_height_drop_vel = peak_height_drop_vel

        jumped_up = self.has_recent_upward_jump()
        is_abrupt_now = (not jumped_up) and (
            peak_ang_vel >= MIN_FALL_ANG_VEL
            or peak_hip_drop_vel >= MIN_FALL_HIP_DROP_VEL
            or peak_height_drop_vel >= MIN_FALL_HEIGHT_DROP_VEL
        )
        if is_abrupt_now:
            self.last_abrupt_motion_ts = now

        has_recent_abrupt_impact = (
            self.last_abrupt_motion_ts is not None
            and (now - self.last_abrupt_motion_ts) <= ABRUPT_IMPACT_MEMORY_SECONDS
        )
        return peak_ang_vel, peak_hip_drop_vel, peak_height_drop_vel, has_recent_abrupt_impact

    def evaluate_diagnosis_fsm(
        self,
        now: float,
        ai_prob: float,
        threshold: float,
        is_collapsed: bool,
        is_non_fall: bool,
        is_strong_lying: bool,
        is_static_ghost: bool,
        ang_vel: float,
        hip_drop_vel: float,
        height_drop_vel: float,
        has_recent_abrupt_impact: bool,
    ) -> tuple[bool, float, float]:
        """
        Máy trạng thái chẩn đoán 4 giai đoạn:
          NORMAL -> SUSPECTED_FALL (chờ VERIFY_WINDOW_SECONDS) -> CONFIRMED_FALL
          NORMAL -> LYING_CONTROLLED (nằm ngủ từ từ / đã nằm sẵn -> không báo động)
        Trả về: (raw_is_fall, vote_ratio, display_prob)
        """
        if is_static_ghost:
            self.decision_buffer.append(False)
            self.diagnosis_state = "NORMAL"
            self.suspected_since = None
            self.verify_remaining_sec = 0.0
            self.is_fall = False
            self.previous_is_fall = False
            return False, 0.0, 0.0

        if is_non_fall and self.upright_streak >= UPRIGHT_RECOVERY_FRAMES:
            self.had_upright_before = True

        is_slow_controlled_motion = (
            (not has_recent_abrupt_impact)
            and (ang_vel < SLOW_LYING_MAX_ANG_VEL)
            and (hip_drop_vel < SLOW_LYING_MAX_HIP_VEL)
            and (height_drop_vel < SLOW_LYING_MAX_HEIGHT_VEL)
        )

        # Yêu cầu có dấu hiệu nghiêng thân hoặc nằm thật sự để chặn báo nhầm lúc ngồi thẳng
        has_fall_posture_signal = (self.last_torso_angle >= MAX_SEATED_TORSO_ANGLE) or is_strong_lying
        has_real_tilt = (self.last_torso_angle >= MIN_CONFIRM_FALL_TORSO_ANGLE) or is_strong_lying

        dynamic_ai_hit = (
            (ai_prob >= threshold)
            and is_collapsed
            and has_fall_posture_signal
            and (not is_non_fall)
        )
        raw_is_fall = dynamic_ai_hit and (
            has_recent_abrupt_impact
            or (ai_prob >= max(threshold + 0.25, 0.78) and not is_slow_controlled_motion)
        )
        self.decision_buffer.append(raw_is_fall)

        vote_ratio = (
            float(sum(self.decision_buffer) / len(self.decision_buffer))
            if self.decision_buffer
            else 0.0
        )

        abrupt_fall_trigger = (not is_non_fall) and has_fall_posture_signal and (
            (vote_ratio >= VOTE_THRESHOLD and is_collapsed and has_recent_abrupt_impact)
            or (ai_prob >= threshold and is_strong_lying and has_recent_abrupt_impact)
            or (
                self.had_upright_before
                and is_strong_lying
                and has_recent_abrupt_impact
                and self.lying_streak >= 3
            )
            or (vote_ratio >= 0.50 and ai_prob >= 0.78 and is_collapsed and not is_slow_controlled_motion)
        )

        if self.diagnosis_state == "NORMAL":
            self.verify_remaining_sec = 0.0
            if abrupt_fall_trigger:
                self.diagnosis_state = "SUSPECTED_FALL"
                self.suspected_since = now
                self.controlled_lying_streak = 0
                self.verify_remaining_sec = VERIFY_WINDOW_SECONDS
            elif (
                (is_strong_lying or (is_collapsed and has_fall_posture_signal))
                and is_slow_controlled_motion
                and (not is_non_fall)
            ):
                self.controlled_lying_streak += 1
                if self.controlled_lying_streak >= CONTROLLED_LYING_FRAMES:
                    self.diagnosis_state = "LYING_CONTROLLED"
            else:
                self.controlled_lying_streak = 0

        elif self.diagnosis_state == "LYING_CONTROLLED":
            self.verify_remaining_sec = 0.0
            if is_non_fall and self.upright_streak >= UPRIGHT_RECOVERY_FRAMES:
                self.diagnosis_state = "NORMAL"
                self.controlled_lying_streak = 0
            elif (
                (not is_non_fall)
                and has_fall_posture_signal
                and hip_drop_vel >= MIN_ROLL_OFF_BED_HIP_VEL
                and (ai_prob >= threshold or is_strong_lying)
            ):
                self.diagnosis_state = "SUSPECTED_FALL"
                self.suspected_since = now
                self.controlled_lying_streak = 0
                self.verify_remaining_sec = VERIFY_WINDOW_SECONDS

        elif self.diagnosis_state == "SUSPECTED_FALL":
            if is_non_fall and self.upright_streak >= UPRIGHT_RECOVERY_FRAMES:
                self.diagnosis_state = "NORMAL"
                self.suspected_since = None
                self.verify_remaining_sec = 0.0
            else:
                start_ts = self.suspected_since if self.suspected_since is not None else now
                elapsed = max(0.0, now - start_ts)
                self.verify_remaining_sec = max(0.0, VERIFY_WINDOW_SECONDS - elapsed)

                if elapsed >= VERIFY_WINDOW_SECONDS:
                    still_down = (
                        has_real_tilt
                        and (is_collapsed or is_strong_lying or ai_prob >= threshold)
                        and (not is_non_fall)
                    )
                    if still_down:
                        self.diagnosis_state = "CONFIRMED_FALL"
                        self.verify_remaining_sec = 0.0
                    else:
                        self.diagnosis_state = "NORMAL"
                        self.suspected_since = None
                        self.verify_remaining_sec = 0.0

        elif self.diagnosis_state == "CONFIRMED_FALL":
            self.verify_remaining_sec = 0.0
            if is_non_fall and self.upright_streak >= UPRIGHT_RECOVERY_FRAMES:
                self.diagnosis_state = "NORMAL"
                self.suspected_since = None

        self.is_fall = (self.diagnosis_state == "CONFIRMED_FALL")
        if self.is_fall and not self.previous_is_fall:
            self.fall_count += 1
        self.previous_is_fall = self.is_fall

        if self.diagnosis_state == "CONFIRMED_FALL":
            display_prob = max(ai_prob, 0.84)
        elif self.diagnosis_state == "SUSPECTED_FALL":
            display_prob = max(ai_prob, min(0.74, threshold * 1.12))
        elif self.diagnosis_state == "LYING_CONTROLLED":
            display_prob = min(ai_prob * 0.30, threshold * 0.48)
        else:
            display_prob = ai_prob

        return raw_is_fall, vote_ratio, display_prob

    @staticmethod
    def _is_closeup_upper_body(
        keypoints: np.ndarray,
        box: np.ndarray,
        confs: np.ndarray,
        frame_shape: tuple[int, int],
    ) -> bool:
        """Phát hiện góc quay cận cảnh webcam (chỉ thấy đầu/vai, thân dưới bị cắt ở đáy ảnh)."""
        img_h = max(float(frame_shape[0]), 1.0)
        if float(box[3]) < img_h * 0.88:
            return False

        if any(confs[i] > LANDMARK_CONF_THRESHOLD for i in (13, 14, 15, 16)):
            return False

        head_pts = [keypoints[i] for i in (0, 1, 2) if confs[i] > LANDMARK_CONF_THRESHOLD]
        sh_pts = [keypoints[i] for i in (5, 6) if confs[i] > LANDMARK_CONF_THRESHOLD]
        if not (head_pts and sh_pts):
            return False

        mid_head = np.mean(head_pts, axis=0)
        mid_sh = np.mean(sh_pts, axis=0)
        if float(mid_head[1]) >= float(mid_sh[1]):
            return False

        if confs[5] > LANDMARK_CONF_THRESHOLD and confs[6] > LANDMARK_CONF_THRESHOLD:
            sh_dx = abs(float(keypoints[5, 0] - keypoints[6, 0]))
            sh_dy = abs(float(keypoints[5, 1] - keypoints[6, 1]))
            sh_tilt = math.degrees(math.atan2(sh_dy, sh_dx + 1e-6))
            if sh_tilt >= 32.0:
                return False

        return True

    def _compute_biomechanical_metrics(
        self, keypoints: np.ndarray, confs: np.ndarray
    ) -> tuple[float, float, float, bool, float, float, bool]:
        """Tính 7 chỉ số sinh cơ học & phối cảnh toàn thân."""
        sh_pts = [keypoints[i] for i in (5, 6) if confs[i] > LANDMARK_CONF_THRESHOLD]
        hip_pts = [keypoints[i] for i in (11, 12) if confs[i] > LANDMARK_CONF_THRESHOLD]
        knee_pts = [keypoints[i] for i in (13, 14) if confs[i] > LANDMARK_CONF_THRESHOLD]
        ankle_pts = [keypoints[i] for i in (15, 16) if confs[i] > LANDMARK_CONF_THRESHOLD]

        if not (sh_pts and hip_pts):
            return 1.0, 90.0, 0.0, False, 0.0, 0.0, False

        mid_sh = np.mean(sh_pts, axis=0)
        mid_hip = np.mean(hip_pts, axis=0)
        torso_len = max(float(np.linalg.norm(mid_sh - mid_hip)), 1.0)

        sh_to_torso_ratio = 0.0
        is_wide_arm_stand = False
        if confs[5] > LANDMARK_CONF_THRESHOLD and confs[6] > LANDMARK_CONF_THRESHOLD:
            sh_width = float(np.linalg.norm(keypoints[5] - keypoints[6]))
            sh_to_torso_ratio = sh_width / torso_len

            arm_xs = [
                float(keypoints[i, 0])
                for i in (7, 8, 9, 10)
                if confs[i] > LANDMARK_CONF_THRESHOLD
            ]
            if len(arm_xs) >= 2 and sh_width > 12.0:
                arm_span = max(arm_xs) - min(arm_xs)
                if (arm_span / sh_width) >= 1.85 and sh_to_torso_ratio < FORESHORTENED_SH_TORSO_RATIO:
                    is_wide_arm_stand = True

        chain_len = torso_len
        leg_chain_len = 0.0
        bottom_y = float(mid_hip[1])
        lower_target = None

        if knee_pts:
            mid_knee = np.mean(knee_pts, axis=0)
            thigh_len = float(np.linalg.norm(mid_hip - mid_knee))
            chain_len += thigh_len
            leg_chain_len += thigh_len
            bottom_y = max(bottom_y, float(mid_knee[1]))
            lower_target = mid_knee

            if ankle_pts:
                mid_ankle = np.mean(ankle_pts, axis=0)
                shin_len = float(np.linalg.norm(mid_knee - mid_ankle))
                chain_len += shin_len
                leg_chain_len += shin_len
                bottom_y = max(bottom_y, float(mid_ankle[1]))
                lower_target = mid_ankle
        elif ankle_pts:
            mid_ankle = np.mean(ankle_pts, axis=0)
            leg_len = float(np.linalg.norm(mid_hip - mid_ankle))
            chain_len += leg_len
            leg_chain_len += leg_len
            bottom_y = max(bottom_y, float(mid_ankle[1]))
            lower_target = mid_ankle

        top_y = float(mid_sh[1])
        if confs[0] > LANDMARK_CONF_THRESHOLD:
            top_y = min(top_y, float(keypoints[0, 1]))

        vertical_span = max(0.0, bottom_y - top_y)
        collapse_ratio = (vertical_span / chain_len) if chain_len >= 15.0 else 1.0
        hip_elevation_ratio = max(0.0, bottom_y - float(mid_hip[1])) / torso_len

        has_visible_legs = (lower_target is not None) and (leg_chain_len >= 12.0)
        if has_visible_legs:
            ldx = float(lower_target[0] - mid_hip[0])
            ldy = float(lower_target[1] - mid_hip[1])
            leg_angle = math.degrees(math.atan2(abs(ldx), max(0.0, ldy) + 1e-6))
            leg_vert_ratio = max(0.0, ldy) / leg_chain_len
        else:
            leg_angle = 90.0
            leg_vert_ratio = 0.0

        return (
            collapse_ratio,
            leg_angle,
            leg_vert_ratio,
            has_visible_legs,
            hip_elevation_ratio,
            sh_to_torso_ratio,
            is_wide_arm_stand,
        )

    def analyze_posture(
        self,
        keypoints: np.ndarray | None,
        box: np.ndarray | None,
        confs: np.ndarray | None = None,
        frame_shape: tuple[int, int] = (384, 384),
    ) -> tuple[bool, bool, bool]:
        """Phân tích tư thế: trả về (is_collapsed_or_lying, is_non_fall_posture, is_strong_floor_lying)."""
        if keypoints is None or box is None:
            return False, False, False

        c = confs if confs is not None else np.ones(17, dtype=np.float32)

        if self._is_closeup_upper_body(keypoints, box, c, frame_shape):
            self.last_torso_angle = 0.0
            return False, True, False

        w = max(float(box[2] - box[0]), 1.0)
        h = max(float(box[3] - box[1]), 1.0)
        aspect_ratio = h / w
        is_horizontal_box = aspect_ratio <= MAX_FALL_BBOX_RATIO

        sh_pts = [keypoints[i] for i in (5, 6) if c[i] > LANDMARK_CONF_THRESHOLD]
        hip_pts = [keypoints[i] for i in (11, 12) if c[i] > LANDMARK_CONF_THRESHOLD]
        ankle_pts = [keypoints[i] for i in (15, 16) if c[i] > LANDMARK_CONF_THRESHOLD]

        has_torso = bool(sh_pts and hip_pts)
        angle = 0.0
        torso_vert_ratio = 1.0
        full_body_angle = 0.0

        if has_torso:
            mid_shoulder = np.mean(sh_pts, axis=0)
            mid_hip = np.mean(hip_pts, axis=0)
            dx = float(mid_shoulder[0] - mid_hip[0])
            down_dy = float(mid_hip[1] - mid_shoulder[1])
            angle = math.degrees(math.atan2(abs(dx), max(0.0, down_dy) + 1e-6))
            torso_len = max(math.hypot(dx, down_dy), 1.0)
            torso_vert_ratio = max(0.0, down_dy) / torso_len

            if ankle_pts:
                mid_ankle = np.mean(ankle_pts, axis=0)
                fdx = float(mid_ankle[0] - mid_shoulder[0])
                fdy = float(mid_ankle[1] - mid_shoulder[1])
                full_body_angle = math.degrees(math.atan2(abs(fdx), max(0.0, fdy) + 1e-6))
            else:
                full_body_angle = angle
        else:
            angle = 90.0 if is_horizontal_box else 0.0
            full_body_angle = angle

        self.last_torso_angle = angle
        (
            collapse_ratio,
            leg_angle,
            leg_vert_ratio,
            has_visible_legs,
            hip_elevation_ratio,
            sh_to_torso_ratio,
            is_wide_arm_stand,
        ) = self._compute_biomechanical_metrics(keypoints, c)

        hip_drop = self.has_significant_hip_drop()
        jumped_up = self.has_recent_upward_jump()
        rising_up = self.is_recovering_upward()

        height_collapsed = False
        if (
            self.standing_height_ref is not None
            and self.prev_height is not None
            and self.standing_height_ref > 50.0
        ):
            height_collapsed = (self.prev_height / self.standing_height_ref) < 0.64

        torso_foreshortened = (sh_to_torso_ratio >= FORESHORTENED_SH_TORSO_RATIO)
        severe_foreshortening = (
            (sh_to_torso_ratio >= SEVERE_FORESHORTENED_SH_TORSO_RATIO)
            or (torso_foreshortened and collapse_ratio < MAX_COLLAPSE_RATIO)
        )
        aspect_collapsed_from_standing = (
            self.standing_aspect_ref is not None
            and self.standing_aspect_ref >= 1.75
            and aspect_ratio <= 0.62 * self.standing_aspect_ref
        )
        is_longitudinal_floor_lying = (
            has_torso
            and has_visible_legs
            and (not is_wide_arm_stand)
            and (aspect_ratio <= 1.25)
            and (
                severe_foreshortening
                or (
                    aspect_collapsed_from_standing
                    and (collapse_ratio < MAX_COLLAPSE_RATIO or angle >= 30.0)
                )
            )
            and (not rising_up)
        )

        img_h = max(float(frame_shape[0]), 1.0)
        img_w = max(float(frame_shape[1]), 1.0)
        edge_margin = max(8.0, 0.025 * max(img_w, img_h))
        touches_frame_edge = (
            float(box[0]) <= edge_margin
            or float(box[2]) >= (img_w - edge_margin)
            or float(box[3]) >= (img_h - edge_margin)
        )
        is_edge_cropped_lying = (
            has_torso
            and (not has_visible_legs)
            and touches_frame_edge
            and (not is_wide_arm_stand)
            and (aspect_ratio <= 1.25)
            and (angle >= 34.0 or severe_foreshortening)
            and (not rising_up)
        )

        legs_not_collapsed = (not has_visible_legs) or (
            collapse_ratio >= 0.72 and leg_vert_ratio >= 0.70
        )
        box_consistent_with_standing = is_wide_arm_stand or (
            aspect_ratio >= 1.38 and not torso_foreshortened
        )
        is_strictly_upright = (
            has_torso
            and (angle < 24.0)
            and (torso_vert_ratio >= 0.85)
            and legs_not_collapsed
            and box_consistent_with_standing
            and (not is_longitudinal_floor_lying)
            and (not is_edge_cropped_lying)
            and (not hip_drop)
            and (not height_collapsed)
        )

        # Tư thế ngồi thẳng / ngồi xếp bằng an toàn trên ghế, giường hoặc phản
        is_seated_upright = (
            has_torso
            and (angle < MAX_SEATED_TORSO_ANGLE)
            and (torso_vert_ratio >= MIN_SEATED_TORSO_VERT)
            and (sh_to_torso_ratio < SEVERE_FORESHORTENED_SH_TORSO_RATIO)
            and (self.last_ang_vel < 38.0)
            and (not is_longitudinal_floor_lying)
            and (not is_edge_cropped_lying)
        )

        is_standing_bend = (
            has_visible_legs
            and (leg_angle < MAX_STANDING_LEG_ANGLE)
            and (leg_vert_ratio >= MIN_STANDING_LEG_VERT)
            and (full_body_angle < MAX_STANDING_FULL_ANGLE)
            and (aspect_ratio >= 1.35)
            and (not torso_foreshortened)
            and (not hip_drop)
        )

        is_kneeling_or_recovering = (
            has_torso
            and has_visible_legs
            and (not is_longitudinal_floor_lying)
            and (not is_edge_cropped_lying)
            and (not torso_foreshortened)
            and (hip_elevation_ratio >= MIN_KNEEL_HIP_ELEVATION)
            and (not hip_drop)
            and (rising_up or (not self.previous_is_fall))
        )

        is_upright_jump_tuck = (
            has_torso
            and has_visible_legs
            and (not is_longitudinal_floor_lying)
            and (angle < 36.0)
            and (torso_vert_ratio >= 0.80)
            and (hip_elevation_ratio >= 0.45)
            and (jumped_up or (aspect_ratio >= 1.25 and not torso_foreshortened))
        )

        is_non_fall_posture = (
            is_strictly_upright
            or is_seated_upright
            or is_standing_bend
            or is_kneeling_or_recovering
            or is_upright_jump_tuck
        )

        if is_strictly_upright and has_visible_legs and (not is_wide_arm_stand):
            if self.prev_height is not None:
                if self.standing_height_ref is None:
                    self.standing_height_ref = self.prev_height
                else:
                    self.standing_height_ref = max(
                        self.standing_height_ref * 0.995, self.prev_height
                    )
            if aspect_ratio >= 1.65:
                if self.standing_aspect_ref is None:
                    self.standing_aspect_ref = aspect_ratio
                else:
                    self.standing_aspect_ref = max(
                        self.standing_aspect_ref * 0.995, aspect_ratio
                    )

        if is_non_fall_posture:
            return False, True, False

        is_foreshortened_lying = (
            has_torso
            and has_visible_legs
            and (collapse_ratio < MAX_COLLAPSE_RATIO)
            and (torso_vert_ratio < 0.72 or angle >= 34.0)
            and (hip_elevation_ratio < 0.55)
        )
        is_collapsed_or_lying = (
            (has_torso and angle >= MIN_FALL_TORSO_ANGLE and hip_elevation_ratio < 0.58)
            or (is_horizontal_box and (not has_torso or (angle >= 36.0 and hip_elevation_ratio < 0.52)))
            or (hip_drop and (angle >= MAX_SEATED_TORSO_ANGLE or severe_foreshortening or is_horizontal_box))
            or (height_collapsed and (angle >= MAX_SEATED_TORSO_ANGLE or severe_foreshortening or is_horizontal_box))
            or is_foreshortened_lying
            or is_longitudinal_floor_lying
            or is_edge_cropped_lying
        )

        is_strong_floor_lying = (
            (has_torso and angle >= 48.0 and aspect_ratio <= 1.45 and hip_elevation_ratio < 0.48)
            or (has_torso and angle >= 38.0 and aspect_ratio <= 1.05 and hip_elevation_ratio < 0.45)
            or (
                has_torso
                and has_visible_legs
                and collapse_ratio < 0.58
                and angle >= 34.0
                and hip_elevation_ratio < 0.48
            )
            or (is_edge_cropped_lying and angle >= 36.0 and aspect_ratio <= 1.15)
            or is_longitudinal_floor_lying
            or (height_collapsed and (angle >= 32.0 or aspect_ratio <= 1.10 or severe_foreshortening))
        )

        return is_collapsed_or_lying, False, is_strong_floor_lying

    def extract_kinetics(
        self,
        keypoints: np.ndarray,
        confs: np.ndarray | None = None,
        frame_ts: float | None = None,
        box: np.ndarray | None = None,
    ) -> np.ndarray:
        """Trích xuất vector 102 chiều chuẩn hóa không gian và thời gian thực (Delta-t)."""
        now = frame_ts if frame_ts is not None else time.perf_counter()
        eff_confs = confs if confs is not None else np.ones(17, dtype=np.float32)

        if self.prev_timestamp is not None:
            dt_gap = now - self.prev_timestamp
            if dt_gap < 0.0:
                self.reset_sequence(reset_diagnosis=True)
            elif dt_gap > MAX_CONTINUOUS_DT:
                self.reset_sequence(reset_diagnosis=(dt_gap > 2.5))

        clean_kp = (
            keypoints
            if self.strict_mode
            else self._stabilize_keypoints(keypoints, eff_confs, box=box)
        )
        self.last_keypoints = clean_kp.copy()
        self.last_confs = eff_confs.copy()
        self.raw_kp_history.append(clean_kp.copy())

        if self.strict_mode or confs is None:
            hip_center = (clean_kp[11] + clean_kp[12]) * 0.5
            shifted = clean_kp - hip_center
            head_y = float(clean_kp[0, 1])
            foot_y = float(max(clean_kp[15, 1], clean_kp[16, 1]))
            height = max(abs(foot_y - head_y), 1.0)
        else:
            l_hip_ok = eff_confs[11] > LANDMARK_CONF_THRESHOLD
            r_hip_ok = eff_confs[12] > LANDMARK_CONF_THRESHOLD

            if l_hip_ok and r_hip_ok:
                hip_center = (clean_kp[11] + clean_kp[12]) * 0.5
            elif l_hip_ok:
                hip_center = clean_kp[11].copy()
            elif r_hip_ok:
                hip_center = clean_kp[12].copy()
            elif self.prev_hip_center is not None:
                hip_center = self.prev_hip_center
            else:
                hip_center = (clean_kp[11] + clean_kp[12]) * 0.5

            self.prev_hip_center = hip_center
            shifted = clean_kp - hip_center

            head_ok = eff_confs[0] > LANDMARK_CONF_THRESHOLD
            foot_l_ok = eff_confs[15] > LANDMARK_CONF_THRESHOLD
            foot_r_ok = eff_confs[16] > LANDMARK_CONF_THRESHOLD
            sh_pts = [clean_kp[i] for i in (5, 6) if eff_confs[i] > LANDMARK_CONF_THRESHOLD]
            hip_pts = [clean_kp[i] for i in (11, 12) if eff_confs[i] > LANDMARK_CONF_THRESHOLD]

            if head_ok and (foot_l_ok or foot_r_ok):
                head_y = float(clean_kp[0, 1])
                foot_y = float(
                    max(
                        clean_kp[15, 1] if foot_l_ok else -1e9,
                        clean_kp[16, 1] if foot_r_ok else -1e9,
                    )
                )
                height = max(abs(foot_y - head_y), 1.0)
                self.prev_height = height
            elif sh_pts and hip_pts:
                torso_len = float(
                    np.linalg.norm(np.mean(sh_pts, axis=0) - np.mean(hip_pts, axis=0))
                )
                if torso_len >= 12.0:
                    est_height = torso_len * 2.85
                    height = (
                        (0.7 * est_height + 0.3 * self.prev_height)
                        if self.prev_height is not None
                        else est_height
                    )
                    self.prev_height = height
                elif self.prev_height is not None:
                    height = self.prev_height
                else:
                    height = max(abs(float(clean_kp[16, 1]) - float(clean_kp[0, 1])), 1.0)
            elif self.prev_height is not None:
                height = self.prev_height
            else:
                head_y = float(clean_kp[0, 1])
                foot_y = float(max(clean_kp[15, 1], clean_kp[16, 1]))
                height = max(abs(foot_y - head_y), 1.0)
                self.prev_height = height

        self.hip_y_history.append(float(hip_center[1]))
        self.height_history.append(float(height))

        ankle_ys = [
            float(clean_kp[i, 1])
            for i in (15, 16)
            if eff_confs[i] > LANDMARK_CONF_THRESHOLD
        ]
        if ankle_ys:
            self.ankle_y_history.append(max(ankle_ys))
        elif self.ankle_y_history:
            self.ankle_y_history.append(self.ankle_y_history[-1])

        features = np.zeros(INPUT_SIZE, dtype=np.float32)
        current_raw = (shifted * (1.0 / height)).reshape(-1)
        features[:34] = current_raw

        if self.prev_raw_flat is not None and self.prev_timestamp is not None:
            dt = max(MIN_VALID_DT, now - self.prev_timestamp)
            raw_scale = REF_DT / dt
            dt_scale = np.float32(max(DT_SCALE_MIN, min(DT_SCALE_MAX, raw_scale)))

            far_field_damping = np.float32(max(0.55, min(1.0, height / 95.0)))

            velocity = (current_raw - self.prev_raw_flat) * dt_scale * far_field_damping
            features[34:68] = velocity

            if self.prev_velocity is not None:
                features[68:102] = (
                    (velocity - self.prev_velocity) * dt_scale * far_field_damping
                )
            self.prev_velocity = velocity
        else:
            self.prev_velocity = np.zeros(34, dtype=np.float32)

        self.prev_raw_flat = current_raw.copy()
        self.prev_timestamp = now
        return features


@dataclass
class CameraState:
    """Quản lý đa đối tượng, nối lại quỹ đạo bị đứt (Track Re-ID) và ByteTrack theo phiên."""

    strict_mode: bool = False
    persons: dict[int, PersonState] = field(default_factory=dict)
    tracker: SessionByteTracker = field(default_factory=lambda: SessionByteTracker(frame_rate=25))
    processed_frames: int = 0
    last_seen: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock)

    @staticmethod
    def _box_center_and_diag(box: np.ndarray) -> tuple[np.ndarray, float]:
        cx = 0.5 * (box[0] + box[2])
        cy = 0.5 * (box[1] + box[3])
        diag = math.hypot(float(box[2] - box[0]), float(box[3] - box[1]))
        return np.array([cx, cy], dtype=np.float32), max(diag, 40.0)

    def _try_inherit_lost_track(
        self,
        new_tid: int,
        new_box: np.ndarray,
        now: float,
        active_ids: set[int],
    ) -> PersonState | None:
        """Nối lại quỹ đạo khi ByteTrack đánh mất ID cũ lúc người ngã nhanh và cấp ID mới."""
        new_center, new_diag = self._box_center_and_diag(new_box)
        best_old_id = None
        best_dist = float("inf")

        for old_id, candidate in self.persons.items():
            if old_id in active_ids or candidate.missed_frames == 0 or candidate.last_box is None:
                continue
            if candidate.lost_since is not None and (now - candidate.lost_since) > TRACK_REID_MAX_SECONDS:
                continue

            old_center, old_diag = self._box_center_and_diag(candidate.last_box)
            dist = float(np.linalg.norm(new_center - old_center))
            max_gate = max(160.0, 1.15 * max(new_diag, old_diag))
            if dist <= max_gate and dist < best_dist:
                best_dist = dist
                best_old_id = old_id

        if best_old_id is None:
            return None

        inherited = self.persons.pop(best_old_id)
        inherited.track_id = new_tid
        inherited.last_box = new_box
        inherited.missed_frames = 0
        inherited.lost_since = None
        self.persons[new_tid] = inherited
        return inherited

    def sync_bytetrack_persons(
        self,
        track_ids: list[int],
        detected_boxes: list[np.ndarray],
        detected_keypoints: list[np.ndarray],
        detected_confs: list[np.ndarray],
        now: float,
    ) -> list[tuple[PersonState, np.ndarray, np.ndarray, np.ndarray]]:
        """Đồng bộ danh sách PersonState từ ByteTrack có hỗ trợ nối lại quỹ đạo bị đứt."""
        matched_results = []
        active_ids = set(track_ids)

        for tid, box, kp, conf in zip(
            track_ids, detected_boxes, detected_keypoints, detected_confs
        ):
            person = self.persons.get(tid)
            if person is None:
                person = self._try_inherit_lost_track(tid, box, now, active_ids)
            if person is None:
                person = PersonState(
                    track_id=tid,
                    last_box=box,
                    strict_mode=self.strict_mode,
                )
                self.persons[tid] = person
            else:
                person.last_box = box
                person.missed_frames = 0
                person.lost_since = None

            matched_results.append((person, box, kp, conf))

        stale_ids = []
        for tid, person in self.persons.items():
            if tid not in active_ids:
                if person.missed_frames == 0:
                    person.lost_since = now
                person.missed_frames += 1
                if person.missed_frames > MAX_MISSED_FRAMES:
                    stale_ids.append(tid)

        for tid in stale_ids:
            self.persons.pop(tid, None)

        return matched_results


class FallDetectionService:
    """Dịch vụ dự đoán té ngã tích hợp ONNX/TensorRT YOLO11-Pose, ByteTrack, BiGRU-Attention và FSM."""

    def __init__(
        self, strict_mode: bool = False, pose_filename: str | None = None
    ) -> None:
        root = Path(__file__).resolve().parents[1]
        self.model_dir = root / "ai_models"

        preferred_pose = (
            pose_filename
            or os.environ.get("FALLGUARD_POSE_MODEL", DEFAULT_POSE_MODEL)
        ).strip() or DEFAULT_POSE_MODEL

        pose_candidates = [
            self.model_dir / preferred_pose,
            self.model_dir / "yolo11s-pose.engine",
            self.model_dir / "yolo11s-pose.onnx",
            self.model_dir / "yolo11s-pose.pt",
            self.model_dir / "yolo11n-pose.engine",
            self.model_dir / "yolo11n-pose.onnx",
            self.model_dir / "yolo11n-pose.pt",
            self.model_dir / "yolov8n-pose.engine",
            self.model_dir / "yolov8n-pose.onnx",
            self.model_dir / "yolov8n-pose.pt",
        ]
        self.pose_path = next(
            (
                p
                for p in pose_candidates
                if p.exists() and (p.suffix != ".engine" or torch.cuda.is_available())
            ),
            self.model_dir / preferred_pose,
        )

        classifier_candidates = [
            self.model_dir / "Best_BiGRU_Attention_Model.pth",
            self.model_dir / "Best BigRU Attention Model.pth",
        ]
        self.classifier_path = next(
            (p for p in classifier_candidates if p.exists()),
            self.model_dir / "Best_BiGRU_Attention_Model.pth",
        )

        config_candidates = [
            self.model_dir / "Best_BiGRU_Attention_Config.npy",
            self.model_dir / "Best BigRU Attention Config.npy",
        ]
        self.config_path = next(
            (p for p in config_candidates if p.exists()),
            self.model_dir / "Best_BiGRU_Attention_Config.npy",
        )

        self.strict_mode = strict_mode
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pose_model: Any | None = None
        self.pose_backend: str = "PyTorch"
        self.imgsz: int = YOLO_IMGSZ
        self.classifier: BiGRUAttentionModel | None = None
        self.threshold = 0.4577
        self.hidden_size = 64
        self.num_layers = 2
        self.model_loaded = False
        self.load_error: str | None = None

        self._load_lock = threading.RLock()
        self._model_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._states: dict[str, CameraState] = {}
        self._last_cleanup = 0.0

    def _validate_assets(self) -> None:
        env_pose = os.environ.get("FALLGUARD_POSE_MODEL", "").strip()
        candidates = [
            *([self.model_dir / env_pose] if env_pose else []),
            self.pose_path,
            self.model_dir / "yolo11s-pose.engine",
            self.model_dir / "yolo11s-pose.onnx",
            self.model_dir / "yolo11s-pose.pt",
            self.model_dir / "yolo11n-pose.engine",
            self.model_dir / "yolo11n-pose.onnx",
            self.model_dir / "yolo11n-pose.pt",
            self.model_dir / "yolov8n-pose.engine",
            self.model_dir / "yolov8n-pose.onnx",
            self.model_dir / "yolov8n-pose.pt",
        ]
        valid_candidates = [
            p
            for p in candidates
            if p.exists()
            and (p.suffix != ".engine" or torch.cuda.is_available())
        ]
        if valid_candidates:
            self.pose_path = valid_candidates[0]

        missing = [
            p
            for p in (self.pose_path, self.classifier_path, self.config_path)
            if not p.exists()
        ]
        if missing:
            files = "\n".join(f"- {p}" for p in missing)
            raise FileNotFoundError(f"Thiếu file model bắt buộc:\n{files}")

    def load(self) -> None:
        if self.model_loaded:
            return
        with self._load_lock:
            if self.model_loaded:
                return
            try:
                self._validate_assets()
                config = np.load(self.config_path, allow_pickle=True).item()
                self.hidden_size = int(config.get("hidden_size", 64))
                self.num_layers = int(config.get("num_layers", 2))
                self.threshold = float(config.get("threshold", 0.4577))

                classifier = BiGRUAttentionModel(
                    input_size=INPUT_SIZE,
                    hidden_size=self.hidden_size,
                    num_layers=self.num_layers,
                ).to(self.device)

                try:
                    state_dict = torch.load(
                        self.classifier_path, map_location=self.device, weights_only=True
                    )
                except TypeError:
                    state_dict = torch.load(self.classifier_path, map_location=self.device)

                classifier.load_state_dict(state_dict)
                classifier.eval()
                for p in classifier.parameters():
                    p.requires_grad_(False)

                from ultralytics import YOLO

                pose_model = YOLO(str(self.pose_path), task="pose")
                suffix = self.pose_path.suffix.lower()
                self.pose_backend = (
                    "TensorRT"
                    if suffix == ".engine"
                    else ("ONNX" if suffix == ".onnx" else "PyTorch")
                )

                model_imgsz = getattr(getattr(pose_model, "model", None), "imgsz", None)
                if isinstance(model_imgsz, (list, tuple)) and len(model_imgsz) >= 1:
                    self.imgsz = int(model_imgsz[0])
                elif isinstance(model_imgsz, int):
                    self.imgsz = model_imgsz

                dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
                pose_model.predict(
                    source=dummy,
                    verbose=False,
                    conf=YOLO_CONF_THRESHOLD,
                    imgsz=self.imgsz,
                    device=0 if self.device.type == "cuda" else "cpu",
                    classes=0,
                )
                with torch.inference_mode():
                    classifier(torch.zeros(1, MAX_LEN, INPUT_SIZE, device=self.device))

                self.classifier = classifier
                self.pose_model = pose_model
                self.model_loaded = True
                self.load_error = None
                print(
                    f"[OK] AI Service sẵn sàng | Thiết bị: {self.device} | "
                    f"Pose: {self.pose_backend} ({self.pose_path.name}, imgsz={self.imgsz}, conf={YOLO_CONF_THRESHOLD}) | "
                    f"VerifyWindow: {VERIFY_WINDOW_SECONDS:.1f}s"
                )
            except Exception as exc:
                self.load_error = f"{type(exc).__name__}: {exc}"
                logger.exception("Lỗi nạp mô hình AI:")
                raise

    def health(self, load: bool = False) -> dict[str, Any]:
        if load:
            try:
                self.load()
            except Exception:
                pass
        gpu_name = None
        if torch.cuda.is_available():
            try:
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                gpu_name = "CUDA GPU"
        return {
            "ok": self.load_error is None,
            "model_loaded": self.model_loaded,
            "strict_mode": self.strict_mode,
            "load_error": self.load_error,
            "device": str(self.device),
            "pose_backend": self.pose_backend,
            "pose_model": self.pose_path.name,
            "imgsz": self.imgsz,
            "gpu_name": gpu_name,
            "active_sessions": len(self._states),
            "verify_window_sec": VERIFY_WINDOW_SECONDS,
        }

    def _get_state(self, session_id: str) -> CameraState:
        with self._state_lock:
            now = time.time()
            if (now - self._last_cleanup) > CLEANUP_INTERVAL_SECONDS:
                self._last_cleanup = now
                stale = [
                    sid
                    for sid, s in self._states.items()
                    if now - s.last_seen > SESSION_TTL_SECONDS
                ]
                for sid in stale:
                    self._states.pop(sid, None)

            state = self._states.get(session_id)
            if state is None:
                if len(self._states) >= MAX_ACTIVE_SESSIONS:
                    oldest_sid = min(
                        self._states, key=lambda sid: self._states[sid].last_seen
                    )
                    self._states.pop(oldest_sid, None)

                state = CameraState(strict_mode=self.strict_mode)
                self._states[session_id] = state

            state.last_seen = time.time()
            return state

    def reset(self, session_id: str) -> None:
        with self._state_lock:
            self._states.pop(session_id, None)

    @staticmethod
    def _is_anatomically_valid(
        kp: np.ndarray,
        conf: np.ndarray | None,
        box: np.ndarray,
    ) -> bool:
        """Bộ lọc Anti-Ghost 2.0: Loại bỏ cánh cửa, tủ, ghế và khung xương suy biến."""
        bw = float(box[2] - box[0])
        bh = float(box[3] - box[1])
        if bw < 22.0 or bh < 22.0:
            return False

        if conf is not None:
            valid_mask = conf > MIN_KP_CONF
            if int(np.sum(valid_mask)) < MIN_VALID_KEYPOINTS:
                return False

            torso_count = sum(1 for i in (5, 6, 11, 12) if conf[i] > MIN_TORSO_CONF)
            if torso_count < 2:
                return False

            extremity_indices = (0, 1, 2, 3, 4, 7, 8, 9, 10, 13, 14, 15, 16)
            extremity_count = sum(1 for i in extremity_indices if conf[i] > 0.30)
            if extremity_count < MIN_LIMB_OR_HEAD_KPS:
                return False

            valid_pts = kp[valid_mask]
        else:
            valid_pts = kp

        x_std = float(np.std(valid_pts[:, 0]))
        y_std = float(np.std(valid_pts[:, 1]))
        if bh > 110.0 and x_std < 3.0:
            return False
        if max(x_std, y_std) < 6.0:
            return False

        c = conf if conf is not None else np.ones(17, dtype=np.float32)
        sh_pts = [kp[i] for i in (5, 6) if c[i] > LANDMARK_CONF_THRESHOLD]
        hip_pts = [kp[i] for i in (11, 12) if c[i] > LANDMARK_CONF_THRESHOLD]
        if sh_pts and hip_pts:
            torso_len = float(np.linalg.norm(np.mean(sh_pts, axis=0) - np.mean(hip_pts, axis=0)))
            if torso_len < MIN_SKELETON_TORSO_PX:
                return False

        return True

    @classmethod
    def _filter_tracked_persons(
        cls,
        result: Any,
        assignments: list[tuple[int, int]],
    ) -> tuple[list[int], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Kết hợp kết quả gán ID từ ByteTrack với bộ lọc giải phẫu Anti-Ghost 2.0."""
        if not assignments or result is None or getattr(result, "keypoints", None) is None:
            return [], [], [], []

        xy_tensor = result.keypoints.xy
        if xy_tensor is None or len(xy_tensor) == 0:
            return [], [], [], []

        xy_all = xy_tensor.detach().cpu().numpy().astype(np.float32)
        conf_tensor = getattr(result.keypoints, "conf", None)
        conf_all = (
            conf_tensor.detach().cpu().numpy().astype(np.float32)
            if conf_tensor is not None
            else None
        )
        boxes_tensor = getattr(result, "boxes", None)
        boxes_all = (
            boxes_tensor.xyxy.detach().cpu().numpy().astype(np.float32)
            if (boxes_tensor is not None and getattr(boxes_tensor, "xyxy", None) is not None)
            else None
        )

        ids_list, boxes_list, keypoints_list, confs_list = [], [], [], []
        num_dets = len(xy_all)

        for det_idx, track_id in assignments:
            if det_idx >= num_dets:
                continue

            kp = xy_all[det_idx]
            if (
                kp.shape != (17, 2)
                or not np.isfinite(kp).all()
                or float(np.abs(kp).sum()) == 0.0
            ):
                continue

            conf = conf_all[det_idx] if (conf_all is not None and len(conf_all) > det_idx) else None
            box = (
                boxes_all[det_idx]
                if (boxes_all is not None and len(boxes_all) > det_idx)
                else np.zeros(4, dtype=np.float32)
            )

            if not cls._is_anatomically_valid(kp, conf, box):
                continue

            ids_list.append(track_id)
            boxes_list.append(box)
            keypoints_list.append(kp)
            confs_list.append(conf if conf is not None else np.ones(17, dtype=np.float32))

        return ids_list, boxes_list, keypoints_list, confs_list

    def predict_nonblocking(
        self, frame: np.ndarray, session_id: str, frame_ts: float | None = None
    ) -> dict[str, Any] | None:
        """Bỏ qua frame nếu lõi AI đang bận suy luận (chống nghẽn cổ chai trên VPS 1 vCPU)."""
        if not self._model_lock.acquire(blocking=False):
            return None
        try:
            return self.predict(frame, session_id=session_id, frame_ts=frame_ts)
        finally:
            self._model_lock.release()

    def predict(
        self, frame: np.ndarray, session_id: str, frame_ts: float | None = None
    ) -> dict[str, Any]:
        self.load()
        assert self.pose_model is not None and self.classifier is not None

        state = self._get_state(session_id)
        started = time.perf_counter()
        eff_now = frame_ts if frame_ts is not None else started
        orig_height, orig_width = frame.shape[:2]

        with self._model_lock:
            yolo_device = 0 if self.device.type == "cuda" else "cpu"
            results = self.pose_model.predict(
                source=frame,
                verbose=False,
                conf=YOLO_CONF_THRESHOLD,
                iou=YOLO_IOU_THRESHOLD,
                imgsz=self.imgsz,
                device=yolo_device,
                classes=0,
                max_det=20,
            )
            result = results[0] if results else None

        persons_output: list[dict[str, Any]] = []
        overall_fall = False
        overall_suspected = False
        min_verify_remaining = 0.0
        total_fall_count = 0

        with state.lock:
            state.processed_frames += 1
            boxes_obj = getattr(result, "boxes", None) if result is not None else None
            assignments = state.tracker.update(boxes_obj, frame)
            track_ids, boxes, keypoints_list, confs_list = self._filter_tracked_persons(
                result, assignments
            )

            matched_targets = state.sync_bytetrack_persons(
                track_ids, boxes, keypoints_list, confs_list, now=eff_now
            )

            ready_persons: list[PersonState] = []
            ready_sequences: list[np.ndarray] = []

            for person, box, keypoints, confs in matched_targets:
                features = person.extract_kinetics(
                    keypoints, confs, frame_ts=eff_now, box=box
                )
                person.skeleton_buffer.append(features)

                buf_len = len(person.skeleton_buffer)
                if buf_len >= MIN_INFER_FRAMES:
                    seq = np.asarray(person.skeleton_buffer, dtype=np.float32)
                    if buf_len < MAX_LEN:
                        pad = np.repeat(seq[0:1], MAX_LEN - buf_len, axis=0)
                        seq = np.concatenate([pad, seq], axis=0)
                    ready_persons.append(person)
                    ready_sequences.append(seq)
                else:
                    person.fall_probability = 0.0
                    person.decision_buffer.append(False)

            # Batched Inference qua BiGRU-Attention
            if ready_sequences:
                batch_tensor = torch.from_numpy(np.stack(ready_sequences, axis=0)).to(
                    self.device
                )
                with torch.inference_mode():
                    logits = self.classifier(batch_tensor)
                    probabilities = torch.sigmoid(logits).squeeze(-1).cpu().numpy()

                if probabilities.ndim == 0:
                    probabilities = np.array([probabilities.item()])

                for p, prob in zip(ready_persons, probabilities):
                    p.fall_probability = float(prob)

            # Chẩn đoán kết hợp: BiGRU + Sinh cơ học + Động lực học va chạm + FSM 4 giai đoạn
            for person, box, keypoints, confs in matched_targets:
                is_static_ghost = person.is_static_background_ghost()
                is_collapsed, is_non_fall, is_strong_lying = person.analyze_posture(
                    keypoints, box, confs, frame_shape=(orig_height, orig_width)
                )

                # 1. Cập nhật bộ đếm tư thế đứng/ngồi thẳng / nằm trên sàn
                if is_non_fall:
                    person.upright_streak += 1
                    person.lying_streak = 0
                else:
                    person.upright_streak = 0
                    if is_strong_lying:
                        person.lying_streak += 1
                    elif not is_collapsed:
                        person.lying_streak = max(0, person.lying_streak - 1)

                # 2. Tính vận tốc động học (độ/s và chiều cao/s) để phân biệt ngã với nằm ngủ
                ang_vel, hip_drop_vel, height_drop_vel, has_abrupt_impact = (
                    person.update_kinematic_dynamics(eff_now, box)
                )

                # 3. Giảm xác suất giả khi đối tượng đang đứng, ngồi thẳng, khụy gối hoặc bật nhảy
                ai_prob = person.fall_probability
                if is_non_fall:
                    box_h = float(box[3] - box[1])
                    ai_prob *= 0.25 if box_h < 100.0 else 0.32

                # 4. Đánh giá qua Máy trạng thái 4 giai đoạn (có cửa sổ xác minh hậu va chạm)
                raw_is_fall, vote_ratio, display_prob = person.evaluate_diagnosis_fsm(
                    now=eff_now,
                    ai_prob=ai_prob,
                    threshold=self.threshold,
                    is_collapsed=is_collapsed,
                    is_non_fall=is_non_fall,
                    is_strong_lying=is_strong_lying,
                    is_static_ghost=is_static_ghost,
                    ang_vel=ang_vel,
                    hip_drop_vel=hip_drop_vel,
                    height_drop_vel=height_drop_vel,
                    has_recent_abrupt_impact=has_abrupt_impact,
                )
                person.fall_probability = display_prob

                is_suspected = (person.diagnosis_state == "SUSPECTED_FALL")
                if person.is_fall:
                    overall_fall = True
                elif is_suspected:
                    overall_suspected = True
                    if min_verify_remaining == 0.0 or person.verify_remaining_sec < min_verify_remaining:
                        min_verify_remaining = person.verify_remaining_sec
                total_fall_count += person.fall_count

                # Nhãn ASCII gọn cho cả OpenCV và Canvas trình duyệt
                if person.diagnosis_state == "CONFIRMED_FALL":
                    person_label = "FALL"
                elif person.diagnosis_state == "SUSPECTED_FALL":
                    person_label = f"VERIFY {person.verify_remaining_sec:.1f}s"
                elif person.diagnosis_state == "LYING_CONTROLLED":
                    person_label = "RESTING"
                else:
                    person_label = "NORMAL"

                render_kp = person.last_keypoints if person.last_keypoints is not None else keypoints
                points = [
                    {
                        "x": float(x),
                        "y": float(y),
                        "conf": float(confs[i]) if confs is not None else 1.0,
                    }
                    for i, (x, y) in enumerate(render_kp)
                ]

                persons_output.append({
                    "track_id": person.track_id,
                    "status": person_label,
                    "diagnosis_state": person.diagnosis_state,
                    "is_fall": person.is_fall,
                    "is_suspected": is_suspected,
                    "verify_remaining_sec": round(person.verify_remaining_sec, 1),
                    "raw_is_fall": raw_is_fall,
                    "fall_probability": round(display_prob, 6),
                    "vote_ratio": round(vote_ratio, 4),
                    "fall_count": person.fall_count,
                    "torso_angle": round(person.last_torso_angle, 1),
                    "ang_vel": round(ang_vel, 1),
                    "hip_drop_vel": round(hip_drop_vel, 2),
                    "bbox": (
                        [round(float(v), 1) for v in box] if box is not None else []
                    ),
                    "keypoints": points,
                })

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        max_prob = max([p["fall_probability"] for p in persons_output], default=0.0)

        overall_status = (
            "FALL"
            if overall_fall
            else (
                "SUSPECTED"
                if overall_suspected
                else ("NORMAL" if len(persons_output) > 0 else "NO_PERSON")
            )
        )

        return {
            "ok": True,
            "status": overall_status,
            "is_fall": overall_fall,
            "is_suspected": overall_suspected,
            "verify_remaining_sec": round(min_verify_remaining, 1) if overall_suspected else 0.0,
            "fall_probability": round(max_prob * 100, 2),
            "threshold": round(self.threshold * 100, 2),
            "fall_count": total_fall_count,
            "person_count": len(persons_output),
            "persons": persons_output,
            "processed_frames": state.processed_frames,
            "processing_ms": round(elapsed_ms, 1),
            "server_fps": round(1000.0 / elapsed_ms, 2) if elapsed_ms > 0 else 0.0,
            "image_width": orig_width,
            "image_height": orig_height,
            "connections": COCO_CONNECTIONS,
            "device": (
                f"CUDA ({self.pose_backend})"
                if self.device.type == "cuda"
                else f"CPU ({self.pose_backend})"
            ),
        }


_service: FallDetectionService | None = None
_service_lock = threading.Lock()


def get_model_service(
    strict_mode: bool = False, pose_filename: str | None = None
) -> FallDetectionService:
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = FallDetectionService(
                    strict_mode=strict_mode, pose_filename=pose_filename
                )
    return _service
