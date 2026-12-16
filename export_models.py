from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "ai_models"

DEFAULT_POSE_CANDIDATES = [
    "yolov8n-pose.pt",
    "yolo26n-pose.pt",
    "yolo26s-pose.pt",
]


def align_stride(imgsz: int, stride: int = 32) -> int:
  """Làm tròn kích thước ảnh lên bội số gần nhất của stride (32) cho YOLOv8."""
  return int(math.ceil(imgsz / stride) * stride)


def resolve_pt_model(model_dir: Path, custom_name: str | None = None) -> Path:
  """Tự động tìm tệp trọng số PyTorch (.pt) trong thư mục ai_models/."""
  if custom_name:
    target = model_dir / custom_name
    if not target.exists():
      raise FileNotFoundError(f"Không tìm thấy mô hình chỉ định tại: {target}")
    return target

  for name in DEFAULT_POSE_CANDIDATES:
    candidate = model_dir / name
    if candidate.exists():
      return candidate

  raise FileNotFoundError(
      f"Không tìm thấy tệp trọng số YOLO-Pose (.pt) trong thư mục: {model_dir}"
  )


def verify_classifier_assets(model_dir: Path) -> None:
  """Kiểm tra các tệp trọng số và cấu hình của mạng phân loại BiGRU-Attention."""
  required_groups = [
      ("Best_BiGRU_Attention_Model.pth", "Best BigRU Attention Model.pth"),
      ("Best_BiGRU_Attention_Config.npy", "Best BigRU Attention Config.npy"),
  ]
  print("\n[KIỂM TRA TÀI NGUYÊN MÔ HÌNH PHÂN LOẠI]")
  for candidates in required_groups:
    found = next(
        (model_dir / name for name in candidates if (model_dir / name).exists()),
        None,
    )
    if found:
      print(f"  [OK] Tìm thấy: {found.name}")
    else:
      print(
          f"  [CẢNH BÁO] Thiếu tệp: {candidates[0]} trong {model_dir}"
      )


def benchmark_model(
    model_path: Path,
    imgsz: int,
    device: str | int,
    warmup: int = 5,
    runs: int = 25,
) -> float:
  """Đo độ trễ suy luận trung bình (ms/frame) của mô hình đã nạp."""
  model = YOLO(str(model_path), task="pose")
  dummy_frame = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
  use_cuda_sync = torch.cuda.is_available() and device != "cpu"

  # Chạy khởi động trước (Warm-up)
  for _ in range(warmup):
    model.predict(
        source=dummy_frame,
        imgsz=imgsz,
        conf=0.18,
        classes=0,
        device=device,
        verbose=False,
    )

  if use_cuda_sync:
    torch.cuda.synchronize()

  t0 = time.perf_counter()
  for _ in range(runs):
    model.predict(
        source=dummy_frame,
        imgsz=imgsz,
        conf=0.18,
        classes=0,
        device=device,
        verbose=False,
    )
  if use_cuda_sync:
    torch.cuda.synchronize()

  elapsed_ms = ((time.perf_counter() - t0) / runs) * 1000.0
  return elapsed_ms


def export_onnx(
    pt_path: Path, imgsz: int, force: bool = False
) -> Path | None:
  """Xuất mô hình sang định dạng ONNX tối ưu cho cả CPU và GPU."""
  onnx_path = pt_path.with_suffix(".onnx")
  if onnx_path.exists() and not force:
    print(f"  -> Bỏ qua xuất ONNX (đã tồn tại: {onnx_path.name}). Dùng --force để ghi đè.")
    return onnx_path

  print(f"  -> Đang xuất ONNX (imgsz={imgsz}, opset=12, simplify=True)...")
  try:
    model = YOLO(str(pt_path))
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        dynamic=False,
        simplify=True,
        opset=12,
        device="cpu",
    )
    out_path = Path(exported)
    print(f"  [OK] Xuất ONNX thành công: {out_path.name}")
    return out_path
  except Exception as exc:
    print(f"  [LỖI] Không thể xuất ONNX: {exc}")
    print("  Gợi ý: Cài đặt thư viện hỗ trợ bằng lệnh: pip install onnx onnxslim onnxruntime")
    return None


def export_tensorrt(
    pt_path: Path, imgsz: int, force: bool = False
) -> Path | None:
  """Biên dịch mô hình sang TensorRT FP16 (.engine) nếu có GPU NVIDIA CUDA."""
  if not torch.cuda.is_available():
    print("  -> Bỏ qua TensorRT (hệ thống không có GPU NVIDIA CUDA).")
    return None

  engine_path = pt_path.with_suffix(".engine")
  if engine_path.exists() and not force:
    print(
        f"  -> Bỏ qua xuất TensorRT (đã tồn tại: {engine_path.name}). Dùng --force để ghi đè."
    )
    return engine_path

  gpu_name = torch.cuda.get_device_name(0)
  print(f"  -> Phát hiện GPU [{gpu_name}], đang biên dịch TensorRT FP16 (imgsz={imgsz})...")
  try:
    model = YOLO(str(pt_path))
    exported = model.export(
        format="engine",
        imgsz=imgsz,
        half=True,
        device=0,
        workspace=4,  # Giới hạn 4GB VRAM tránh tràn bộ nhớ trên GPU tầm trung
    )
    out_path = Path(exported)
    print(f"  [OK] Biên dịch TensorRT thành công: {out_path.name}")
    return out_path
  except Exception as exc:
    print(f"  [LỖI] Không thể biên dịch TensorRT: {exc}")
    print("  Gợi ý: Kiểm tra gói tensorrt / onnxruntime-gpu hoặc dùng bản ONNX thay thế.")
    return None


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Tối ưu và xuất mô hình YOLOv8-Pose sang ONNX / TensorRT cho FallGuard AI."
  )
  parser.add_argument(
      "--model",
      type=str,
      default=None,
      help="Tên file .pt trong thư mục ai_models/ (mặc định tự tìm yolov8n-pose.pt).",
  )
  parser.add_argument(
      "--imgsz",
      type=int,
      default=384,
      help="Kích thước ảnh đầu vào (tự động căn bội số của 32, mặc định: 384).",
  )
  parser.add_argument(
      "--format",
      type=str,
      choices=["all", "onnx", "engine"],
      default="all",
      help="Định dạng muốn xuất: all, onnx, hoặc engine (mặc định: all).",
  )
  parser.add_argument(
      "--force",
      action="store_true",
      help="Ghi đè lại tệp mô hình đã xuất trước đó.",
  )
  parser.add_argument(
      "--no-benchmark",
      action="store_true",
      help="Bỏ qua bước đo tốc độ suy luận sau khi xuất.",
  )
  args = parser.parse_args()

  aligned_imgsz = align_stride(args.imgsz, stride=32)
  if aligned_imgsz != args.imgsz:
    print(
        f"[LƯU Ý] Kích thước {args.imgsz} không chia hết cho 32 -> Tự động căn chỉnh thành {aligned_imgsz}."
    )

  pt_path = resolve_pt_model(MODEL_DIR, args.model)
  print("=" * 68)
  print("  FALLGUARD AI — TRÌNH XUẤT & TỐI ƯU HÓA MÔ HÌNH POSE ESTIMATION")
  print(f"  Mô hình gốc   : {pt_path}")
  print(f"  Kích thước ảnh: {aligned_imgsz}x{aligned_imgsz} (stride=32)")
  print(f"  Phần cứng     : {'CUDA (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'CPU'}")
  print("=" * 68)

  exported_artifacts: list[tuple[str, Path]] = [("PyTorch (.pt)", pt_path)]

  if args.format in ("all", "onnx"):
    print("\n[BƯỚC 1] Xuất mô hình định dạng ONNX:")
    onnx_file = export_onnx(pt_path, imgsz=aligned_imgsz, force=args.force)
    if onnx_file and onnx_file.exists():
      exported_artifacts.append(("ONNX (.onnx)", onnx_file))

  if args.format in ("all", "engine"):
    print("\n[BƯỚC 2] Biên dịch mô hình định dạng TensorRT:")
    engine_file = export_tensorrt(pt_path, imgsz=aligned_imgsz, force=args.force)
    if engine_file and engine_file.exists():
      exported_artifacts.append(("TensorRT (.engine)", engine_file))

  verify_classifier_assets(MODEL_DIR)

  if not args.no_benchmark and exported_artifacts:
    print("\n[ĐO HIỆU NĂNG SUY LUẬN THỰC TẾ]")
    infer_device: str | int = 0 if torch.cuda.is_available() else "cpu"
    for label, artifact_path in exported_artifacts:
      try:
        # ONNX chạy ổn định nhất trên CPUExecutionProvider nếu chưa cài onnxruntime-gpu
        dev = "cpu" if (artifact_path.suffix == ".onnx" and not torch.cuda.is_available()) else infer_device
        avg_ms = benchmark_model(artifact_path, imgsz=aligned_imgsz, device=dev)
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        print(f"  • {label:<20}: {avg_ms:6.2f} ms/frame  (~{fps:6.1f} FPS)")
      except Exception as exc:
        print(f"  • {label:<20}: Không thể đo benchmark ({exc})")

  print("\n[HOÀN TẤT] Đồng bộ hằng số YOLO_IMGSZ = "
        f"{aligned_imgsz} trong services/model_service.py và inferW = {aligned_imgsz} trong camera.js.")


if __name__ == "__main__":
  try:
    main()
  except Exception as err:
    print(f"\n[LỖI NGHIÊM TRỌNG] {err}", file=sys.stderr)
    sys.exit(1)