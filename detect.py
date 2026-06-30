# -*- coding: utf-8 -*-

import cv2
import math
import time
import traceback
from pathlib import Path

import numpy as np
from ultralytics import YOLO


# ============================================================
# Supported model formats
# ============================================================
SUPPORTED_MODEL_FORMATS = [".pt", ".onnx", ".engine"]

# Per-class mask overlay colours (BGR)
_MASK_COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
    (0, 255, 255), (255, 0, 255), (128, 255, 0), (0, 128, 255),
    (255, 128, 0), (128, 0, 255), (0, 255, 128), (255, 0, 128),
]


# ------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------

def _infer_task(weights: str) -> str:
    """
    Guess task from filename so Ultralytics does not print the
    'Unable to automatically guess model task' warning.
    Falls back to 'detect' when nothing obvious is found.
    """
    lower = weights.lower()
    for keyword, task in [
        ("seg", "segment"), ("mask", "segment"),
        ("pose", "pose"), ("cls", "classify"),
        ("obb", "obb"),
    ]:
        if keyword in lower:
            return task
    return "detect"


def _patch_names(model) -> None:
    """Fill gaps in model.names so every class ID has a string entry."""
    names = getattr(model, "names", None)
    if not isinstance(names, dict) or not names:
        return
    max_id = max(names.keys())
    added = [cid for cid in range(max_id + 1) if cid not in names]
    for cid in added:
        names[cid] = f"class_{cid}"
    if added:
        print(f"[INFO] model.names patched — added fallback for IDs: {added}")


def _is_version_mismatch(err: Exception) -> bool:
    return (
        isinstance(err, AttributeError)
        and "Can't get attribute" in str(err)
    )


def _get_class_name(names, class_id: int) -> str:
    try:
        if isinstance(names, dict):
            return names.get(class_id, str(class_id))
        if isinstance(names, list) and 0 <= class_id < len(names):
            return names[class_id]
    except Exception:
        pass
    return str(class_id)


# ------------------------------------------------------------
# Public API
# ------------------------------------------------------------

def load_model(weights):
    """
    Safely load a YOLO model.

    Supports  : .pt (PyTorch), .onnx (ONNX), .engine (TensorRT)
    Tasks     : detect, segment, classify, pose, obb
    Returns   : YOLO model on success, None on failure.
    """
    try:
        weights = str(weights)
        model_path = Path(weights)
        suffix = model_path.suffix.lower()

        if suffix not in SUPPORTED_MODEL_FORMATS:
            print(f"[ERROR] Unsupported model format: {suffix}")
            print(f"[INFO]  Supported: {SUPPORTED_MODEL_FORMATS}")
            return None

        if not model_path.exists():
            print(f"[ERROR] Model file not found: {weights}")
            return None

        print("=" * 60)
        print(f"[INFO] Loading YOLO model")
        print(f"[INFO] Path   : {weights}")
        print(f"[INFO] Format : {suffix}")
        print("=" * 60)

        is_pt     = suffix == ".pt"
        is_onnx   = suffix == ".onnx"
        is_engine = suffix == ".engine"

        # ------------------------------------------------------------------
        # Load — for .pt files, pass an explicit task so Ultralytics does
        # not print the "Unable to guess task" warning.
        # ------------------------------------------------------------------
        if is_pt:
            guessed_task = _infer_task(weights)
            print(f"[INFO] Inferred task: {guessed_task}")
            model = YOLO(weights, task=guessed_task)
        else:
            model = YOLO(weights)

        import torch
        cuda_available = torch.cuda.is_available()

        # Move PyTorch models to GPU; ONNX / TRT handle device internally
        if cuda_available and is_pt:
            try:
                model.to("cuda")
            except Exception as e:
                print(f"[WARNING] Failed to move model to GPU: {e}")

        # ------------------------------------------------------------------
        # TensorRT-specific: validate now (engines defer deserialisation
        # until first inference — catch version mismatches early).
        # ------------------------------------------------------------------
        if is_engine:
            print("[INFO] Validating TensorRT engine compatibility...")
            try:
                dummy = np.zeros((640, 640, 3), dtype=np.uint8)
                model(dummy, verbose=False)
                print("[INFO] TensorRT engine validated OK.")
            except Exception as trt_err:
                err_str = str(trt_err)
                if "create_execution_context" in err_str or "NoneType" in err_str:
                    print("=" * 60)
                    print("[ERROR] TensorRT engine VERSION MISMATCH")
                    print("[ERROR] The .engine was compiled on a different TensorRT version.")
                    print("[FIX  ] Re-export on THIS machine:")
                    print("[FIX  ]   yolo export model=best.pt format=engine device=0 half=True")
                    print("=" * 60)
                else:
                    print(f"[ERROR] TensorRT engine validation failed: {trt_err}")
                return None

        # Patch any gaps in model.names (common after TRT/ONNX export)
        _patch_names(model)

        # ------------------------------------------------------------------
        # Device / task summary
        # ------------------------------------------------------------------
        print("=" * 60)
        print("[INFO] YOLO model loaded successfully")

        task = getattr(model, "task", "unknown")
        print(f"[INFO] Task: {task}")

        model_device = "Unknown"
        is_gpu = False
        if is_engine:
            model_device = "cuda:0 (TensorRT Engine)"
            is_gpu = True
        elif is_onnx:
            if cuda_available:
                model_device = "cuda:0 (ONNX Runtime CUDA)"
                is_gpu = True
            else:
                model_device = "cpu (ONNX CPU)"
        else:
            try:
                model_device = str(model.device)
            except Exception:
                try:
                    model_device = str(next(model.model.parameters()).device)
                except Exception:
                    pass
            is_gpu = "cuda" in model_device.lower()

        print(f"[DEVICE] PyTorch CUDA available : {cuda_available}")
        print(f"[DEVICE] Model device           : {model_device}")
        if is_gpu:
            try:
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                gpu_name = "NVIDIA GPU"
            print(f"[DEVICE] GPU                    : {gpu_name}")
        print("=" * 60)
        return model

    except Exception as e:
        if _is_version_mismatch(e):
            import re
            match = re.search(r"'(\w+)'", str(e))
            cls_name = match.group(1) if match else "unknown"
            print("=" * 60)
            print(f"[ERROR] Ultralytics VERSION MISMATCH")
            print(f"[ERROR] Class '{cls_name}' not found in installed Ultralytics.")
            print(f"[ERROR] The model was saved with a different Ultralytics version.")
            print(f"[FIX  ] Option 1 — upgrade Ultralytics:")
            print(f"[FIX  ]   pip install ultralytics --upgrade")
            print(f"[FIX  ] Option 2 — re-export to ONNX on the training machine:")
            print(f"[FIX  ]   yolo export model=best.pt format=onnx")
            print("=" * 60)
        else:
            print(f"[ERROR] Failed to load model: {e}")
            traceback.print_exc()
        return None


def detect_objects(model, img, conf_thres=0.25, iou_thres=0.45, imgsz=1280):
    """
    Run YOLO inference — works for detection AND segmentation tasks,
    with .pt / .onnx / .engine formats.

    Returns the raw Ultralytics Results list, or None on failure.
    """
    try:
        if model is None:
            print("[ERROR] Model is None. Please load a valid model first.")
            return None
        if img is None:
            print("[ERROR] Input image is None.")
            return None

        start_time = time.time()

        import torch
        is_engine = str(getattr(model, "ckpt_path", "") or "").lower().endswith(".engine")
        # TRT engines have the device baked in; don't pass device= for them
        device_arg = None if is_engine else (0 if torch.cuda.is_available() else None)

        # verbose=False stops Ultralytics from calling result.verbose()
        # internally, which crashes when model.names has missing class IDs.
        results = model(
            img,
            imgsz=imgsz,
            conf=conf_thres,
            iou=iou_thres,
            verbose=False,
            device=device_arg,
        )

        total_ms = (time.time() - start_time) * 1000.0
        fps = 1000.0 / total_ms if total_ms > 0 else 0.0

        device_str = "TensorRT/GPU" if is_engine else "CPU"
        try:
            r0 = results[0] if results else None
            if r0 is not None and r0.boxes is not None and len(r0.boxes) > 0:
                device_str = str(r0.boxes.xyxy.device).upper()
            elif is_engine:
                device_str = "TensorRT/GPU"
            elif hasattr(model, "device") and model.device is not None:
                device_str = str(model.device).upper()
            elif device_arg is not None:
                device_str = f"CUDA:{device_arg}"
        except Exception:
            pass

        print(f"[SYSTEM SPEED] Total latency: {total_ms:.1f} ms | FPS: {fps:.2f} | Device: {device_str}")
        return results

    except Exception as e:
        print(f"[ERROR] Error during detection: {e}")
        traceback.print_exc()
        return None


def calculate_diagonal_length(x1, y1, x2, y2):
    width = x2 - x1
    height = y2 - y1
    return math.sqrt(width ** 2 + height ** 2)


def draw_custom_boxes(frame, results):
    """
    Draw bounding boxes (detection) and/or segmentation mask overlays.

    Works transparently for both detect and segment task results.
    """
    try:
        if frame is None:
            return None

        annotated_frame = frame.copy()

        if not results or len(results) == 0:
            return annotated_frame

        result = results[0]
        names = result.names

        # ------------------------------------------------------------------
        # Segmentation masks (drawn first so boxes appear on top)
        # ------------------------------------------------------------------
        if result.masks is not None and len(result.masks) > 0:
            try:
                img_h, img_w = frame.shape[:2]
                mask_data = result.masks.data.cpu().numpy()   # (N, H, W)
                classes_seg = (
                    result.boxes.cls.cpu().numpy()
                    if result.boxes is not None else
                    np.zeros(len(mask_data), dtype=int)
                )
                overlay = annotated_frame.copy()
                for mask, cls in zip(mask_data, classes_seg):
                    color = _MASK_COLORS[int(cls) % len(_MASK_COLORS)]
                    mask_resized = cv2.resize(
                        mask.astype(np.float32), (img_w, img_h)
                    )
                    bool_mask = mask_resized > 0.5
                    overlay[bool_mask] = color
                annotated_frame = cv2.addWeighted(annotated_frame, 0.6, overlay, 0.4, 0)
            except Exception as mask_err:
                print(f"[WARNING] Mask drawing failed: {mask_err}")

        # ------------------------------------------------------------------
        # Bounding boxes + labels
        # ------------------------------------------------------------------
        if result.boxes is None or len(result.boxes) == 0:
            return annotated_frame

        boxes   = result.boxes.xyxy.cpu().numpy()
        confs   = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        for box, conf, cls in zip(boxes, confs, classes):
            x1, y1, x2, y2 = map(int, box)
            class_id   = int(cls)
            class_name = _get_class_name(names, class_id)
            color      = _MASK_COLORS[class_id % len(_MASK_COLORS)]
            diagonal   = calculate_diagonal_length(x1, y1, x2, y2)

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            label = f"{class_name} {conf:.2f} D:{diagonal:.0f}"
            font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            (tw, th), bl = cv2.getTextSize(label, font, scale, thick)

            bg_y1 = max(y1 - th - bl - 5, 0)
            text_y = max(y1 - bl - 2, th + 2)

            cv2.rectangle(annotated_frame, (x1, bg_y1), (x1 + tw, y1), color, -1)
            cv2.putText(annotated_frame, label, (x1, text_y),
                        font, scale, (0, 0, 0), thick)

        return annotated_frame

    except Exception as e:
        print(f"[ERROR] Error drawing results: {e}")
        traceback.print_exc()
        return frame
