import os
import json
import io
import time
import numpy as np
from PIL import Image, ImageOps
import onnxruntime as ort

UPLOAD_CONFIDENCE_THRESHOLD = 32.0
CAMERA_CONFIDENCE_THRESHOLD = 40.0


class ReBakeryInference:
    def __init__(
        self,
        model_path: str = "models/rebakery.onnx",
        labels_path: str = "models/labels.json",
        confidence_threshold: float = UPLOAD_CONFIDENCE_THRESHOLD,
    ):
        # Cari file model & label
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = os.path.join(base_dir, model_path)
        self.labels_path = os.path.join(base_dir, labels_path)
        if not os.path.exists(self.model_path):
            int8_fallback = os.path.join(base_dir, "models", "rebakery.int8.onnx")
            if os.path.exists(int8_fallback):
                self.model_path = int8_fallback
        self.confidence_threshold = confidence_threshold
        self.architecture = "ConvNeXt-Tiny"

        # Load metadata label
        if os.path.exists(self.labels_path):
            with open(self.labels_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.classes = data.get("classes", [])
                self.emoji_map = data.get("emoji", {})
                model_info = data.get("model_info", {})
                self.architecture = model_info.get("architecture", self.architecture)
        else:
            # Fallback jika labels.json belum dipindah
            self.classes = [
                "Baguette", "Croissant", "Cromboloni",
                "Donut", "Hole_Donut", "Pie_Susu",
                "Pretzel", "Sliced_Bread"
            ]
            self.emoji_map = {
                "Baguette": "🥖", "Croissant": "🥐", "Cromboloni": "🌀",
                "Donut": "🍩", "Hole_Donut": "⭕", "Pie_Susu": "🥧",
                "Pretzel": "🥨", "Sliced_Bread": "🍞"
            }

        # Load ONNX Session (Classifier)
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model ONNX tidak ditemukan di: {self.model_path}. Silakan salin rebakery.int8.onnx atau rebakery.onnx ke folder models/")

        self.session = ort.InferenceSession(self.model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.image_size = 224

        # Load ONNX Session (YOLO11s Object Detector, opsional jika file sudah ditaruh)
        self.detector_path = os.path.join(base_dir, "models", "rebakery_detector.onnx")
        self.detector_session = None
        self.detector_input_name = None
        if os.path.exists(self.detector_path):
            self.detector_session = ort.InferenceSession(self.detector_path, providers=['CPUExecutionProvider'])
            self.detector_input_name = self.detector_session.get_inputs()[0].name
        self.det_size = 640
        self.det_conf = 0.25
        self.det_iou = 0.50
        self.fusion_w_yolo = 0.70

        # Pre-filter wajah manusia (OpenCV Haar Cascade, ~5 ms) agar wajah tidak terdeteksi sebagai roti bulat
        self.face_cascade = None
        try:
            import cv2
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if os.path.exists(cascade_path):
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
        except Exception:
            self.face_cascade = None

        # ImageNet constants
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def preprocess(self, image_bytes: bytes) -> np.ndarray:
        """Decode image bytes, fix EXIF orientation, resize 224x224, normalize ke NCHW Float32"""
        img = Image.open(io.BytesIO(image_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        
        # Konversi ke array [0, 1]
        arr = np.array(img, dtype=np.float32) / 255.0  # HWC
        arr = np.transpose(arr, (2, 0, 1))             # CHW
        arr = np.expand_dims(arr, axis=0)              # NCHW: (1, 3, 224, 224)
        
        # Normalisasi ImageNet
        arr = (arr - self.mean) / self.std
        return arr.astype(np.float32)

    def predict(self, image_bytes: bytes, threshold: float | None = None) -> dict:
        start_time = time.time()
        active_threshold = self.confidence_threshold if threshold is None else threshold
        
        # Preprocessing
        input_tensor = self.preprocess(image_bytes)

        # Inference
        outputs = self.session.run(None, {self.input_name: input_tensor})[0] # shape (1, 8)
        logits = outputs[0]

        # Softmax
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)

        # Ambil Top-1
        top_idx = int(np.argmax(probs))
        top_class = self.classes[top_idx] if top_idx < len(self.classes) else f"Class_{top_idx}"
        top_conf = float(probs[top_idx])

        # Ambil Top-3
        sorted_indices = np.argsort(probs)[::-1][:3]
        top3 = []
        for idx in sorted_indices:
            cls_name = self.classes[idx] if idx < len(self.classes) else f"Class_{idx}"
            top3.append({
                "class": cls_name,
                "confidence": round(float(probs[idx]) * 100, 2),
                "emoji": self.emoji_map.get(cls_name, "🍞")
            })

        duration_ms = round((time.time() - start_time) * 1000, 2)
        top_conf_pct = round(top_conf * 100, 2)
        is_recognized = top_conf_pct >= active_threshold

        return {
            "is_recognized": is_recognized,
            "status": "recognized" if is_recognized else "unclassified",
            "threshold": active_threshold,
            "message": (
                None
                if is_recognized
                else "Tidak terklasifikasi sebagai salah satu dari 8 jenis roti yang dikenali."
            ),
            "prediction": {
                "class": top_class,
                "confidence": top_conf_pct,
                "emoji": self.emoji_map.get(top_class, "🍞")
            },
            "top3": top3,
            "inference_time_ms": duration_ms
        }

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
        if len(boxes) == 0:
            return []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            union = areas[i] + areas[order[1:]] - inter
            iou = np.where(union > 0, inter / union, 0.0)
            order = order[1:][iou <= iou_thr]
        return keep

    def _run_yolo_single(self, pil_img: Image.Image, offset_x: int = 0, offset_y: int = 0, full_w: int | None = None, full_h: int | None = None, conf_thr: float | None = None) -> list[dict]:
        if self.detector_session is None:
            raise FileNotFoundError(
                "Model Object Detection (rebakery_detector.onnx) belum tersedia di backend/models/."
            )
        W, H = pil_img.size
        fw = full_w or W
        fh = full_h or H
        scale = min(self.det_size / W, self.det_size / H)
        nw, nh = round(W * scale), round(H * scale)
        dw, dh = (self.det_size - nw) / 2.0, (self.det_size - nh) / 2.0

        resized = pil_img.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.det_size, self.det_size), (114, 114, 114))
        canvas.paste(resized, (int(round(dw)), int(round(dh))))

        arr = np.transpose(np.array(canvas, dtype=np.float32) / 255.0, (2, 0, 1))[None, ...]
        raw = self.detector_session.run(None, {self.detector_input_name: arr})[0]
        preds = raw[0].T
        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

        active_conf = conf_thr if conf_thr is not None else self.det_conf
        mask = confs >= active_conf
        if not np.any(mask):
            return []

        cx, cy, bw, bh = cx[mask], cy[mask], bw[mask], bh[mask]
        cls_ids, confs = cls_ids[mask], confs[mask]

        x1 = np.clip((cx - bw / 2 - dw) / scale, 0, W) + offset_x
        y1 = np.clip((cy - bh / 2 - dh) / scale, 0, H) + offset_y
        x2 = np.clip((cx + bw / 2 - dw) / scale, 0, W) + offset_x
        y2 = np.clip((cy + bh / 2 - dh) / scale, 0, H) + offset_y
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        keep = self._nms(boxes, confs, self.det_iou)
        dets = []
        for idx in keep:
            bx1, by1, bx2, by2 = boxes[idx]
            if (bx2 - bx1) < 4 or (by2 - by1) < 4:
                continue
            cid = int(cls_ids[idx])
            dets.append({
                "box_px": [int(bx1), int(by1), int(bx2), int(by2)],
                "box": [round(float(bx1 / fw), 4), round(float(by1 / fh), 4), round(float(bx2 / fw), 4), round(float(by2 / fh), 4)],
                "cls_id": cid,
                "label": self.classes[cid] if cid < len(self.classes) else f"Class_{cid}",
                "conf": float(confs[idx]),
            })
        return dets

    def _filter_face_boxes(self, pil_img: Image.Image, dets: list[dict]) -> list[dict]:
        if not dets or self.face_cascade is None:
            return dets
        try:
            import cv2
            W, H = pil_img.size
            scale = min(1.0, 320.0 / max(W, H))
            sw, sh = max(32, int(W * scale)), max(32, int(H * scale))
            gray = cv2.cvtColor(np.array(pil_img.resize((sw, sh), Image.Resampling.BILINEAR)), cv2.COLOR_RGB2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(24, 24))
            if len(faces) == 0:
                return dets
            face_boxes = [[fx / scale, fy / scale, (fx + fw) / scale, (fy + fh) / scale] for (fx, fy, fw, fh) in faces]
            kept = []
            for d in dets:
                bx1, by1, bx2, by2 = d["box_px"]
                bcx, bcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
                is_face = False
                for fx1, fy1, fx2, fy2 in face_boxes:
                    if fx1 <= bcx <= fx2 and fy1 <= bcy <= fy2:
                        is_face = True
                        break
                    ix1, iy1 = max(bx1, fx1), max(by1, fy1)
                    ix2, iy2 = min(bx2, fx2), min(by2, fy2)
                    if ix2 > ix1 and iy2 > iy1:
                        inter = (ix2 - ix1) * (iy2 - iy1)
                        f_area = max(1.0, (fx2 - fx1) * (fy2 - fy1))
                        if inter / f_area > 0.35:
                            is_face = True
                            break
                if not is_face:
                    kept.append(d)
            return kept
        except Exception:
            return dets

    def _run_yolo(self, pil_img: Image.Image, conf_thr: float | None = None) -> list[dict]:
        dets = self._run_yolo_single(pil_img, conf_thr=conf_thr)
        if len(dets) == 0:
            # QA/QC Multi-scale center-zoom pass when full-frame misses small/centered pastries
            W, H = pil_img.size
            x1, y1, x2, y2 = int(W * 0.12), int(H * 0.12), int(W * 0.88), int(H * 0.88)
            if (x2 - x1) >= 32 and (y2 - y1) >= 32:
                dets = self._run_yolo_single(pil_img.crop((x1, y1, x2, y2)), x1, y1, W, H, conf_thr=conf_thr)
        return self._filter_face_boxes(pil_img, dets)

    def _classify_crop(self, pil_img: Image.Image, box_px: list[int], pad: float = 0.10) -> np.ndarray:
        W, H = pil_img.size
        x1, y1, x2, y2 = box_px
        pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
        cx1, cy1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
        cx2, cy2 = min(W, int(x2 + pw)), min(H, int(y2 + ph))
        crop = pil_img.crop((cx1, cy1, cx2, cy2)).resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        # TTA: original + horizontal flip
        probs_sum = np.zeros(len(self.classes), dtype=np.float32)
        for variant in (crop, ImageOps.mirror(crop)):
            arr = np.transpose(np.array(variant, dtype=np.float32) / 255.0, (2, 0, 1))[None, ...]
            arr = (arr - self.mean) / self.std
            logits = self.session.run(None, {self.input_name: arr.astype(np.float32)})[0][0]
            exp_l = np.exp(logits - np.max(logits))
            probs_sum += exp_l / np.sum(exp_l)
        return probs_sum / 2.0

    def predict_by_mode(self, image_bytes: bytes, mode: str = "classification", threshold: float | None = None, det_conf_override: float | None = None) -> dict:
        mode = (mode or "classification").lower()
        if mode == "classification":
            res = self.predict(image_bytes, threshold=threshold)
            res["mode"] = "classification"
            res["detections"] = []
            res["counts"] = {}
            return res

        start_time = time.perf_counter()
        pil_img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
        dets = self._run_yolo(pil_img, conf_thr=det_conf_override)

        # Smart Fusion Fallback: jika YOLO 0 box, fallback ke ConvNeXt full-image
        if mode == "fusion" and len(dets) == 0:
            res = self.predict(image_bytes, threshold=threshold)
            res["mode"] = "fusion"
            res["is_multi_class"] = False
            res["show_classification"] = True
            res["detections"] = []
            res["counts"] = {}
            if res["is_recognized"]:
                res["message"] = "Objek tidak terkotak YOLO — menggunakan klasifikasi penuh ConvNeXt."
            return res

        final_dets = []
        counts: dict[str, int] = {}
        n_cls = len(self.classes)

        for d in dets:
            label = d["label"]
            conf = d["conf"]
            disagree = False

            if mode == "fusion":
                clf_probs = self._classify_crop(pil_img, d["box_px"])
                y_vec = np.full(n_cls, (1.0 - conf) / max(1, n_cls - 1), dtype=np.float32)
                if d["cls_id"] < n_cls:
                    y_vec[d["cls_id"]] = conf
                fused = self.fusion_w_yolo * y_vec + (1.0 - self.fusion_w_yolo) * clf_probs
                f_id = int(np.argmax(fused))
                label = self.classes[f_id] if f_id < n_cls else label
                conf = float(fused[f_id])
                disagree = (f_id != d["cls_id"])

            counts[label] = counts.get(label, 0) + 1
            final_dets.append({
                "box": d["box"],
                "label": label,
                "confidence": round(conf * 100.0, 2),
                "emoji": self.emoji_map.get(label, "🍞"),
                "disagree": disagree,
            })

        duration_ms = round((time.perf_counter() - start_time) * 1000, 1)
        is_recognized = len(final_dets) > 0
        is_multi_class = len(counts) > 1
        show_classification = is_recognized and (mode != "fusion" or not is_multi_class)
        top_det = max(final_dets, key=lambda x: x["confidence"]) if is_recognized else None

        msg = None
        if not is_recognized:
            msg = "Tidak ada roti terdeteksi. Coba dekatkan kamera atau ubah sudut."
        elif mode == "fusion" and is_multi_class:
            msg = "Terdeteksi beberapa jenis roti berbeda — menampilkan hasil deteksi per objek."

        return {
            "mode": mode,
            "is_recognized": is_recognized,
            "is_multi_class": is_multi_class,
            "show_classification": show_classification,
            "status": "recognized" if is_recognized else "unclassified",
            "message": msg,
            "prediction": {
                "class": top_det["label"] if top_det else "Unknown",
                "confidence": top_det["confidence"] if top_det else 0.0,
                "emoji": top_det["emoji"] if top_det else "🍞",
            },
            "detections": final_dets,
            "counts": counts,
            "top3": [],
            "inference_time_ms": duration_ms,
        }
