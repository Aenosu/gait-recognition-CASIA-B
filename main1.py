import cv2
import torch
import numpy as np
import argparse
import os
from collections import defaultdict
from loguru import logger
from ultralytics import YOLO
from boxmot import ByteTrack

class DenseEventGenerator:
    def __init__(self):
        self.prev_mask = None
        self.time = 0

    def process_frame(self, frame: np.ndarray):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 127, 1, cv2.THRESH_BINARY)

        events = []
        if self.prev_mask is not None:
            diff = mask.astype(np.int8) - self.prev_mask.astype(np.int8)
            ys, xs = np.where(diff == 1)
            for y, x in zip(ys, xs):
                events.append((x, y, self.time, 1))
            ys, xs = np.where(diff == -1)
            for y, x in zip(ys, xs):
                events.append((x, y, self.time, -1))

        self.prev_mask = mask.copy()
        self.time += 1
        return events

    def reset(self):
        self.prev_mask = None
        self.time = 0


from gait_model import GaitEmbeddingNet


class GaitRecognitionSystem:
    def __init__(self, source: str, camera_id: int = 1, display: bool = False):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Не удалось открыть источник: {source}")
        self.camera_id = camera_id
        self.display = display

        self.detector = YOLO('yolov8n.pt')
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30
        self.tracker = ByteTrack(
            track_thresh=0.9,
            track_buffer=30,
            match_thresh=0.3,
            frame_rate=fps
        )

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = GaitEmbeddingNet(embedding_dim=128).to(self.device)

        model_path = 'gait_model_best_v2.pth'
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            logger.info(f"Загружена модель из {model_path}")
        else:
            logger.warning(f"Модель {model_path} не найдена")
        self.model.eval()

        # Галерея реальных людей
        gallery_path = 'real_gallery.npz'
        if os.path.exists(gallery_path):
            data = np.load(gallery_path)
            self.gallery_embs = data['embeddings']
            self.gallery_names = list(data['names'])
            logger.info(f"Загружена галерея из {gallery_path} ({len(self.gallery_names)} человек)")
        else:
            self.gallery_embs = None
            self.gallery_names = None
            logger.warning("Галерея не найдена, распознавание невозможно")

        self.track_buffers = defaultdict(list)
        self.track_boxes = defaultdict(list)
        self.SEQ_LEN = 40
        self.track_labels = {}

    def _build_voxel_for_track(self, frames, boxes, H=128, W=64, num_bins=25):
        voxel = np.zeros((2, num_bins, H, W), dtype=np.float32)
        gen = DenseEventGenerator()
        for t, (frame, bbox) in enumerate(zip(frames, boxes)):
            x1, y1, x2, y2 = bbox
            # Вырезаем область человека
            person = frame[max(0, y1):y2, max(0, x1):x2]
            if person.size == 0:
                continue
            # Изменяем размер к 64x64 (как в CASIA-B)
            person_resized = cv2.resize(person, (64, 64))
            events = gen.process_frame(person_resized)
            bin_idx = min(t, num_bins - 1)
            for x, y, ts, p in events:
                nx = int(x * W / 64)
                ny = int(y * H / 64)
                if 0 <= nx < W and 0 <= ny < H:
                    ch = 0 if p == 1 else 1
                    voxel[ch, bin_idx, ny, nx] += 1
        voxel = np.tanh(voxel / 5.0)
        return voxel

    def _extract_embedding(self, voxel):
        with torch.no_grad():
            inp = torch.from_numpy(voxel).unsqueeze(0).to(self.device)
            return self.model(inp).cpu().numpy()[0]

    def _match_embedding(self, emb, threshold=0.8):
        if self.gallery_embs is None:
            return None
        distances = np.sum((self.gallery_embs - emb) ** 2, axis=1)
        min_idx = np.argmin(distances)
        if distances[min_idx] < threshold:
            return self.gallery_names[min_idx]
        return None

    def process_frame(self, frame):
        results = self.detector(frame, classes=[0], verbose=False)
        detections = []
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            for box, conf in zip(boxes, confs):
                x1, y1, x2, y2 = box
                detections.append([x1, y1, x2, y2, conf, 0])

        tracks = self.tracker.update(np.array(detections), frame)

        active_tracks = []
        for track in tracks:
            track_id = int(track[4])
            bbox = track[:4].astype(int)
            self.track_buffers[track_id].append(frame.copy())
            self.track_boxes[track_id].append(bbox)
            active_tracks.append(track_id)

            if len(self.track_buffers[track_id]) >= self.SEQ_LEN and track_id not in self.track_labels:
                frames_seq = self.track_buffers[track_id][-self.SEQ_LEN:]
                boxes_seq = self.track_boxes[track_id][-self.SEQ_LEN:]
                voxel = self._build_voxel_for_track(frames_seq, boxes_seq)
                emb = self._extract_embedding(voxel)
                name = self._match_embedding(emb)
                self.track_labels[track_id] = name if name else "Unknown"
                logger.info(f"[Camera {self.camera_id}] Track {track_id} -> {self.track_labels[track_id]}")

        for tid in list(self.track_buffers.keys()):
            if tid not in active_tracks:
                del self.track_buffers[tid]
                del self.track_boxes[tid]
                if tid in self.track_labels:
                    del self.track_labels[tid]

        return tracks

    def draw_results(self, frame, tracks):
        for track in tracks:
            x1, y1, x2, y2, track_id, *_ = track.astype(int)
            label = self.track_labels.get(track_id, f"ID {track_id}")
            color = (0, 255, 0) if label not in ["Unknown", f"ID {track_id}"] else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, str(label), (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return frame

    def run(self):
        logger.info(f"Запуск системы (камера {self.camera_id}). Нажмите 'q' для выхода.")
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            tracks = self.process_frame(frame)
            if self.display:
                frame = self.draw_results(frame, tracks)
                cv2.imshow(f"Camera {self.camera_id} - Gait Recognition", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        self.cap.release()
        if self.display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, default='test_video.mp4')
    parser.add_argument('--camera-id', type=int, default=1)
    parser.add_argument('--display', action='store_true')
    args = parser.parse_args()

    system = GaitRecognitionSystem(
        source=args.source,
        camera_id=args.camera_id,
        display=args.display
    )
    system.run()