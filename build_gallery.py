import cv2
import torch
import numpy as np
import os
from collections import defaultdict
from ultralytics import YOLO
from gait_model import GaitEmbeddingNet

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


def build_voxels_from_video(video_path, model, detector, seq_len=25, stride=5, H=128, W=64, num_bins=25):
    """
    Извлекает несколько вокселей (окон) из одного видео с шагом stride.
    Возвращает список эмбеддингов.
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    boxes = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = detector(frame, classes=[0], verbose=False)
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            best_idx = results[0].boxes.conf.argmax().item()
            box = results[0].boxes.xyxy[best_idx].cpu().numpy().astype(int)
            frames.append(frame)
            boxes.append(box)
        else:
            frames.append(None)
            boxes.append(None)
    cap.release()

    # Удаляем кадры без детекций
    valid_indices = [i for i, f in enumerate(frames) if f is not None]
    if len(valid_indices) < seq_len:
        print(f"⚠️ Пропущено {video_path}: недостаточно кадров с человеком")
        return []

    embs = []
    device = next(model.parameters()).device

    # Скользящее окно
    for start in range(0, len(valid_indices) - seq_len + 1, stride):
        idxs = valid_indices[start:start+seq_len]
        if len(idxs) < seq_len:
            break
        window_frames = [frames[i] for i in idxs]
        window_boxes = [boxes[i] for i in idxs]

        voxel = np.zeros((2, num_bins, H, W), dtype=np.float32)
        gen = DenseEventGenerator()
        for t, (frame, bbox) in enumerate(zip(window_frames, window_boxes)):
            x1, y1, x2, y2 = bbox
            person = frame[max(0, y1):y2, max(0, x1):x2]
            if person.size == 0:
                continue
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
        voxel_t = torch.from_numpy(voxel).float().unsqueeze(0).to(device)
        with torch.no_grad():
            emb = model(voxel_t).cpu().numpy()[0]
        embs.append(emb)

    print(f"Извлечено {len(embs)} окон из {video_path}")
    return embs


def build_gallery(data_root, model_path, output='real_gallery.npz', seq_len=25, stride=10):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = GaitEmbeddingNet(embedding_dim=128).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    detector = YOLO('yolov8n.pt')

    gallery_embs = []
    gallery_names = []

    for person_name in os.listdir(data_root):
        person_dir = os.path.join(data_root, person_name)
        if not os.path.isdir(person_dir):
            continue
        all_embs = []
        for video_file in os.listdir(person_dir):
            if not video_file.endswith(('.mp4', '.avi', '.mov')):
                continue
            video_path = os.path.join(person_dir, video_file)
            embs = build_voxels_from_video(video_path, model, detector, seq_len=seq_len, stride=stride)
            all_embs.extend(embs)
            print(f"✅ Обработан {video_file} для {person_name} – {len(embs)} окон")
        if all_embs:
            avg_emb = np.mean(all_embs, axis=0)
            gallery_embs.append(avg_emb)
            gallery_names.append(person_name)
            print(f"📌 Добавлен {person_name} (усреднено по {len(all_embs)} окнам)")
        else:
            print(f"❌ Пропущен {person_name}: ни одного окна")

    if gallery_embs:
        np.savez(output, embeddings=np.array(gallery_embs), names=np.array(gallery_names))
        print(f"Галерея сохранена в {output}, всего {len(gallery_names)} человек")
    else:
        print("Галерея пуста. Проверьте видеофайлы.")


if __name__ == "__main__":
    import sys
    model_path = sys.argv[1] if len(sys.argv) > 1 else 'gait_model_best_v2.pth'
    data_root = sys.argv[2] if len(sys.argv) > 2 else 'data/real_videos'
    build_gallery(data_root, model_path)