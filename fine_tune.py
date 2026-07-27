import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import random
from collections import defaultdict
from ultralytics import YOLO
from gait_model import GaitEmbeddingNet

# ---------- 1. Генератор событий (тот же, что и везде) ----------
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


# ---------- 2. Датасет для дообучения ----------
class RealGaitDataset(Dataset):
    def __init__(self, data_root, detector, seq_len=25, num_windows=3, window_stride=10,
                 H=128, W=64, num_bins=25):
        self.samples = []  # (video_path, label)
        self.seq_len = seq_len
        self.num_windows = num_windows
        self.window_stride = window_stride
        self.H = H
        self.W = W
        self.num_bins = num_bins
        self.detector = detector

        # Собираем все видео и назначаем метки классов
        self.class_names = sorted([d for d in os.listdir(data_root)
                                   if os.path.isdir(os.path.join(data_root, d))])
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}

        for person in self.class_names:
            person_dir = os.path.join(data_root, person)
            for video_file in os.listdir(person_dir):
                if video_file.endswith(('.mp4', '.avi', '.mov')):
                    video_path = os.path.join(person_dir, video_file)
                    self.samples.append((video_path, person))

        print(f"Найдено {len(self.samples)} видео для {len(self.class_names)} классов")

    def __len__(self):
        return len(self.samples)

    def _extract_windows(self, video_path):
        cap = cv2.VideoCapture(video_path)
        frames, boxes = [], []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            results = self.detector(frame, classes=[0], verbose=False)
            if results[0].boxes is not None and len(results[0].boxes) > 0:
                best_idx = results[0].boxes.conf.argmax().item()
                box = results[0].boxes.xyxy[best_idx].cpu().numpy().astype(int)
                frames.append(frame)
                boxes.append(box)
            else:
                frames.append(None)
                boxes.append(None)
        cap.release()

        valid_idx = [i for i, f in enumerate(frames) if f is not None]
        if len(valid_idx) < self.seq_len:
            return []

        windows = []
        for start in range(0, len(valid_idx) - self.seq_len + 1, self.window_stride):
            idxs = valid_idx[start:start+self.seq_len]
            if len(idxs) < self.seq_len:
                break
            win_frames = [frames[i] for i in idxs]
            win_boxes = [boxes[i] for i in idxs]
            windows.append((win_frames, win_boxes))
            if self.num_windows and len(windows) >= self.num_windows:
                break
        return windows

    def _window_to_voxel(self, win_frames, win_boxes):
        voxel = np.zeros((2, self.num_bins, self.H, self.W), dtype=np.float32)
        gen = DenseEventGenerator()
        for t, (frame, bbox) in enumerate(zip(win_frames, win_boxes)):
            x1, y1, x2, y2 = bbox
            person = frame[max(0, y1):y2, max(0, x1):x2]
            if person.size == 0:
                continue
            person_resized = cv2.resize(person, (64, 64))
            events = gen.process_frame(person_resized)
            bin_idx = min(t, self.num_bins - 1)
            for x, y, ts, p in events:
                nx = int(x * self.W / 64)
                ny = int(y * self.H / 64)
                if 0 <= nx < self.W and 0 <= ny < self.H:
                    ch = 0 if p == 1 else 1
                    voxel[ch, bin_idx, ny, nx] += 1
        voxel = np.tanh(voxel / 5.0)
        return torch.from_numpy(voxel).float()

    def __getitem__(self, idx):
        video_path, person = self.samples[idx]
        label = self.class_to_idx[person]
        windows = self._extract_windows(video_path)
        if not windows:
            # если окон нет, возвращаем случайное окно из другого видео (заглушка)
            return self.__getitem__(random.randint(0, len(self)-1))
        win_frames, win_boxes = random.choice(windows)
        voxel = self._window_to_voxel(win_frames, win_boxes)
        return voxel, label


# ---------- 3. Triplet Loss с Batch Hard ----------
from pytorch_metric_learning import losses, miners

def train_finetune(data_root, base_model_path, output_model_path,
                   epochs=20, batch_size=16, lr=1e-4, margin=0.2):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используется устройство: {device}")

    # Загружаем предобученную модель
    model = GaitEmbeddingNet(embedding_dim=128).to(device)
    model.load_state_dict(torch.load(base_model_path, map_location=device))
    print(f"Базовая модель загружена из {base_model_path}")

    # Замораживаем все слои, кроме последних двух (или размораживаем всё — на ваш выбор)
    # Здесь мы размораживаем только последний полносвязный слой
    for param in model.parameters():
        param.requires_grad = False
    for param in model.embedding.parameters():
        param.requires_grad = True
    # Опционально: разморозить backbone.fc или другие верхние слои
    # for param in model.backbone.fc.parameters():
    #     param.requires_grad = True

    # Детектор
    detector = YOLO('yolov8n.pt')

    # Датасет
    dataset = RealGaitDataset(data_root, detector, seq_len=25, num_windows=3, window_stride=10)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    loss_func = losses.TripletMarginLoss(margin=margin)
    miner = miners.BatchHardMiner()

    model.train()
    best_loss = float('inf')

    for epoch in range(epochs):
        epoch_loss = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for data, labels in pbar:
            data, labels = data.to(device), labels.to(device)
            embeddings = model(data)

            hard_pairs = miner(embeddings, labels)
            loss = loss_func(embeddings, labels, hard_pairs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1}, Average Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), output_model_path)
            print(f"Сохранена лучшая модель в {output_model_path}")

    print(f"Дообучение завершено. Модель сохранена в {output_model_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='data/real_videos')
    parser.add_argument('--base_model', type=str, default='gait_model_best_v2.pth')
    parser.add_argument('--output_model', type=str, default='gait_model_finetuned.pth')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=16)
    args = parser.parse_args()

    train_finetune(
        data_root=args.data_root,
        base_model_path=args.base_model,
        output_model_path=args.output_model,
        epochs=args.epochs,
        batch_size=args.batch_size
    )