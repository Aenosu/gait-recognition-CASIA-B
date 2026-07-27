import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Sampler
import numpy as np
from tqdm import tqdm
import random
from collections import defaultdict
from sklearn.model_selection import train_test_split
import time

from gait_model import GaitEmbeddingNet

# ---------- 0. Генератор событий для бинарных силуэтов ----------
class SilhouetteDVSGenerator:
    def __init__(self):
        self.prev_binary = None
        self.time = 0

    def process_frame(self, frame: np.ndarray):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 1, cv2.THRESH_BINARY)

        events = []
        if self.prev_binary is not None:
            diff = binary.astype(np.int8) - self.prev_binary.astype(np.int8)
            ys, xs = np.where(diff == 1)
            for y, x in zip(ys, xs):
                events.append((x, y, self.time, 1))
            ys, xs = np.where(diff == -1)
            for y, x in zip(ys, xs):
                events.append((x, y, self.time, -1))

        self.prev_binary = binary.copy()
        self.time += 1
        return events

# ---------- 1. Класс датасета ----------
class GaitDataset(Dataset):
    def __init__(self, root_dir, list_file, seq_len=25, num_windows=3, window_stride=10, augment=False):
        self.root_dir = root_dir
        self.seq_len = seq_len
        self.num_windows = num_windows
        self.window_stride = window_stride
        self.augment = augment
        self.dvs_gen = SilhouetteDVSGenerator()
        self.samples = []  # (path, label)

        with open(list_file, 'r') as f:
            for line in f:
                path, label = line.strip().split()
                full_path = os.path.join(root_dir, path)
                if os.path.exists(full_path):
                    img_files = sorted([f for f in os.listdir(full_path) if f.endswith('.png')])
                    total_frames = len(img_files)
                    if total_frames >= seq_len:
                        max_start = total_frames - seq_len
                        if num_windows > 1:
                            step = min(window_stride, max(1, max_start // (num_windows - 1)))
                        else:
                            step = 0
                        starts = [i * step for i in range(num_windows) if i * step <= max_start]
                        if not starts:
                            starts = [max_start]
                        for start in starts:
                            self.samples.append((path, int(label), start))
                    else:
                        self.samples.append((path, int(label), 0))

        self.labels = sorted(set([lbl for _, lbl, _ in self.samples]))
        self.label_to_idx = {lbl: i for i, lbl in enumerate(self.labels)}

    def __len__(self):
        return len(self.samples)

    def _load_sequence(self, seq_path, start_frame):
        frames = []
        img_files = sorted([f for f in os.listdir(seq_path) if f.endswith('.png')])
        total = len(img_files)
        if total >= self.seq_len:
            end = start_frame + self.seq_len
            if end > total:
                start_frame = total - self.seq_len
                end = total
            selected = img_files[start_frame:end]
        else:
            selected = (img_files * (self.seq_len // total + 1))[:self.seq_len]

        for img_file in selected:
            img_path = os.path.join(seq_path, img_file)
            frame = cv2.imread(img_path)
            if frame is not None:
                frames.append(frame)
        return frames

    def _build_voxel_grid(self, events_list, H=128, W=64, num_bins=10):
        voxel = np.zeros((2, num_bins, H, W), dtype=np.float32)
        for t, events in enumerate(events_list):
            if not events: continue
            bin_idx = min(int(t / len(events_list) * num_bins), num_bins - 1)
            for x, y, ts, p in events:
                nx = int(x * W / 64)   # исходные изображения 64x64
                ny = int(y * H / 64)
                if 0 <= nx < W and 0 <= ny < H:
                    ch = 0 if p == 1 else 1
                    voxel[ch, bin_idx, ny, nx] += 1
        voxel = np.tanh(voxel / 5.0)
        return voxel

    def _augment_voxel(self, voxel):
        if random.random() < 0.5:
            voxel = np.flip(voxel, axis=-1).copy()
        noise = np.random.randn(*voxel.shape) * 0.01
        voxel = voxel + noise
        return voxel

    def __getitem__(self, idx):
        seq_path, original_label, start = self.samples[idx]
        full_path = os.path.join(self.root_dir, seq_path)
        frames = self._load_sequence(full_path, start)
        events_list = [self.dvs_gen.process_frame(f) for f in frames]
        voxel = self._build_voxel_grid(events_list)

        # Отладочный вывод
        if np.sum(np.abs(voxel)) == 0:
            print(f"Warning: Empty voxel for {seq_path} (start={start})")

        if self.augment:
            voxel = self._augment_voxel(voxel)
        voxel = torch.from_numpy(voxel).float()
        label = self.label_to_idx[original_label]
        return voxel, label

# ---------- 2. Triplet Loss ----------
class TripletLoss(nn.Module):
    def __init__(self, margin=0.2):
        super().__init__()
        self.margin = margin
    def forward(self, anchor, positive, negative):
        pos_dist = torch.sum((anchor - positive) ** 2, dim=1)
        neg_dist = torch.sum((anchor - negative) ** 2, dim=1)
        loss = torch.clamp(pos_dist - neg_dist + self.margin, min=0.0)
        return loss.mean()

# ---------- 3. Сбалансированный семплер ----------
class BalancedBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, num_instances=6, num_batches_per_epoch=100):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_classes_per_batch = batch_size // num_instances
        self.num_batches = num_batches_per_epoch

        self.class_indices = defaultdict(list)
        for idx, (_, _, _) in enumerate(dataset.samples):
            lbl = dataset.label_to_idx[dataset.samples[idx][1]]
            self.class_indices[lbl].append(idx)

        self.classes = list(self.class_indices.keys())
        if len(self.classes) < self.num_classes_per_batch:
            raise ValueError(f"Число классов ({len(self.classes)}) меньше, чем нужно для батча ({self.num_classes_per_batch})")

    def __iter__(self):
        for _ in range(self.num_batches):
            selected_classes = random.sample(self.classes, self.num_classes_per_batch)
            batch = []
            for cls in selected_classes:
                indices = self.class_indices[cls]
                if len(indices) >= self.num_instances:
                    batch.extend(random.sample(indices, self.num_instances))
                else:
                    batch.extend(random.choices(indices, k=self.num_instances))
            random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.num_batches

# ---------- 4. Подготовка списков ----------
def prepare_data_lists(root_dir, test_size=0.3, random_state=42):
    subjects = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    train_subjects, test_subjects = train_test_split(subjects, test_size=test_size, random_state=random_state)

    def write_list(subj_list, filename):
        with open(filename, 'w') as f:
            for subj in sorted(subj_list):
                seq_path = os.path.join(subj, 'nm-01', '090')
                full_seq_path = os.path.join(root_dir, seq_path)
                if os.path.exists(full_seq_path):
                    f.write(f"{seq_path} {subj}\n")

    write_list(train_subjects, 'train_list.txt')
    write_list(test_subjects, 'test_list.txt')
    print(f"Созданы train_list.txt ({len(train_subjects)} субъектов) и test_list.txt ({len(test_subjects)} субъектов)")

# ---------- 5. Вычисление Rank‑1 Accuracy ----------
def compute_rank1_accuracy(model, train_loader, test_loader, device):
    model.eval()
    gallery_embs, gallery_labels = [], []
    seen = set()
    with torch.no_grad():
        for data, labels in train_loader:
            data = data.to(device)
            embs = model(data).cpu().numpy()
            for emb, lbl in zip(embs, labels.numpy()):
                if lbl not in seen:
                    gallery_embs.append(emb)
                    gallery_labels.append(lbl)
                    seen.add(lbl)
    gallery_embs = np.array(gallery_embs)
    gallery_labels = np.array(gallery_labels)

    correct = total = 0
    with torch.no_grad():
        for data, labels in tqdm(test_loader, desc="Evaluating"):
            data = data.to(device)
            embs = model(data).cpu().numpy()
            for emb, true_lbl in zip(embs, labels.numpy()):
                dists = np.sum((gallery_embs - emb) ** 2, axis=1)
                pred_lbl = gallery_labels[np.argmin(dists)]
                if pred_lbl == true_lbl:
                    correct += 1
                total += 1
    accuracy = correct / total * 100 if total > 0 else 0.0
    model.train()
    return accuracy

# ---------- 6. Основной цикл обучения ----------
def train_model():
    BATCH_SIZE = 18
    EPOCHS = 50
    LR = 0.001
    MARGIN = 0.2
    EMBEDDING_DIM = 128
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ROOT_DIR = 'CASIA-B'
    NUM_WINDOWS = 3
    WINDOW_STRIDE = 10
    NUM_BATCHES_PER_EPOCH = 100

    if not os.path.exists('train_list.txt') or not os.path.exists('test_list.txt'):
        prepare_data_lists(ROOT_DIR)

    train_dataset = GaitDataset(ROOT_DIR, 'train_list.txt', seq_len=25,
                                num_windows=NUM_WINDOWS, window_stride=WINDOW_STRIDE, augment=True)
    test_dataset = GaitDataset(ROOT_DIR, 'test_list.txt', seq_len=25,
                               num_windows=1, window_stride=0, augment=False)

    batch_sampler = BalancedBatchSampler(train_dataset, batch_size=BATCH_SIZE,
                                          num_instances=6, num_batches_per_epoch=NUM_BATCHES_PER_EPOCH)
    train_loader = DataLoader(train_dataset, batch_sampler=batch_sampler, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = GaitEmbeddingNet(embedding_dim=EMBEDDING_DIM).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = TripletLoss(margin=MARGIN)

    best_acc = 0.0
    print(f"Начинаю обучение на устройстве: {DEVICE}")
    print(f"Размер тренировочного датасета: {len(train_dataset)} примеров")
    print(f"Батчей за эпоху: {NUM_BATCHES_PER_EPOCH}")

    for epoch in range(EPOCHS):
        start_time = time.time()
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for data, labels in pbar:
            data = data.to(DEVICE)
            embeddings = model(data)

            labels_np = labels.numpy()
            triplets = []
            for lbl in np.unique(labels_np):
                idxs = np.where(labels_np == lbl)[0]
                if len(idxs) >= 2:
                    anchor_idx, pos_idx = idxs[:2]
                    neg_idxs = np.where(labels_np != lbl)[0]
                    if len(neg_idxs) > 0:
                        neg_idx = random.choice(neg_idxs)
                        triplets.append((anchor_idx, pos_idx, neg_idx))
            if triplets:
                anchor_idx, pos_idx, neg_idx = zip(*triplets)
                anchor_emb = embeddings[list(anchor_idx)]
                pos_emb = embeddings[list(pos_idx)]
                neg_emb = embeddings[list(neg_idx)]
                loss = criterion(anchor_emb, pos_emb, neg_emb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})

        avg_loss = epoch_loss / len(train_loader)
        elapsed = time.time() - start_time
        print(f"Epoch {epoch+1}, Average Loss: {avg_loss:.4f}, Time: {elapsed:.1f}s")

        if (epoch + 1) % 10 == 0:
            acc = compute_rank1_accuracy(model, train_loader, test_loader, DEVICE)
            print(f"Epoch {epoch+1}, Rank‑1 Accuracy на тесте: {acc:.2f}%")
            if acc > best_acc:
                best_acc = acc
                torch.save(model.state_dict(), 'gait_model_best.pth')
                print(f"Сохранена лучшая модель с точностью {acc:.2f}%")

    torch.save(model.state_dict(), 'gait_model_final.pth')
    print(f"Обучение завершено. Лучшая точность: {best_acc:.2f}%")

if __name__ == "__main__":
    train_model()