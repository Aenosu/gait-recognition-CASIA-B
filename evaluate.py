import torch
import numpy as np
from tqdm import tqdm
from gait_model import GaitEmbeddingNet
from train_gait_model import GaitDataset, prepare_data_lists
from torch.utils.data import DataLoader

def evaluate_saved_model(model_path, root_dir='CASIA-B', batch_size=8):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    if not os.path.exists('train_list.txt') or not os.path.exists('test_list.txt'):
        prepare_data_lists(root_dir)

    train_dataset = GaitDataset(root_dir, 'train_list.txt', seq_len=25, num_windows=1)
    test_dataset = GaitDataset(root_dir, 'test_list.txt', seq_len=25, num_windows=1)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = GaitEmbeddingNet(embedding_dim=128).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Галерея: по одному примеру на класс из тренировочной выборки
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
        for data, labels in tqdm(test_loader, desc="Testing"):
            data = data.to(device)
            embs = model(data).cpu().numpy()
            for emb, true_lbl in zip(embs, labels.numpy()):
                dists = np.sum((gallery_embs - emb) ** 2, axis=1)
                pred_lbl = gallery_labels[np.argmin(dists)]
                if pred_lbl == true_lbl:
                    correct += 1
                total += 1

    acc = correct / total * 100 if total else 0.0
    print(f"Rank‑1 Accuracy: {acc:.2f}%")
    return acc

if __name__ == "__main__":
    import sys
    import os
    model_path = sys.argv[1] if len(sys.argv) > 1 else 'gait_model_best_v2.pth'
    if not os.path.exists(model_path):
        print(f"Файл {model_path} не найден. Укажите путь к модели.")
        sys.exit(1)
    evaluate_saved_model(model_path)