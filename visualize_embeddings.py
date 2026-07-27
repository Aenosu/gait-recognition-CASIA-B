import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import os

def load_gallery(gallery_path='real_gallery.npz'):
    """Загружает только усреднённые эмбеддинги галереи (центроиды)."""
    if not os.path.exists(gallery_path):
        print(f"Файл {gallery_path} не найден.")
        return None, None
    data = np.load(gallery_path)
    return data['embeddings'], data['names']

def load_all_windows(cache_dir='cache_voxels'):
    """Загружает все окна (эмбеддинги) из кэша, если он есть."""
    # Примечание: этот код предполагает, что вы использовали кэширование в fine_tune.py
    # Если кэша нет, нужно заново извлечь окна (см. build_gallery)
    windows = []
    labels = []
    if not os.path.exists(cache_dir):
        print(f"Кэш {cache_dir} не найден. Используйте скрипт build_gallery с кэшированием.")
        return None, None
    for cache_file in os.listdir(cache_dir):
        if cache_file.endswith('.npy'):
            # Имя файла содержит название видео и параметры, метку человека нужно извлечь из пути
            # Здесь упрощённо – предполагаем, что метка будет передана отдельно
            pass
    return None, None

def visualize(gallery_embs, gallery_names, test_emb=None, test_label=None, method='pca'):
    """
    gallery_embs: массив (N, 128) – центроиды галереи
    gallery_names: список имён
    test_emb: (128,) – тестовый эмбеддинг
    test_label: строка – истинная метка тестового
    method: 'pca' или 'tsne'
    """
    # Объединяем галерею и тестовый эмбеддинг (если есть)
    if test_emb is not None:
        all_embs = np.vstack([gallery_embs, test_emb])
    else:
        all_embs = gallery_embs

    # Уменьшаем размерность до 2D
    if method == 'pca':
        reducer = PCA(n_components=2, random_state=42)
    else:
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(all_embs)-1))
    
    coords = reducer.fit_transform(all_embs)

    # Разделяем обратно
    gallery_coords = coords[:len(gallery_embs)]
    test_coord = coords[len(gallery_embs):] if test_emb is not None else None

    # Рисуем
    plt.figure(figsize=(12, 8))
    
    # Рисуем галерею
    unique_names = list(set(gallery_names))
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_names)))
    for i, name in enumerate(unique_names):
        idx = [j for j, n in enumerate(gallery_names) if n == name]
        plt.scatter(gallery_coords[idx, 0], gallery_coords[idx, 1],
                    c=[colors[i]], label=name, s=100, alpha=0.7, edgecolors='k')

    # Рисуем тестовый эмбеддинг
    if test_coord is not None:
        plt.scatter(test_coord[0, 0], test_coord[0, 1],
                    c='red', marker='*', s=300, label=f'Test ({test_label})', edgecolors='k')

    plt.title(f'Распределение эмбеддингов галереи ({method.upper()})')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('embeddings_visualization.png', dpi=150)
    plt.show()
    print(f"График сохранён в embeddings_visualization.png")

if __name__ == "__main__":
    # 1. Загружаем галерею
    embs, names = load_gallery('real_gallery.npz')
    if embs is None:
        print("Не удалось загрузить галерею.")
        exit()
    print(f"Загружено {len(embs)} центроидов галереи.")

    # 2. Опционально: добавляем тестовый эмбеддинг (замените на реальный)
    test_emb = None  # np.load('test_embedding.npy') 
    test_label = None

    # 3. Визуализируем
    visualize(embs, names, test_emb, test_label, method='pca')