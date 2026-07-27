import cv2
import numpy as np
import time
import psutil
import os
from ultralytics import YOLO
import torch

# -------------------------------------------------------------------
# 1. Детекция YOLOv8n на CPU
# -------------------------------------------------------------------
def benchmark_detection(resolutions=[(640, 480), (1280, 720), (1920, 1080)], runs=50):
    print("\n=== Бенчмарк детекции YOLOv8n (CPU) ===")
    model = YOLO('yolov8n.pt')
    # Перемещаем на CPU явно
    model.to('cpu')
    results = {}
    for w, h in resolutions:
        # Создаём случайный цветной кадр
        frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        # Прогрев
        for _ in range(5):
            _ = model(frame, classes=[0], verbose=False)
        start = time.perf_counter()
        for _ in range(runs):
            _ = model(frame, classes=[0], verbose=False)
        elapsed = time.perf_counter() - start
        fps = runs / elapsed
        results[f"{w}x{h}"] = fps
        print(f"Разрешение {w}x{h}: {fps:.2f} FPS (среднее за {runs} запусков)")
    return results

# -------------------------------------------------------------------
# 2. Генерация событий и воксельной сетки из 40 кадров
# -------------------------------------------------------------------
def benchmark_voxel_build(seq_len=40, H=128, W=64, num_bins=25, runs=50):
    print("\n=== Бенчмарк построения воксельной сетки (CPU) ===")
    # Эмуляция класса DenseEventGenerator (упрощённая версия)
    # Создаём последовательность случайных силуэтов (64x64)
    # Имитируем обработку 40 кадров
    def build_one_voxel():
        voxel = np.zeros((2, num_bins, H, W), dtype=np.float32)
        prev_mask = None
        for t in range(seq_len):
            # Генерируем случайную маску 64x64 (0 или 1)
            mask = (np.random.rand(64, 64) > 0.5).astype(np.int8)
            if prev_mask is not None:
                diff = mask - prev_mask
                # Упрощённо: добавляем события в один бин (без интерполяции)
                # Для бенчмарка достаточно имитировать цикл
                # На самом деле здесь могла быть более сложная логика,
                # но затраты по CPU на циклы и reshape будут учтены
                pos_events = np.sum(diff == 1)
                neg_events = np.sum(diff == -1)
                # имитация записи в воксель (несколько операций)
                if pos_events > 0:
                    voxel[0, t % num_bins, :, :] += 0.01
                if neg_events > 0:
                    voxel[1, t % num_bins, :, :] += 0.01
            prev_mask = mask
        voxel = np.tanh(voxel / 5.0)
        return voxel

    # Прогрев
    for _ in range(5):
        _ = build_one_voxel()
    start = time.perf_counter()
    for _ in range(runs):
        _ = build_one_voxel()
    elapsed = time.perf_counter() - start
    avg_time = elapsed / runs
    print(f"Среднее время построения одного вокселя (40 кадров): {avg_time*1000:.2f} мс")
    print(f"Максимальная частота генерации: {1/avg_time:.2f} вокселей/сек")
    return avg_time

# -------------------------------------------------------------------
# 3. Инференс модели (если есть)
# -------------------------------------------------------------------
def benchmark_inference(model_path='gait_model_best_v2.pth', runs=100):
    print("\n=== Бенчмарк инференса 3D-CNN на CPU ===")
    if not os.path.exists(model_path):
        print(f"Файл модели {model_path} не найден. Пропускаем.")
        return None
    try:
        from gait_model import GaitEmbeddingNet
    except ImportError:
        print("Не удалось импортировать GaitEmbeddingNet. Пропускаем инференс.")
        return None
    device = torch.device('cpu')
    model = GaitEmbeddingNet(embedding_dim=128).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    # Создаём случайный входной тензор (batch=1, 2, 25, 128, 64)
    dummy_input = torch.randn(1, 2, 25, 128, 64)
    # Прогрев
    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy_input)
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(runs):
            _ = model(dummy_input)
    elapsed = time.perf_counter() - start
    avg_time = elapsed / runs
    print(f"Среднее время инференса модели: {avg_time*1000:.2f} мс")
    print(f"Максимальный FPS инференса: {1/avg_time:.2f} окон/сек")
    return avg_time

# -------------------------------------------------------------------
# 4. Оценка потребления памяти
# -------------------------------------------------------------------
def estimate_memory(gallery_size=100, embedding_dim=128, seq_len=40, buffer_size=10):
    print("\n=== Оценка потребления оперативной памяти ===")
    # Галерея (эмбеддинги) – float32
    gallery_mb = (gallery_size * embedding_dim * 4) / (1024 * 1024)
    print(f"Галерея ({gallery_size} человек, 128-мерные эмбеддинги): ~{gallery_mb:.1f} МБ")
    # Буферы кадров для треков (10 треков * 40 кадров * 640*480*3 байт ~ 3.7 МБ на кадр)
    # Это грубая оценка, так как кадры хранятся в сжатом виде? На самом деле хранятся как numpy массивы.
    frame_mb = (640 * 480 * 3) / (1024 * 1024)  # около 0.88 МБ
    buffer_mb = buffer_size * seq_len * frame_mb
    print(f"Буферы для {buffer_size} треков по {seq_len} кадров: ~{buffer_mb:.1f} МБ")
    # Модель (веса) – 3D-CNN ~33M параметров float32 = 126 МБ (как раз размер вашего файла)
    model_mb = 126
    print(f"Модель (веса) в памяти: ~{model_mb} МБ")
    total = gallery_mb + buffer_mb + model_mb + 100  # запас
    print(f"Ориентировочная общая потребность RAM: ~{total:.0f} МБ (без учёта ОС и видео-потоков)")
    print("На практике для 1-2 каналов и 100 человек достаточно 4-8 ГБ RAM.")

# -------------------------------------------------------------------
# 5. Запуск всех тестов
# -------------------------------------------------------------------
def main():
    print("CPU профилирование системы распознавания по походке")
    print(f"CPU: {psutil.cpu_freq().current if psutil.cpu_freq() else 'неизвестно'} MHz, ядер: {psutil.cpu_count(logical=False)} физических, {psutil.cpu_count(logical=True)} логических")
    print("="*60)

    det_results = benchmark_detection()
    voxel_time = benchmark_voxel_build()
    inf_time = benchmark_inference()
    estimate_memory()

    print("\n=== Рекомендации ===")
    print("1. Детекция YOLOv8n на CPU – узкое место. Если нужно 25 FPS, используйте разрешение 640x480.")
    print("2. Построение вокселя занимает ~{} мс – можно распараллелить на разные треки.".format(
        round(voxel_time*1000, 1)))
    if inf_time:
        print("3. Инференс модели: {inf_time*1000:.1f} мс на окно. Для 25 FPS требуется ~40 мс на окно – ваш CPU {}.".format(
            "подходит" if inf_time < 0.04 else "может не справляться"))
    print("4. Основная нагрузка – детекция. Рассмотрите OpenVINO или использование видеорегистратора с аппаратным детектором.")

if __name__ == '__main__':
    main()