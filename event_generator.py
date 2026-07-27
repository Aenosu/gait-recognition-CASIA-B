import cv2
import numpy as np
from typing import List, Tuple

class VirtualDVSGenerator:
    """
    Реализует преобразование стандартного видео в разреженный
    событийный поток (аналог DVS) согласно Главе 2.1 ВКР.
    """
    def __init__(self, threshold: float = 0.15, decay: float = 0.8):
        self.threshold = threshold
        self.decay = decay
        self.prev_gray = None
        self.ref_frame = None
        self.time = 0

    def process_frame(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Возвращает список событий: (x, y, timestamp, polarity)
        polarity = +1 (яркость увеличилась) или -1 (уменьшилась)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        events = []
        if self.prev_gray is not None:
            # 1. Вычисление оптического потока Фарнебака
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            
            # 2. Адаптивный порог для отсечения шума сжатия H.264
            mask = mag > self.threshold
            ys, xs = np.where(mask)
            
            for y, x in zip(ys, xs):
                # 3. Полярность на основе изменения интенсивности
                diff = float(gray[y, x]) - float(self.prev_gray[y, x])
                polarity = 1 if diff > 0 else -1
                events.append((x, y, self.time, polarity))
        
        self.prev_gray = gray
        self.time += 1
        return events

    def build_voxel_grid(self, event_buffer: List, num_bins: int = 10, H: int = 128, W: int = 64):
        """
        Формирует входной тензор (2, B, H, W) для 3D-CNN.
        event_buffer: список событий за L кадров.
        """
        # Нормализация координат под размер входа сети
        voxel = np.zeros((2, num_bins, H, W), dtype=np.float32)
        
        # Простейшая реализация: распределяем события по временным бинам
        if not event_buffer:
            return voxel
            
        timestamps = [e[2] for e in event_buffer]
        t_min, t_max = min(timestamps), max(timestamps)
        if t_max == t_min:
            return voxel
            
        for x, y, t, p in event_buffer:
            # Линейная интерполяция времени в индекс бина
            bin_idx = int((t - t_min) / (t_max - t_min) * (num_bins - 1))
            # Масштабирование координат (предполагаем, что x,y уже приведены к размеру)
            nx = int(x * W / frame_width_orig)  # нужно передать orig размеры
            ny = int(y * H / frame_height_orig)
            if 0 <= nx < W and 0 <= ny < H:
                ch = 0 if p == 1 else 1
                voxel[ch, bin_idx, ny, nx] += 1
                
        # Нормировка (как в работе)
        voxel = np.tanh(voxel / 5.0)
        return voxel