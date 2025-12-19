import numpy as np
from collections import deque
import cv2
AVG_WINDOW = 3
MIN_WIDTH_CHANGE = 2

class TTCEstimator:
    def __init__(self):
        self.length_history = deque(maxlen=AVG_WINDOW)
        self.time_history = deque(maxlen=AVG_WINDOW)
        self.div_history = deque(maxlen=AVG_WINDOW)

    def update(self, bbox: tuple, timestamp: float, divergence: float = None):
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        #length = max(width, height)
        length = width
        self.length_history.append(length)
        self.time_history.append(timestamp)
        if divergence is not None:
            self.div_history.append(divergence)


    def compute_ttc(self):
        if len(self.length_history) < 2:
            return float('inf')
        lengths = np.array(self.length_history)
        times = np.array(self.time_history)
        dl = lengths[-1] - lengths[0]
        dt = times[-1] - times[0]
        if abs(dl) < MIN_WIDTH_CHANGE or dt <= 0:
            return float('inf')
        dl_dt = dl / dt
        l_curr = lengths[-1]
        print(l_curr,dl_dt)
        return l_curr / dl_dt  # 用长边/长边变化率

    def compute_fused_ttc(self):
        ttc_length = self.compute_ttc()
        if len(self.div_history) < 3:
            ttc_div = float('inf')
        else:
            avg_div = np.mean(self.div_history)
            ttc_div = 2.0 / avg_div if avg_div > 0.1 else float('inf')
        if ttc_length < 2:
            return ttc_length
        else:
            return min(ttc_length, ttc_div)

def compute_flow_divergence(flow_x: np.ndarray, flow_y: np.ndarray, bbox: tuple, img_shape: tuple) -> float:
    mask = np.zeros(img_shape, dtype=np.uint8)
    x1, y1, x2, y2 = [int(v) for v in bbox]
    mask[y1:y2, x1:x2] = 1
    grad_x = cv2.Sobel(flow_x, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(flow_y, cv2.CV_64F, 0, 1, ksize=3)
    divergence = grad_x + grad_y
    masked_div = divergence[mask > 0]
    if len(masked_div) == 0:
        return 0.0
    return np.mean(masked_div)