import numpy as np
from collections import deque
import cv2
'''
AVG_WINDOW = 2
MIN_WIDTH_CHANGE = 3

class TTCEstimator:
    def __init__(self):
        self.length_history = deque(maxlen=AVG_WINDOW)
        self.time_history = deque(maxlen=AVG_WINDOW)
        self.div_history = deque(maxlen=AVG_WINDOW)

    def update(self, bbox: tuple, timestamp: float, divergence: float = None):
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        area = width*height
        length = np.sqrt(area)  # 用面积开方作为长度更稳定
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
        dl_dt = dl / dt
        l_curr = lengths[-1]
        if 0 < l_curr / dl_dt < 0.01:
            return 0.01
        if l_curr / dl_dt > 10 or l_curr / dl_dt < 0:
            return float('inf')
        return l_curr / dl_dt  # 用长边/长边变化率

    def compute_fused_ttc(self):
        ttc_length = self.compute_ttc()
        if len(self.div_history) < 2:
            ttc_div = float('inf')
        else:
            avg_div = np.mean(self.div_history)
            if avg_div == 0:
                ttc_div = float('inf')
            else:
                ttc_div = 2.0 / avg_div
        if 0 < ttc_div < 0.01:
            ttc_div = 0.01
        if ttc_div > 10 or ttc_div < 0:
            ttc_div =  float('inf')
        if ttc_length < 0.2:
            return ttc_length
        else:
            return min(ttc_length, ttc_div)
'''
def compute_flow_divergence(flow_x: np.ndarray, flow_y: np.ndarray, bbox: tuple, img_shape: tuple) -> float:
    mask = np.zeros(img_shape, dtype=np.uint8)
    x1, y1, x2, y2 = [int(v) for v in bbox]
    mask[y1:y2, x1:x2] = 1
    grad_x = cv2.Sobel(flow_x, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(flow_y, cv2.CV_64F, 0, 1, ksize=3)
    divergence = grad_x + grad_y
    if divergence.shape == img_shape:
        masked_div = divergence[mask > 0]
        if len(masked_div) == 0:
            return 0.0
        return np.mean(masked_div)
    else:
        return np.mean(divergence)


AVG_WINDOW = 4  
MIN_WIDTH_CHANGE = 3

class TTCEstimator:
    def __init__(self):
        self.length_history = deque(maxlen=AVG_WINDOW)
        self.time_history = deque(maxlen=AVG_WINDOW)
        self.div_history = deque(maxlen=AVG_WINDOW)
        # 新增：平滑与单调约束
        self._ttc_prev = None
        self._fused_prev = None
        self.ema_alpha = 0.5     # TTC 平滑系数
        self.min_decrease = 0.01  # 允许的最小递减步长（秒）

    def update(self, bbox: tuple, timestamp: float, divergence: float = None):
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        area = width*height
        length = np.sqrt(area)
        self.length_history.append(length)
        self.time_history.append(timestamp)
        if divergence is not None:
            self.div_history.append(divergence)



    def _robust_ttc_from_lengths(self):
        # 使用线性回归 length ~ a*t + b，dl/dt = a
        if len(self.length_history) < 3:
            # 回退到两帧差分
            lengths = np.array(self.length_history)
            times = np.array(self.time_history)
            if len(lengths) < 2:
                return float('inf'), float('inf')
            dl = lengths[-1] - lengths[0]
            dt = times[-1] - times[0]
            if dt <= 0:
                return float('inf'), float('inf')
            slope = dl / dt
            l_curr = lengths[-1]
        else:
            times = np.array(self.time_history, dtype=np.float64)
            lengths = np.array(self.length_history, dtype=np.float64)
            t0 = times[0]
            t = times - t0  # 提升数值稳定性
            # polyfit 一次回归
            a, b = np.polyfit(t, lengths, 1)
            slope = a
            l_curr = lengths[-1]
        # 计算 TTC
        if slope <= 1e-9:
            return float('inf'), float('inf')
        ttc = l_curr / slope
        # 合理边界
        if 0 < ttc < 0.01:
            return 0.01, slope
        if ttc > 10 or ttc < 0:
            return float('inf'), float('inf')
        return ttc,slope

    def compute_ttc(self):
        raw,slope = self._robust_ttc_from_lengths()
        # EMA 平滑
        if self._ttc_prev is None or not np.isfinite(self._ttc_prev):
            smoothed = raw
        else:
            smoothed = self.ema_alpha * self._ttc_prev + (1 - self.ema_alpha) * raw
        # 单调递减约束（允许缓慢上升，避免卡死）
        if self._ttc_prev is not None and slope >= 150:
            dec = max(0.01, float(self.min_decrease))  # 最小递减不低于 0.01s
            if smoothed > self._ttc_prev - dec:
                smoothed = max(smoothed - dec, 0.01)
        elif self._ttc_prev is not None and slope > 50:
            smoothed = max(min(self._ttc_prev,smoothed),0.01)
        else:
            smoothed = max(smoothed,0.01)
        self._ttc_prev = smoothed
        return smoothed if np.isfinite(smoothed) else float('inf')

    def compute_fused_ttc(self):
        ttc_length = self.compute_ttc()
        if len(self.div_history) < 2:
            ttc_div = float('inf')
        else:
            avg_div = np.mean(self.div_history)
            if avg_div == 0:
                ttc_div = float('inf')
            else:
                ttc_div = 2.0 / avg_div
        if 0 < ttc_div < 0.01:
            ttc_div = 0.01
        if ttc_div > 10 or ttc_div < 0:
            ttc_div = float('inf')
        if ttc_length < 0.2:
            return ttc_length
        else:
            return min(ttc_length, ttc_div)