import cv2
import numpy as np
from sklearn.cluster import DBSCAN
import time
class EventPreprocessor:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.tm = 0
    def preextrat(self, events, t_ratio=0.7):
        """
        只用t阈值法提取前景事件，并用空间形态学操作去除椒盐噪声
        返回: (filtered_events, [bbox])
        """
        if events.shape[0] == 0:
            return events, [], 0
        
        #------提取运动前景--------
        #方法一，直接时间暴力分割
        print(events.shape[0])
        if events.shape[0]>40000:
            fg_events = events[-12000:]
        else:
            t = events[:, 3]
            t_min, t_max = t.min(), t.max()
            t_thr = t_min + t_ratio * (t_max - t_min)
            mask_t = t > t_thr
            fg_events = events[mask_t]
        if fg_events.shape[0] == 0:
            return events[:0], [], 0
        
        # 中值滤个波，可以去掉
        x = fg_events[:, 0].astype(np.int32)
        y = fg_events[:, 1].astype(np.int32)
        img = np.zeros((self.height, self.width), np.uint8)
        img[y, x] = 1
        img_clean = cv2.medianBlur(img, 3)
        yx = np.column_stack(np.where(img_clean > 0))
        if yx.shape[0] == 0:
            return events[:0], [], 0
        selected_set = set(map(tuple, yx))
        mask_spatial = np.array([tuple(pt) in selected_set for pt in np.column_stack((y, x))])
        fg_events_clean = fg_events[mask_spatial]

       
        return fg_events_clean

def is_bbox_on_edge(bbox, img_size, margin=0):
    x1, y1, x2, y2 = bbox
    width, height = img_size
    return (x1 <= margin or y1 <= margin or x2 >= width - margin-1 or y2 >= height - margin-1)

