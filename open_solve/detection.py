import cv2
import numpy as np
from sklearn.cluster import DBSCAN
import time
class EventForegroundExtractor:
    def __init__(self, width, height,Time_window):
        self.width = width
        self.height = height
        self.Time_window = Time_window
    def _longest_run(self, mask: np.ndarray, values: np.ndarray):
        """返回最长段与占比"""
        total_true = int(mask.sum())
        n = mask.shape[0]
        runs = []
        i = 0
        while i < n:
            if mask[i]:
                j = i
                while j + 1 < n and mask[j + 1]:
                    j += 1
                L = j - i + 1
                if L >= 3:
                    runs.append((i, j, L, values[i:j+1].sum()))
                i = j + 1
            else:
                i += 1
        if not runs:
            return None, None
        best = max(runs, key=lambda r: (r[2], r[3]))
        ratio = best[2] / total_true
        return best, ratio

    
    def extract_foreground_by_t(self, events):

        """
        用10ms作为时间窗口，4作为降采样率
        可以把事件图像可视化后手动标记一下关键几帧的真值框，结果可以计算一下IoU
        比较不同方法的IOU和延时性能
        """

        """
        这些方法都可以在这里面实现，如果代码多可以写在别的py文件里这里import调用，然后用哪种方法选择就好
        """

        """
        方法1
        用YOLO方法提取前景事件
        返回: (filtered_events, [bbox])

        记录结果包含：1.关键帧检测图片（原事件和带框前景）2.关键几帧的延时以及关键过程整体平均延时3.漏检率4.检测框的IOU
        """



        """
        方法2
        用t阈值法提取前景事件，并用空间形态学操作去除椒盐噪声
        返回: (filtered_events, [bbox])

        2.1是用固定阈值

        22是用行列累积，并用行列标准差阈值


        2.1和2.2记录结果都应该包含：1.关键帧检测图片（原事件和带框前景）2.关键几帧的延时以及关键过程整体平均延时3.漏检率4.检测框的IOU
        """
        t1 = time.perf_counter_ns()
        H, W = self.height, self.width
        
        fg_mask = np.zeros((H, W), dtype=np.uint8)
        if events.shape[0] == 0:
            t2 = time.perf_counter_ns()
            print("Foreground extraction time:", (t2 - t1) / 1e6, "ms")
            return events, [], 0, fg_mask
        
        #1.运动前景的时间戳往往偏后，直接使用事件数量阈值先过滤一遍背景事件
        #57600 = 1280/4  *  720/4
        if events.shape[0] > 57600:
            events = events[-57600:]
        #2.2的方法如下
        
        H = self.height
        W = self.width
        row_sums = np.bincount(events['y'], weights=events['t'], minlength=H)
        col_sums = np.bincount(events['x'], weights=events['t'], minlength=W)

        row_thr = row_sums.mean() + 0.5 * row_sums.std()
        col_thr = col_sums.mean() + 0.5 * col_sums.std()
        row_mask = row_sums >= row_thr
        col_mask = col_sums >= col_thr
        row,br= self._longest_run(row_mask, row_sums)
        col,bc= self._longest_run(col_mask, col_sums)
        if br > 0.5 and bc > 0.5:
            ry1, ry2 = row[0], row[1]
            cx1, cx2 = col[0], col[1]
        else:
            t2 = time.perf_counter_ns()
            print("Foreground extraction time:", (t2 - t1) / 1e6, "ms")
            return events[:0], [], 0, fg_mask
        
        cx1 = max(cx1-3,0)
        cx2 = min(cx2+3,W-1)
        ry1 = max(ry1-3,0)
        ry2 = min(ry2+3,H-1)
        
        #膨胀方便后续对前景框进一步计算
        bbox = (cx1, ry1, cx2, ry2)
        fg_mask[ry1:ry2+1, cx1:cx2+1] = 255
        bbox_area = (cx2 - cx1 + 1) * (ry2 - ry1 + 1)
        in_bbox = (events['x'] >= cx1) & (events['x'] <= cx2) & (events['y'] >= ry1) & (events['y'] <= ry2)
        
        
        #全部fg_mask
        #fg_mask = (row_mask[:, None] & col_mask[None, :]).astype(np.uint8) * 255
        #ys, xs = np.where(fg_mask > 0)
        #y1, y2 = int(ys.min()), int(ys.max())
        #x1, x2 = int(xs.min()), int(xs.max())
        #bbox = (x1, y1, x2, y2)
        #bbox_area = (x2 - x1 + 1) * (y2 - y1 + 1)
        #in_bbox = (events['x'] >= x1) & (events['x'] <= x2) & (events['y'] >= y1) & (events['y'] <= y2)

        fg_events = events[in_bbox]
        if fg_events.shape[0] == 0:
            t2 = time.perf_counter_ns()
            print("Foreground extraction time:", (t2 - t1) / 1e6, "ms")
            return events[:0], [], 0, fg_mask
        
        t2 = time.perf_counter_ns()
        print("Foreground extraction time:", (t2 - t1) / 1e6, "ms")
        return fg_events, [bbox], bbox_area, fg_mask
    

    
        #2.1的方法如下
        '''
        H = self.height
        W = self.width
        avg_t = np.mean(events['t'])
        count = [[0] * W for _ in range(H)]
        sum_t = [[0] * W for _ in range(H)]
        for event in events:
            count[event['y']][event['x']] += 1
            sum_t[event['y']][event['x']] += event['t']
        avg_img = np.zeros((H, W), dtype=np.float64)
        for y in range(H):
            for x in range(W):
                if count[y][x] > 0:
                    avg_img[y, x] = ((sum_t[y][x] / count[y][x]) - avg_t)/dt

        #一般是椒盐噪声，可以用中值滤波和开操作去噪或者组合使用，最后获得目标框即可（暂时只考虑单个物体）
        fg_mask = (avg_img >= 0.05).astype(np.uint8) * 255 #0.05的阈值可调，从0到0.2不等，可以多试试

        # 中值滤波（形态学去噪）
        fg_mask = cv2.medianBlur(fg_mask, 3)
        ys_nz, xs_nz = np.where(fg_mask > 0)
        if ys_nz.size == 0:
            return events[:0], [], 0,fg_mask  # 空前景
        x1, y1 = int(xs_nz.min()), int(ys_nz.min())
        x2, y2 = int(xs_nz.max()), int(ys_nz.max())
        bbox = (x1, y1, x2, y2)  # 左上(x1,y1), 右下(x2,y2)

        #5. bbox 内的事件作为前景事件
        in_bbox = (events['x'] >= x1) & (events['x'] <= x2) & (events['y'] >= y1) & (events['y'] <= y2)
        fg_events = events[in_bbox]
        bbox_area = (x2 - x1 + 1) * (y2 - y1 + 1)  
        t2=time.time()
        print("Foreground extraction time:",t2-t1)
        return fg_events, [bbox], bbox_area,fg_mask
        '''




        """
        方法3
        用聚类的方法得到前景事件
        使用事件数量阈值先过滤一遍背景事件前后两种不同的结果都记录一下，不过滤的话大量事件应该会导致聚类的延迟非常非常大

        对事件（x,y,p,t）使用DBSCAN聚类算法进行聚类,特征可以选x,y,t或者x,y
        然后筛选出前景物体类，一般是事件数量最多的类
        返回: (filtered_events, [bbox])
        记录结果包含：1.关键帧检测图片（原事件和带框前景）2.关键几帧的延时以及关键过程整体平均延时3.漏检率4.检测框的IOU
        """

        


        """
        方法4
        可以查查23~25年的相关事件前景论文，比如：
        A Multi-Scale Recurrent Framework for Motion Segmentation With Event Camera.......
        找最好复现且发的比较好的复现一下对比，需要也是纯事件数据输入
        """
    #可以不不使用下面去噪
    def denoised(self,
                 events,
                 method: str = "box",   # "box" | "open" | "median"
                 k: int = 3,        # 邻域/核大小
                 min_neighbors: int = 3,# 邻域至少多少个点才保留(仅box)
                 max_keep: int = 11400  # 限制处理的事件条数
                 ):
        """
        事件去噪（快速路径优先）：
        - method="box": 邻域计数法，最快
        - method="open": 形态学开操作
        - method="median": 中值滤波
        返回: 过滤后的事件
        """
        if events.shape[0] == 0:
            return events

        if max_keep and events.shape[0] > max_keep:
            events = events[-max_keep:]

        H, W = self.height, self.width

        # 1) 构建二值图
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[events['y'], events['x']] = 1


        if method == "box":
            # 邻域计数（更快）：统计3x3或5x5邻域内的“1个数”
            # 使用 boxFilter 进行邻域求和，再按阈值二值化
            neigh_sum = cv2.boxFilter(mask, ddepth=-1, ksize=(k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)
            thr = int(min_neighbors)  # 至少 m 个邻居为1才保留
            keep_mask = (neigh_sum >= thr).astype(np.uint8)  # 0/1
            sel = keep_mask[events['y'], events['x']] > 0
            print("input events:",events.shape[0]," after box denoise:",events[sel].shape[0])
            return events[sel]

        elif method == "open":
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
            opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            sel = opened[events['y'], events['x']] > 0
            print("input events:",events.shape[0]," after box denoise:",events[sel].shape[0])
            return events[sel]

        elif method == "median":
            den = cv2.medianBlur(mask, k)
            sel = den[events['y'], events['x']] > 0
            print("input events:",events.shape[0]," after box denoise:",events[sel].shape[0])
            return events[sel]

        # 默认不变
        return events
    def keep_last_per_pixel(self, events):
        """
        极快版：仅保留每个 (x,y) 的最后一条事件（t 最大）。
        依赖：events 已按 t 升序。
        复杂度 O(N)，无需排序/循环。
        """
        if events.shape[0] == 0:
            return events

        H, W = self.height, self.width
        ys = events['y'].astype(np.int32, copy=False)
        xs = events['x'].astype(np.int32, copy=False)
        idx = ys * W + xs  # 扁平像素索引

        N = idx.size
        # 为每个像素保存“最后一次出现的事件下标”
        last = np.full(H * W, -1, dtype=np.int32)

        # 关键：一次性写入，后出现的同索引会覆盖之前的值（最后一次保留）
        # 注：这是顺序写入，后写覆盖前写，避免了排序和 np.unique 的成本
        last[idx] = np.arange(N, dtype=np.int32)

        # 提取有效事件下标，并按时间顺序排序（可选）
        keep_idx = last[last >= 0]
        if keep_idx.size == 0:
            return events[:0]
        #keep_idx.sort()  # 保持时间顺序（如不需要可去掉，进一步加速）

        return events[keep_idx]

