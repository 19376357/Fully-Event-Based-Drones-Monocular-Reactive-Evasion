import cv2
import numpy as np
from sklearn.cluster import DBSCAN
import time
class EventPreprocessor:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.tm = 0
    def extract_foreground_by_t(self, events, t_ratio=0.7, morph_kernel=(3,3)):
        """
        只用t阈值法提取前景事件，并用空间形态学操作去除椒盐噪声
        返回: (filtered_events, [bbox])
        """
        if events.shape[0] == 0:
            return events, [], 0
        
        #------提取运动前景--------
        #方法一，直接时间暴力分割
        
        if events.shape[0]>20000:
            fg_events = events[-6000:]
        else:
            t = events[:, 3]
            t_min, t_max = t.min(), t.max()
            t_thr = t_min + t_ratio * (t_max - t_min)
            mask_t = t > t_thr
            fg_events = events[mask_t]
        if fg_events.shape[0] == 0:
            return events[:0], [], 0
        #print("fg_events",fg_events.shape[0])
        # 投影到空间网格
        x = fg_events[:, 0].astype(np.int32)
        y = fg_events[:, 1].astype(np.int32)
        img = np.zeros((self.height, self.width), np.uint8)
        img[y, x] = 1

        #方法二，用平均时间戳图像，大于全图像平均时间戳一定阈值筛选出对应像素
        #略

        #-------去噪------
        # 形态学+滤波去噪
        
        img_clean = cv2.medianBlur(img, 3)
        
        img_clean = cv2.dilate(img_clean, morph_kernel)
        #img_clean = cv2.morphologyEx(img_clean, cv2.MORPH_CLOSE, morph_kernel)
        img_clean = cv2.morphologyEx(img_clean, cv2.MORPH_OPEN, morph_kernel)
        #img_clean = cv2.morphologyEx(img_clean, cv2.MORPH_CLOSE, morph_kernel)
        

        #img_clean = cv2.erode(img_clean, morph_kernel)
        #img_clean = cv2.medianBlur(img_clean, 3)



        #------排除干扰----------
        #方法一，直接用形态学开操作或者中值滤波或者腐蚀
        # 用空间坐标筛选事件点
        yx = np.column_stack(np.where(img_clean > 0))
        if yx.shape[0] == 0:
            return events[:0], [], 0
        
        selected_set = set(map(tuple, yx))
        mask_spatial = np.array([tuple(pt) in selected_set for pt in np.column_stack((y, x))])
        fg_events_clean = fg_events[mask_spatial]
        #img_clean = cv2.dilate(img_clean, morph_kernel)
        #num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(img_clean, connectivity=8)
        #if num_labels <= 1:
        #    return events[:0], [], 0 
        #cluster_areas = stats[1:, 4]
        #main_cluster_idx = np.argmax(cluster_areas) + 1
        #main_stats = stats[main_cluster_idx]
        #x1, y1 = main_stats[0], main_stats[1]
        #x2, y2 = x1 + main_stats[2], y1 + main_stats[3]
        #bbox = (x1, y1, x2, y2)
        #bbox_area = (x2 - x1) * (y2 - y1)
        #mask_main = labels[y, x] == main_cluster_idx
        #fg_events_clean = fg_events[mask_main]
        #方法二，使用DBSCAN聚类，保留最大类，但耗时
        '''
        # DBSCAN聚类
        yx_norm = np.empty_like(yx, dtype=np.float32)
        yx_norm[:, 0] = yx[:, 0] / self.height  # y归一化
        yx_norm[:, 1] = yx[:, 1] / self.width   # x归一化
        clustering = DBSCAN(eps=0.025, min_samples=50).fit(yx_norm)
        labels = clustering.labels_
        unique_labels = set(labels)
        max_label = None
        max_count = 0
        for lbl in unique_labels:
            if lbl == -1:
                continue  # 噪声
            count = np.sum(labels == lbl)
            if count > max_count:
                max_count = count
                max_label = lbl
        if max_label is None or max_count < 75:
            return events[:0], [], 0

        mask = labels == max_label
        selected_points = yx[mask]
        # 只保留最大类的事件
        selected_set = set(map(tuple, selected_points))
        mask_spatial = np.array([tuple(pt) in selected_set for pt in np.column_stack((y, x))])
        fg_events_clean = fg_events[mask_spatial]
        if fg_events_clean.shape[0] == 0:
            return events[:0], [], 0
        '''
        #方法三，使用簇密度和面积阈值过滤
        #bbox,bbox_area = detect_scatter_target(img_clean, x_step=50, min_area_threshold=100)
        #if bbox_area == 0:
        #    return events[:0], [], 0
        #x1, y1, x2, y2, _ = bbox
        #fg_events_clean = fg_events[
        #    (fg_events[:, 0] >= x1) & (fg_events[:, 0] <= x2) &
        #    (fg_events[:, 1] >= y1) & (fg_events[:, 1] <= y2)
        #]
        #print("fg_clean_events",fg_events.shape[0])
        fg_events_clean = fg_events
        if fg_events_clean.shape[0] == 0:
            return events[:0], [], 0
        # 返回最小外接框
        x_fg = fg_events_clean[:, 0]
        y_fg = fg_events_clean[:, 1]
        bbox = (int(x_fg.min()), int(y_fg.min()), int(x_fg.max()), int(y_fg.max()), 0)
        bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        img_area = self.width*self.height
        #print(img_area)
        #if bbox_area/img_area > 0.8 or fg_events_clean.shape[0]/(bbox_area+5) < 0.3:
        #    return events[:0], [], 0
        return fg_events, [bbox], bbox_area
def compute_dense_optical_flow(prev_cnt_img, curr_cnt_img):
    if prev_cnt_img.ndim == 3:
        prev_cnt_img = cv2.cvtColor(prev_cnt_img, cv2.COLOR_BGR2GRAY)
    if curr_cnt_img.ndim == 3:
        curr_cnt_img = cv2.cvtColor(curr_cnt_img, cv2.COLOR_BGR2GRAY)
    # Farneback光流
    flow = cv2.calcOpticalFlowFarneback(prev_cnt_img, curr_cnt_img, None,
                                        pyr_scale=0.5, levels=3, winsize=15,
                                        iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
    # flow.shape = (h, w, 2)
    return flow
def compute_optical_flow(prev_event_image, curr_event_image, dynamic_pixels, cfg):
    """
    prev_event_image, curr_event_image: HxW uint8
    dynamic_pixels: N×2 array, 每行[x, y]
    cfg: LK参数配置对象
    返回: N×2 array, 每个点的光流(dx, dy)
    """
    if len(dynamic_pixels) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    prev_pts = dynamic_pixels.astype(np.float32).reshape(-1, 1, 2)
    curr_pts, status, err = cv2.calcOpticalFlowPyrLK(
        prevImg=prev_event_image,
        nextImg=curr_event_image,
        prevPts=prev_pts,
        nextPts=None,
        winSize=cfg.LK_WINDOW_SIZE,
        maxLevel=cfg.LK_MAX_LEVEL,
        criteria=cfg.LK_CRITERIA
    )
    valid_mask = status.ravel() == 1
    if not np.any(valid_mask):
        return np.zeros((len(dynamic_pixels), 2), dtype=np.float32)
    velocities_valid = curr_pts[valid_mask].reshape(-1, 2) - prev_pts[valid_mask].reshape(-1, 2)
    velocities_valid = cv2.medianBlur(velocities_valid.reshape(1, -1, 2), 3).reshape(-1, 2)
    # 返回所有点的光流（无效点为0）
    velocities = np.zeros((len(dynamic_pixels), 2), dtype=np.float32)
    velocities[valid_mask] = velocities_valid
    return velocities
def events_to_cnt(events, width, height):
    """
    适配输入格式 [x,y,p,t] 的事件帧转换（正事件放第一个通道）
    :param events: 输入事件，形状 (N,4)，格式 [x, y, p, t]（p=1正事件，p=-1负事件）
    :param width: 图像宽度（Tensor类型，避免JIT属性访问错误）
    :param height: 图像高度（Tensor类型）
    :return: frame: 形状 (2, H, W)，通道0=正事件计数，通道1=负事件计数
    """
    # 1. 初始化2×H×W的空帧（通道0=正，通道1=负）
    H = height
    W = width
    frame = np.zeros((2, H, W), dtype=np.float32)
    
    # 2. 若没有事件，直接返回空帧
    if events.size == 0:
        return frame
    
    # 3. 提取 x, y, p（输入格式是 [x,y,p,t]，对应索引0,1,2）
    x = events[:, 0].astype(np.int32)  # 第0列：x坐标
    y = events[:, 1].astype(np.int32)  # 第1列：y坐标
    p = events[:, 2].astype(np.int32)  # 第2列：极性（1=正，-1=负）
    
    
    # 6. 极性转通道索引：正事件→通道0，负事件→通道1（按你的需求调整）
    # 用torch.where实现条件映射，避免循环
    channel_idx = np.where(
        p == 1,  # 条件：如果极性是1（正事件）
        0,  # 满足条件→通道0
        1   # 不满足→通道1（负事件）
    )
    
    # 7. 计算扁平化索引：每个 (x,y,通道) 对应唯一整数
    # 公式：通道索引 × 总像素数 + y × 宽度 + x
    total_pixels = H * W
    flat_idx = channel_idx * total_pixels + y * W + x
    
    # 8. 统计每个索引的事件数量（即每个位置的事件数）
    # minlength=2×total_pixels 确保覆盖所有可能的索引（2个通道）
    event_counts = np.bincount(flat_idx, minlength=2 * total_pixels)

    # 9. 重塑为 (2, H, W) 格式，得到最终事件帧
    cnt = event_counts.reshape(2, H, W)

    return cnt
def is_bbox_on_edge(bbox, img_size, margin=0):
    x1, y1, x2, y2 = bbox
    width, height = img_size
    return (x1 <= margin or y1 <= margin or x2 >= width - margin-1 or y2 >= height - margin-1)

def detect_scatter_target(img, x_step=None, min_area_threshold=50):
    """
    从二值散点图像中检测主目标，生成目标框并提取框内事件
    :param img: 输入二值图像，shape=(height, width)，值为0（背景）或1（散点）
    :param x_step: 分组步长，None则自动计算
    :param min_area_threshold: 最小区域面积阈值，过滤过小干扰
    :return:
        bbox: 目标框坐标 (x1, y1, x2, y2)
        target_events: 框内散点坐标，shape=(n, 2)，格式(x, y)
    """
    # 步骤1：提取所有散点坐标
    y_indices, x_indices = np.where(img == 1)  # (行索引=y, 列索引=x)
    if len(x_indices) == 0:
        return [], 0
    scatter_points = np.column_stack((x_indices, y_indices))  # 格式：(x, y)
    x_list = scatter_points[:, 0]
    y_list = scatter_points[:, 1]

    # 步骤3：按x坐标分组
    x_groups = (x_list // x_step).astype(int)  # 计算每个点的组ID
    unique_groups = np.unique(x_groups)  # 所有唯一组ID

    # 步骤4：计算每组的统计特征
    group_stats = []
    for g in unique_groups:
        # 提取该组内的所有点
        group_mask = (x_groups == g)
        group_x = x_list[group_mask]
        group_y = y_list[group_mask]
        group_size = len(group_x)
        
        # 计算范围和面积
        x_min, x_max = np.min(group_x), np.max(group_x)
        y_min, y_max = np.min(group_y), np.max(group_y)
        range_area = (x_max - x_min + 1) * (y_max - y_min + 1)
        
        # 计算密度（避免除以0）
        density = group_size / range_area if range_area > 0 else 0
        
        # 过滤过小的干扰区域
        if range_area >= min_area_threshold:
            group_stats.append({
                "x_min": x_min, "x_max": x_max,
                "y_min": y_min, "y_max": y_max,
                "size": group_size,  # 散点数量
                "density": density,  # 密度
                "range_area": range_area,  # 范围面积
                "mask": group_mask  # 该组点的掩码
            })

    if not group_stats:
        return [], 0

    # 步骤5：筛选主目标（综合密度和数量）
    # 权重：密度(0.4) + 相对数量(0.6)，确保主目标被选中
    total_size = len(scatter_points)
    for stat in group_stats:
        stat["score"] = 0.6 * stat["density"] + 0.4 * (stat["size"] / total_size)
    
    # 按分数排序，取最高分的组
    group_stats.sort(key=lambda x: x["score"], reverse=True)
    best_group = group_stats[0]

    # 步骤6：生成目标框
    x1, y1 = best_group["x_min"], best_group["y_min"]
    x2, y2 = best_group["x_max"], best_group["y_max"]
    bbox = (x1, y1, x2, y2,0)
    bbox_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    # 步骤7：提取目标框内的事件（散点）

    return bbox, bbox_area

def single_obstacle_preprocessing(event_data, cam_res=(320, 180), time_window=0.01):
    """
    单个障碍物场景的事件数据预处理（基于论文算法）
    :param event_data: 输入事件数据，格式为np.array([[x0,y0,t0,p0], [x1,y1,t1,p1], ...])
                      x/y: 像素坐标，t: 时间戳（秒），p: 极性（0/1）
    :param cam_res: 事件相机分辨率 (width, height)，默认320×180
    :param time_window: 事件累积时间窗口（秒），默认0.01s（10ms）
    :return: 
        - bbox: 障碍物目标框，格式(x1, y1, x2, y2)（左上角/右下角坐标）
        - retained_events: 目标框内保留的事件数据（去噪后）
    """
    # -------------------------- 1. 数据初始化与参数定义 --------------------------
    w, h = cam_res  # 相机分辨率（宽，高）
    t0 = event_data[:, 2].min()  # 事件流起始时间
    t_end = t0 + time_window     # 时间窗口结束时间
    # 筛选时间窗口内的事件（排除窗口外冗余数据）
    window_events = event_data[(event_data[:, 2] >= t0) & (event_data[:, 2] <= t_end)]
    if len(window_events) == 0:
        raise ValueError("时间窗口内无事件数据，请检查输入或调整时间窗口")

    x_coords = window_events[:, 0].astype(int)
    y_coords = window_events[:, 1].astype(int)
    t_coords = window_events[:, 2]
    p_coords = window_events[:, 3].astype(int)

    # -------------------------- 2. 基于速度的事件筛选（论文3.2.2节） --------------------------
    # 2.1 构建事件计数像素图P（统计每个像素的事件总数）
    P = np.zeros((h, w), dtype=int)
    for x, y in zip(x_coords, y_coords):
        if 0 <= x < w and 0 <= y < h:  # 防止坐标越界
            P[y, x] += 1  # 注意：numpy数组索引为(y,x)，对应图像行/列

    # 2.2 构建平均时间戳图T（每个像素的事件平均时间戳）
    T = np.zeros((h, w), dtype=float)
    t_sum = np.zeros((h, w), dtype=float)  # 每个像素的事件时间戳总和
    for x, y, t in zip(x_coords, y_coords, t_coords):
        if 0 <= x < w and 0 <= y < h:
            t_sum[y, x] += t
    # 避免除以0（无事件的像素时间戳设为0）
    mask_P_nonzero = P != 0
    T[mask_P_nonzero] = t_sum[mask_P_nonzero] / P[mask_P_nonzero]

    # 2.3 计算标准化分数ρ，筛选障碍物事件（ρ≥τ，τ设为0.2，论文经验值）
    mean_T = T[mask_P_nonzero].mean()  # 全局平均时间戳
    rho = (T - mean_T) / time_window   # 标准化分数（时间窗口归一化）
    tau = 0.2  # 筛选阈值（论文实验验证的合理值）
    obstacle_mask = (rho >= tau) & mask_P_nonzero  # 障碍物像素掩码

    # 筛选障碍物像素对应的事件（初步去背景）
    obstacle_event_indices = []
    for idx, (x, y) in enumerate(zip(x_coords, y_coords)):
        if obstacle_mask[y, x]:
            obstacle_event_indices.append(idx)
    obstacle_events = window_events[obstacle_event_indices]
    if len(obstacle_events) == 0:
        raise ValueError("未检测到障碍物事件，请调整筛选阈值τ")

    # -------------------------- 3. UVEVENT数据降维（论文3.2.1节） --------------------------
    obs_x = obstacle_events[:, 0].astype(int)
    obs_y = obstacle_events[:, 1].astype(int)

    # 3.1 U方向累积（按列统计事件数，反映水平分布）
    U_matrix = np.zeros(w, dtype=int)
    for x in obs_x:
        if 0 <= x < w:
            U_matrix[x] += 1

    # 3.2 V方向累积（按行统计事件数，反映垂直分布）
    V_matrix = np.zeros(h, dtype=int)
    for y in obs_y:
        if 0 <= y < h:
            V_matrix[y] += 1

    # -------------------------- 4. 自适应阈值分割（论文3.2.2节） --------------------------
    # 4.1 计算U/V方向的自适应阈值（基于标准差）
    def cal_adaptive_threshold(matrix):
        """计算基于标准差的自适应阈值（仅考虑非零值，避免背景干扰）"""
        non_zero = matrix[matrix > 0]
        if len(non_zero) == 0:
            return 0
        mean = non_zero.mean()
        std = non_zero.std()
        return mean + 0.5 * std  # 阈值=均值+0.5×标准差（论文实验优化值）

    beta_u = cal_adaptive_threshold(U_matrix)  # U方向阈值
    beta_v = cal_adaptive_threshold(V_matrix)  # V方向阈值

    # 4.2 定位障碍物在U/V方向的边界（取有效索引的首尾）
    U_valid = np.where(U_matrix > beta_u)[0]  # U方向有效索引（障碍物水平范围）
    V_valid = np.where(V_matrix > beta_v)[0]  # V方向有效索引（障碍物垂直范围）
    if len(U_valid) == 0 or len(V_valid) == 0:
        raise ValueError("自适应阈值未检测到有效区域，请调整阈值计算系数")

    x1, x2 = U_valid.min(), U_valid.max()  # 目标框水平边界
    y1, y2 = V_valid.min(), V_valid.max()  # 目标框垂直边界
    bbox = (x1, y1, x2, y2)  # 输出目标框（左上角x1,y1；右下角x2,y2）

    # -------------------------- 5. 热噪点去除（论文3.2.2节，卷积滤波） --------------------------
    # 5.1 构建衰减型卷积核（5×1，从中心到边缘权重衰减）
    kernel_size = 5
    alpha = 2  # 常数，保证权重非负
    kernel = np.zeros(kernel_size)
    for i in range(kernel_size):
        lambda_i = i - (kernel_size - 1) / 2  # 核中心为0，向两侧递增/递减
        kernel[i] = -lambda_i ** 2 + alpha
    kernel = kernel.reshape(1, kernel_size)  # 1×5卷积核（适配一维矩阵）

    # 5.2 对U/V矩阵卷积滤波（抑制孤立热噪点）
    U_matrix_filtered = cv2.filter2D(U_matrix.reshape(1, -1), -1, kernel).flatten()
    V_matrix_filtered = cv2.filter2D(V_matrix.reshape(1, -1), -1, kernel).flatten()

    # 5.3 ReLU激活（过滤小于阈值的噪声）
    kappa = 1  # ReLU阈值（论文实验验证，过滤单个孤立事件）
    U_matrix_clean = np.maximum(U_matrix_filtered, kappa)
    V_matrix_clean = np.maximum(V_matrix_filtered, kappa)

    # 5.4 保留目标框内且通过滤波的事件
    clean_event_indices = []
    for idx, (x, y) in enumerate(zip(obs_x, obs_y)):
        # 条件：在目标框内 + U/V矩阵滤波后有效
        if (x1 <= x <= x2) and (y1 <= y <= y2) and (U_matrix_clean[x] >= kappa) and (V_matrix_clean[y] >= kappa):
            clean_event_indices.append(idx)
    retained_events = obstacle_events[clean_event_indices]

    # -------------------------- 6. 输出结果 --------------------------
    print(f"单个障碍物目标框（x1,y1,x2,y2）：{bbox}")
    print(f"目标框内保留事件数：{len(retained_events)}")
    return bbox, retained_events
def remove_event_bounces(evs_arr):
    dead_time_us = 1500  # 死区时间，单位微秒
    if evs_arr.shape[0] > 0:
        # 按 x, y, p 排序
        idx_sort = np.lexsort((evs_arr[:, 3], evs_arr[:, 2], evs_arr[:, 1], evs_arr[:, 0]))
        evs_sorted = evs_arr[idx_sort]
        keep_mask = np.ones(evs_sorted.shape[0], dtype=bool)
        last_event = {}
        for i, ev in enumerate(evs_sorted):
            key = (ev[0], ev[1], ev[2])
            t = ev[3]
            if key in last_event and t - last_event[key] < dead_time_us:
                keep_mask[i] = False
            else:
                last_event[key] = t
        evs_down = evs_sorted[keep_mask]
    else:
        evs_down = evs_arr
    return evs_down

