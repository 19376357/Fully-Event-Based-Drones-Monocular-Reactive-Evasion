import cv2
import numpy as np
from metavision_sdk_core import MostRecentTimestampBuffer, TimeSurfaceProducerAlgorithmMergePolarities
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import Normalize
import matplotlib
def get_jet_mapped_image(avg_img):
    # 1. 归一化数据到[0, 1]（适配色彩映射范围）
    norm = Normalize(vmin=np.min(avg_img), vmax=np.max(avg_img))
    normalized_img = norm(avg_img)
    
    # 2. 获取JET色彩映射（对应COLORMAP_JET）
    jet_cmap = plt.colormaps['jet']
    
    # 3. 映射为RGB图像（shape: (H, W, 3)，数值范围[0, 1]）
    rgb_img = jet_cmap(normalized_img)
    
    
    return rgb_img
def visualize_avg_timestamp(events, width, height, base_timestamp, time_window=10000, color_map=cv2.COLORMAP_JET):
    """
    对每个像素位置计算发生的所有事件的平均时间戳，并映射到 colorbar 上返回图片。

    :param events: 事件数据，包含 ['x', 'y', 'p', 't']。
    :param width: 图像宽度。
    :param height: 图像高度。
    :param base_timestamp: 所有事件的平均时间戳基准。
    :param time_window: 时间窗口长度，用于归一化。
    :param color_map: OpenCV 的颜色映射方案，默认使用 COLORMAP_JET。
    :return: 映射到 colorbar 的图像（H x W x 3）。
    """
    # 初始化每个像素的时间戳累加和和计数
    timestamp_sum = np.zeros((height, width), dtype=np.float64)
    event_count = np.zeros((height, width), dtype=np.int32)

    # 遍历事件，累加每个像素的时间戳并计数
    for x, y, t in zip(events['x'], events['y'], events['t']):
        timestamp_sum[y, x] += t
        event_count[y, x] += 1

    # 计算每个像素的平均时间戳
    avg_timestamp = np.zeros((height, width), dtype=np.float64)
    non_zero_mask = event_count > 0
    avg_timestamp[non_zero_mask] = timestamp_sum[non_zero_mask] / event_count[non_zero_mask]

    # 计算像素值：减去所有事件的平均时间戳，再归一化
    global_avg_timestamp = np.mean(events['t'])
    normalized_values = (avg_timestamp - global_avg_timestamp) / time_window

    # 将归一化值映射到 [0, 255]
    normalized_values = ((normalized_values - normalized_values.min()) / 
                         (normalized_values.max() - normalized_values.min()) * 255).astype(np.uint8)

    # 映射到 colorbar
    color_mapped_img = cv2.applyColorMap(normalized_values, color_map)

    return color_mapped_img
def visualize_event_count(events, width, height, color_map=cv2.COLORMAP_JET):
    """
    对事件在每个像素上的数量进行计数，并将数量映射到 colorbar 上返回图片。

    :param events: 事件数据，包含 ['x', 'y', 'p', 't']。
    :param width: 图像宽度。
    :param height: 图像高度。
    :param color_map: OpenCV 的颜色映射方案，默认使用 COLORMAP_JET。
    :return: 映射到 colorbar 的事件计数图像（H x W x 3）。
    """
    # 初始化事件计数图
    event_count = np.zeros((height, width), dtype=np.int32)

    # 遍历事件，统计每个像素的事件数量
    for x, y in zip(events['x'], events['y']):
        event_count[y, x] += 1

    # 将事件计数归一化到 [0, 255]
    max_count = np.max(event_count)
    if max_count > 0:
        normalized_count = (event_count / max_count * 255).astype(np.uint8)
    else:
        normalized_count = event_count.astype(np.uint8)

    # 映射到 colorbar
    event_count_color = cv2.applyColorMap(normalized_count, color_map)

    return event_count_color
def visualize_3d_events(events):
    """
    对事件数据进行三维散点可视化。
    
    :param events: 事件数据，包含 ['x', 'y', 'p', 't']。
    """
    # 提取事件数据
    x = events['x']
    y = events['y']
    t = events['t']
    p = events['p']

    # 创建三维图
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制正极性事件（红色）
    pos_mask = p > 0
    ax.scatter(x[pos_mask], t[pos_mask], y[pos_mask] , c='red', label='Positive Polarity (+1)', s=1)

    # 绘制负极性事件（蓝色）
    neg_mask = p <= 0
    ax.scatter(x[neg_mask], t[neg_mask], y[neg_mask] , c='blue', label='Negative Polarity (-1)', s=1)

    # 设置轴标签
    ax.set_xlabel('X')
    ax.set_ylabel('T')
    ax.set_zlabel('Y')
    ax.set_title('3D Event Visualization')

    # 添加图例
    ax.legend()
    # 显示图形
    plt.show()

def generate_time_surface_with_colorbar(events, width, height, base_timestamp, time_window=5000, max_events=1, threshold=0.7):
    """
    生成时间表面图像，使用 colorbar 映射事件时间到颜色。

    :param events: 事件数组，包含 ['x', 'y', 'p', 't']，按 t 从小到大排序。
    :param width: 图像宽度。
    :param height: 图像高度。
    :param base_timestamp: 基准时间戳（最小时间戳）。
    :param time_window: 时间窗口长度。
    :param max_events: 每个像素使用的最近事件数量。
    :param threshold: 阈值，小于此值的像素置为 0。
    :return: 时间表面图像（H x W x 3）。
    """
    # 初始化时间表面图像
    time_surface = np.zeros((height, width), dtype=np.float32)
    event_counts = np.zeros((height, width), dtype=np.int32)  # 用于记录每个像素的事件计数

    # 归一化时间戳到 [0, 255]，用于映射到 colorbar
    normalized_timestamps = ((events['t'] - base_timestamp) / time_window * 255).clip(0, 255).astype(np.uint8)

    # 生成 colorbar 映射
    color_map = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_JET)

    # 从后向前遍历事件，更新像素颜色
    event_colors = color_map[normalized_timestamps]  # 每个事件的颜色
    pixel_events = {}  # 用于存储每个像素的事件颜色

    for i in range(len(events) - 1, -1, -1):  # 从最后一个事件开始
        x, y = events['x'][i], events['y'][i]
        t_norm = normalized_timestamps[i] / 255.0  # 归一化时间戳到 [0, 1]

        if (y, x) not in pixel_events:
            pixel_events[(y, x)] = []
        if len(pixel_events[(y, x)]) < max_events:
            pixel_events[(y, x)].append(t_norm)

    # 遍历每个像素，计算平均值并映射到 color bar
    for (y, x), t_norms in pixel_events.items():
        # 如果事件少于 max_events，用已有事件计算平均值，但仍然除以 max_events
        avg_t_norm = sum(t_norms) / max_events

        # 阈值过滤
        if avg_t_norm < threshold:
            continue

        # 映射到 color bar
        color_idx = int(avg_t_norm * 255)
        time_surface[y, x] = color_idx

    # 使用 color bar 映射
    time_surface_color = cv2.applyColorMap(time_surface.astype(np.uint8), cv2.COLORMAP_JET)

    return time_surface_color
def visualize_event_frame(events, width, height):
    """
    彩色事件帧可视化：
    - 无事件：黑色
    - 正事件：淡红色
    - 负事件：淡蓝色
    """
    img = np.zeros((height, width, 3), np.uint8)
    if events.shape[1] == 4:
        for x, y, p, t in events:
            x, y = int(x), int(y)
            if 0 <= x < width and 0 <= y < height:
                if p > 0:
                    img[y, x] = [255, 128, 128]  # 淡红色
                else:
                    img[y, x] = [128, 128, 255]  # 淡蓝色
    return img

def visualize_cnt_frame(event_cnt, color_scheme="green_red"):
        """
        Visualize the input events.
        :param event_cnt: [2 x H x W] per-pixel and per-polarity event count
        :param color_scheme: green_red/gray
        :return event_image: [H x W x 3] color-coded event image
        """
        pos = event_cnt[0].astype(np.float32)
        neg = event_cnt[1].astype(np.float32)
        pos_max = np.percentile(pos, 99)
        pos_min = np.percentile(pos, 1)
        neg_max = np.percentile(neg, 99)
        neg_min = np.percentile(neg, 1)
        max = pos_max if pos_max > neg_max else neg_max

        if pos_min != max:
            pos = (pos - pos_min) / (max - pos_min)
        if neg_min != max:
            neg = (neg - neg_min) / (max - neg_min)

        pos = np.clip(pos, 0, 1)
        neg = np.clip(neg, 0, 1)

        event_image = np.ones(pos.shape, dtype=np.float32)
        if color_scheme == "gray":
            event_image *= 0.5
            pos *= 0.5
            neg *= -0.5
            event_image += pos + neg

        elif color_scheme == "green_red":
            event_image = np.repeat(event_image[:, :, np.newaxis], 3, axis=2)
            event_image *= 0
            mask_pos = pos > 0
            mask_neg = neg > 0
            mask_not_pos = pos == 0
            mask_not_neg = neg == 0

            event_image[:, :, 0][mask_pos] = 0
            event_image[:, :, 1][mask_pos] = pos[mask_pos]
            event_image[:, :, 2][mask_pos * mask_not_neg] = 0
            event_image[:, :, 2][mask_neg] = neg[mask_neg]
            event_image[:, :, 0][mask_neg] = 0
            event_image[:, :, 1][mask_neg * mask_not_pos] = 0

        return event_image


def flow_angle_to_color(vx, vy):
    """
    光流方向转HSV色环BGR颜色
    """
    mag, ang = cv2.cartToPolar(np.array([vx]), np.array([vy]))
    hsv = np.zeros((1, 1, 3), np.uint8)
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = 255
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return tuple(int(c) for c in bgr[0, 0])

def draw_tracking_boxes(tracking_results, img):
    """
    在img上绘制目标框
    """
    for obj in tracking_results.numpy():
        x1 = int(obj["x"])
        y1 = int(obj["y"])
        x2 = int(obj["x"] + obj["width_"])
        y2 = int(obj["y"] + obj["height_"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 1)
    return img

def draw_hsv_arrows(img, flow_np, arrow_len=8, step=3):
    mags = np.sqrt(flow_np["vx"]**2 + flow_np["vy"]**2)
    max_mag = np.percentile(mags, 95) if mags.size > 0 else 1.0
    for i, pt in enumerate(flow_np):
        if i % step != 0:
            continue
        x, y = int(pt["x"]), int(pt["y"])
        vx, vy = pt["vx"], pt["vy"]
        mag = np.sqrt(vx**2 + vy**2)
        norm = mag / max_mag if max_mag > 0 else 0
        length = arrow_len * norm
        end_x = int(x + vx / (mag + 1e-6) * length)
        end_y = int(y + vy / (mag + 1e-6) * length)
        color = flow_angle_to_color(vx, vy)
        cv2.arrowedLine(img, (x, y), (end_x, end_y), color, 1, tipLength=0.3)
    return img

def draw_grid_avg_flow(img, flow_np, grid_size=4, min_count=2, arrow_len=8):
    h, w = img.shape[:2]
    # 先统计每格的平均速度
    grid_flows = []
    for gx in range(0, w, grid_size):
        for gy in range(0, h, grid_size):
            in_grid = (
                (flow_np["x"] >= gx) & (flow_np["x"] < gx + grid_size) &
                (flow_np["y"] >= gy) & (flow_np["y"] < gy + grid_size)
            )
            if np.sum(in_grid) < min_count:
                continue
            vx_mean = np.mean(flow_np["vx"][in_grid])
            vy_mean = np.mean(flow_np["vy"][in_grid])
            cx = gx + grid_size // 2
            cy = gy + grid_size // 2
            mag = np.sqrt(vx_mean**2 + vy_mean**2)
            grid_flows.append((cx, cy, vx_mean, vy_mean, mag))
    # 归一化长度
    mags = [g[4] for g in grid_flows]
    max_mag = np.percentile(mags, 95) if mags else 1.0
    for cx, cy, vx_mean, vy_mean, mag in grid_flows:
        norm = mag / max_mag if max_mag > 0 else 0
        length = arrow_len * norm
        end_x = int(cx + vx_mean / (mag + 1e-6) * length)
        end_y = int(cy + vy_mean / (mag + 1e-6) * length)
        color = flow_angle_to_color(vx_mean, vy_mean)
        cv2.arrowedLine(img, (int(cx), int(cy)), (end_x, end_y), color, 2, tipLength=0.3)
    return img
def visualize_cluster_boxes(img, boxes, color=(0, 255, 0)):
    """
    在img上绘制聚类得到的矩形框
    """
    for box in boxes:
        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), color, 2)
    return img
def draw_box_with_info(img, bbox, ttc, score, commands, thickness=1):
    """
    在图像上绘制目标框，并在框上方标注TTC、威胁分数和避障指令
    :param img: 输入图像 (H, W, 3) uint8
    :param bbox: (x1, y1, x2, y2) 或 (x1, y1, x2, y2, cluster_id)
    :param ttc: 当前TTC值
    :param score: 当前威胁分数
    :param commands: 当前避障指令（list或str）
    :param color: 框颜色
    :param thickness: 框线宽度
    :return: 绘制后的图像
    """
    img = img.copy()
    if len(bbox) == 5:
        x1, y1, x2, y2 = [int(b) for b in bbox[:4]]
    else:
        x1, y1, x2, y2 = [int(b) for b in bbox]
    # 框颜色根据TTC自动变色
    box_color = (0, 255, 0) if ttc > 1.0 else (0, 0, 255)
    cv2.rectangle(img, (x1, y1), (x2, y2), box_color, thickness)
    # 文字内容
    info_text = f"TTC:{ttc:.2f}  Score:{score:.2f}  Cmd:{','.join(commands) if isinstance(commands, (list, tuple)) else str(commands)}"
    (tw, th), _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.2, 1)
    cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw, y1), (0, 0, 0), -1)
    cv2.putText(img, info_text, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.2, (255, 255, 255), 1)
    return img
def render_events_with_flow_roi(evs_arr, width, height, flow_bbox, bbox, alpha=1.0):
    """
    事件可视化：bbox 外为灰色事件点；bbox 内用稠密光流HSV色相环 + 平均箭头
    :param evs_arr: (N,4) x,y,p,t
    :param flow_bbox: (h_roi,w_roi,2) 稠密光流，单位像素/帧
    :param bbox: (x1,y1,x2,y2)
    """
    out = np.zeros((height, width, 3), np.uint8)

    # 先把全事件绘制为灰色点
    if evs_arr is not None and evs_arr.size > 0:
        xs = evs_arr[:, 0].astype(np.int32)
        ys = evs_arr[:, 1].astype(np.int32)
        valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        out[ys[valid], xs[valid]] = (160, 160, 160)

    if flow_bbox is None:
        return out

    x1, y1, x2, y2 = [int(v) for v in bbox]
    roi_h = max(1, y2 - y1 + 1)
    roi_w = max(1, x2 - x1 + 1)

    # 尺寸对齐（必要时插值到 bbox 尺寸）
    fb = flow_bbox
    if fb.shape[0] != roi_h or fb.shape[1] != roi_w:
        fx = cv2.resize(fb[..., 0], (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
        fy = cv2.resize(fb[..., 1], (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
        fb = np.stack([fx, fy], axis=-1)

    vx = fb[..., 0].astype(np.float32)
    vy = fb[..., 1].astype(np.float32)
    mag, ang = cv2.cartToPolar(vx, vy)
    if mag.size == 0:
        return out

    max_mag = np.percentile(mag[mag > 0], 95) if np.any(mag > 0) else 1.0
    max_mag = max(max_mag, 1e-6)

    hsv = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)  # Hue=方向
    hsv[..., 1] = 255                                        # Saturation 固定
    hsv[..., 2] = (np.clip(mag / max_mag, 0, 1) * 255).astype(np.uint8)  # Value=幅值
    bgr_roi = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # 覆盖 bbox 区域为流场色彩
    if alpha >= 1.0:
        out[y1:y2+1, x1:x2+1] = bgr_roi
    else:
        out[y1:y2+1, x1:x2+1] = (out[y1:y2+1, x1:x2+1] * (1 - alpha) + bgr_roi * alpha).astype(np.uint8)

    # 平均箭头（起点 bbox 中心，方向/大小为平均光流）
    valid = mag > 1e-6
    if np.any(valid):
        vx_m = float(vx[valid].mean())
        vy_m = float(vy[valid].mean())
        m_m = (vx_m * vx_m + vy_m * vy_m) ** 0.5
        if m_m > 1e-6:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            length = 60.0 * (m_m / max_mag)
            ex = int(cx + vx_m / (m_m + 1e-6) * length)
            ey = int(cy + vy_m / (m_m + 1e-6) * length)
            color = flow_angle_to_color(vx_m, vy_m)
            cv2.arrowedLine(out, (cx, cy), (ex, ey), color, 2, tipLength=0.3)
            cv2.putText(out, f"avg ({vx_m:.1f},{vy_m:.1f}) mag:{m_m:.1f}",
                        (cx + 5, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 1)
    return out











def make_base_image(evs_arr, H, W, bbox):
    # 基础图：bbox外有事件为灰色(160,160,160)，其它全黑，bbox内全黑
    base = np.zeros((H, W, 3), dtype=np.uint8)
    bx1, by1, bx2, by2 = bbox
    for x, y, p, t in evs_arr:
        x = int(x); y = int(y)
        if 0 <= x < W and 0 <= y < H:
            if not (bx1 <= x <= bx2 and by1 <= y <= by2):
                base[y, x] = (160, 160, 160)
    return base

def color_events_inside_bbox(evs_arr,base_img, H, W, bbox):
    # 1) 正负事件上色：正事件(255,128,128)，负事件(128,128,255)，仅在bbox内有效，bbox外全黑
    overlay = np.zeros((H, W, 3), dtype=np.uint8)
    bx1, by1, bx2, by2 = bbox
    for x, y, p, t in evs_arr:
        x = int(x); y = int(y)
        if 0 <= x < W and 0 <= y < H and (bx1 <= x <= bx2) and (by1 <= y <= by2):
            overlay[y, x] = (255, 128, 128) if p > 0 else (128, 128, 255)
    overlay = overlay + base_img
    # 画bbox边框（可选）
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (0, 255, 255), 1)
    return overlay

def hsv_flow_inside_bbox(flow,base_img, H, W, bbox):
    # 2) HSV色相映射光流，bbox外全黑，仅在bbox内着色，并添加平均光流箭头
    # flow shape: (2, bh, bw) 
    bx1, by1, bx2, by2 = bbox
    bh = by2 - by1 + 1
    bw = bx2 - bx1 + 1
    overlay = np.zeros((H, W, 3), dtype=np.uint8)

    # 标准化 flow 到形状 (2, bh, bw)
    if flow.ndim == 3 and flow.shape[-1] == 2:
        u = flow[..., 0]
        v = flow[..., 1]

    elif flow.ndim == 3 and flow.shape[0] == 2:
        u = flow[0]
        v = -flow[1]-flow[1].mean()+1e-6

    # 计算幅值分布用于归一化
    mag = np.sqrt(u**2 + v**2)
    max_mag = np.percentile(mag, 99)

    sum_u = 0.0
    sum_v = 0.0
    count = 0

    for iy in range(bh):
        for ix in range(bw):
            uu = float(u[iy, ix])
            vv = float(v[iy, ix])
            m = (uu**2 + vv**2) ** 0.5
            if m < 1e-6:
                continue
            # HSV 映射：H=方向，S=1，V=归一化幅值
            angle = np.arctan2(vv, uu)  # [-pi, pi]
            hue = (angle + np.pi) / (2 * np.pi)
            val = np.clip(m / max_mag, 0, 1)

            hsv_pixel = np.array([hue, 1.0, val], dtype=np.float32)
            rgb_pixel = matplotlib.colors.hsv_to_rgb(hsv_pixel)
            bgr = (rgb_pixel[::-1] * 255).astype(np.uint8)

            y = by1 + iy
            x = bx1 + ix
            overlay[y, x] = bgr

            sum_u += uu
            sum_v += vv
            count += 1
    overlay = overlay+base_img
    # 平均光流箭头
    if count > 0:
        avg_u = sum_u / count
        avg_v = sum_v / count
        avg_mag = (avg_u**2 + avg_v**2) ** 0.5

        center_x = (bx1 + bx2) // 2
        center_y = (by1 + by2) // 2
        scale = max(5, (bx2 - bx1))  # 箭头长度比例

        if avg_mag > 1e-6:
            dir_x = int((avg_u / avg_mag) * scale)
            dir_y = int((avg_v / avg_mag) * scale)
        else:
            dir_x = 0
            dir_y = 0

        end_x = int(center_x + dir_x)
        end_y = int(center_y + dir_y)
        cv2.arrowedLine(
            overlay,
            (center_x, center_y),
            (end_x, end_y),
            (0, 255, 255),
            thickness=2,
            tipLength=0.3
        )

    # 画bbox边框（可选）
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (0, 255, 255), 1)
    return overlay

def tiny_arrows_inside_bbox(flow, bbox,scale=15, step=1, arrow_scale=10, arrow_thickness=1, arrow_tip_length=1, arrow_color=(0, 255, 0)):
    # 3) 细小箭头绘制：bbox外全黑，仅在bbox内，根据光流画密集小箭头
    # flow shape: (2, bh, bw)
    bx1, by1, bx2, by2 = bbox
    bh = by2 - by1 + 1
    bw = bx2 - bx1 + 1

    if flow.ndim == 3 and flow.shape[-1] == 2:
        u = flow[..., 0].astype(np.float32)
        v = flow[..., 1].astype(np.float32)
    elif flow.ndim == 3 and flow.shape[0] == 2:
        u = flow[0]
        v = -flow[1]-flow[1].mean()
    else:
        raise ValueError("flow形状不符合要求，应为(2, bh, bw)或(bh, bw, 2)")

    # 归一化幅值用于缩放
    mag = np.sqrt(u**2 + v**2)
    max_mag = np.percentile(mag, 99)
    H_big = bh * scale
    W_big = bw * scale
    overlay = np.zeros((H_big, W_big, 3), dtype=np.uint8)

    # 在bbox内每个像素或隔点画小箭头
    for iy in range(0, bh, step):
        for ix in range(0, bw, step):
            uu = float(u[iy, ix])
            vv = float(v[iy, ix])
            m = (uu**2 + vv**2) ** 0.5
            if m < 1e-6:
                continue
            mag_norm = np.clip(m / max_mag, 0, 1)
            dir_x = (uu / m) * arrow_scale * mag_norm
            dir_y = (vv / m) * arrow_scale * mag_norm

            start_x = ix * 10
            start_y = iy * 10
            end_x = int(start_x + dir_x)
            end_y = int(start_y + dir_y)

            cv2.arrowedLine(
                overlay,
                (start_x, start_y),
                (end_x, end_y),
                arrow_color,
                thickness=arrow_thickness,
                tipLength=arrow_tip_length
            )
    # 画bbox边框（可选）
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (0, 255, 255), 1)
    return overlay
def hsv_flow_cv(flow,base_img, H, W, bbox):
    # 2) HSV色相映射光流，bbox外全黑，仅在bbox内着色，并添加平均光流箭头
    # flow shape: (H, W, 2) 
    bx1, by1, bx2, by2 = bbox
    overlay = np.zeros((H, W, 3), dtype=np.uint8)

    # 标准化 flow 
    if flow.ndim == 3 and flow.shape[-1] == 2:
        u = flow[..., 0]
        v = flow[..., 1]

    elif flow.ndim == 3 and flow.shape[0] == 2:
        u = flow[0]
        v = -flow[1]-flow[1].mean()+1e-6



    # 计算幅值分布用于归一化
    mag = np.sqrt(u**2 + v**2)
    max_mag = np.percentile(mag, 99)
    angle = np.arctan2(v,u)
    hue = (angle+np.pi) / (2 * np.pi)
    val = np.clip(mag / max_mag, 0.0, 1.0)


    hsv =np.stack([hue, np.ones_like(hue),val], axis=-1)
    rgb_pixel = matplotlib.colors.hsv_to_rgb(hsv)
    rgb = (rgb_pixel[..., ::-1] * 255).astype(np.uint8)
    overlay[by1:by2+1, bx1:bx2+1, :] = rgb[by1:by2+1, bx1:bx2+1, :]
    overlay = overlay+base_img

    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (0, 255, 255), 1)
    u_bbox = u[by1:by2+1, bx1:bx2+1]
    v_bbox = v[by1:by2+1, bx1:bx2+1]
    mean_u = u_bbox.mean()
    mean_v = v_bbox.mean()
    avg_mag = (mean_u**2 + mean_v**2) ** 0.5
    center_x = (bx1 + bx2) // 2
    center_y = (by1 + by2) // 2
    scale = max(5, (bx2 - bx1))  # 箭头长度比例
    dir_x = int((mean_u / avg_mag) * scale)
    dir_y = int((mean_v / avg_mag) * scale)
    end_x = int(center_x + dir_x)
    end_y = int(center_y + dir_y)
    cv2.arrowedLine(
            overlay,
            (center_x, center_y),
            (end_x, end_y),
            (0, 255, 255),
            thickness=2,
            tipLength=0.3
        )
    info_text = f"mean_u:{mean_u:.3f}, mean_v:{mean_v:.3f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.35
    thickness = 1
    (tw, th), _ = cv2.getTextSize(info_text, font, font_scale, thickness)
    pad = 3
    top_y = max(0, by1 - th - pad*2)
    # 半透明背景提升可读性
    bg = overlay.copy()
    cv2.rectangle(bg, (bx1, top_y), (bx1 + tw + pad*2, by1), (0, 0, 0), -1)
    overlay[top_y:by1, bx1:bx1 + tw + pad*2] = cv2.addWeighted(
        bg[top_y:by1, bx1:bx1 + tw + pad*2], 0.5,
        overlay[top_y:by1, bx1:bx1 + tw + pad*2], 0.5, 0
    )
    cv2.putText(overlay, info_text, (bx1 -10* pad, by1 - pad), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return overlay
def overlay_flow_info(img, bbox, ttc, score, commands, move_type, target_size=(1920, 720)):
    """
    在光流可视化图上叠加信息（不画框，只加文字）：
    - 框上方：TTC 与 Score（按 bbox 顶边位置）
    - 左上角：commands 与 move_type
    渲染策略：先将图像上采样到 target_size，再在大图上绘制文字以保证清晰。
    """
    H, W = img.shape[:2]
    target_w, target_h = target_size

    # 上采样到窗口大小（避免小图上渲染小字号导致模糊）
    out = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

    # 将 bbox 坐标映射到上采样后的坐标
    if len(bbox) == 5:
        x1, y1, x2, y2 = [int(b) for b in bbox[:4]]
    else:
        x1, y1, x2, y2 = [int(b) for b in bbox]
    sx = target_w / float(W)
    sy = target_h / float(H)
    X1, Y1, X2, Y2 = int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)

    # 框上方文字（仅文字，不画框）
    info_text = f"TTC:{ttc:.3f}  Score:{score:.3f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale_box = 2.2    # 在大图上用正常字号
    thickness_box = 3
    (tw, th), _ = cv2.getTextSize(info_text, font, font_scale_box, thickness_box)
    pad = 6
    top_y = max(0, Y1 - th - pad*2)
    # 半透明背景条提升可读性
    bg_color = (0, 0, 0)
    overlay = out.copy()
    #cv2.rectangle(overlay, (X1, top_y), (X1 + tw + pad*2, Y1), bg_color, -1)
    alpha = 0.5
    out[top_y:Y1, X1:X1 + tw + pad*2] = cv2.addWeighted(
        overlay[top_y:Y1, X1:X1 + tw + pad*2], alpha,
        out[top_y:Y1, X1:X1 + tw + pad*2], 1 - alpha, 0
    )
    cv2.putText(out, info_text, (X1-30*pad, Y1 - pad), font, font_scale_box, (255, 255, 255), thickness_box, cv2.LINE_AA)

    # 左上角显示 commands / move_type（大图上渲染，清晰）
    cmd_text = f"Commands: {','.join(commands) if isinstance(commands, (list, tuple)) else str(commands)}"
    move_text = f"Move_Type: {move_type}"
    font_scale_hdr = 2.2
    thickness_hdr = 3
    (tw_cmd, th_cmd), _ = cv2.getTextSize(cmd_text, font, font_scale_hdr, thickness_hdr)
    (tw_move, th_move), _ = cv2.getTextSize(move_text, font, font_scale_hdr, thickness_hdr)
    box_w = max(tw_cmd, tw_move) + pad*2
    box_h = th_cmd + th_move + pad*3
    overlay2 = out.copy()
    #cv2.rectangle(overlay2, (10, 10), (10 + box_w, 10 + box_h), bg_color, -1)
    out[10:10 + box_h, 10:10 + box_w] = cv2.addWeighted(
        overlay2[10:10 + box_h, 10:10 + box_w], alpha,
        out[10:10 + box_h, 10:10 + box_w], 1 - alpha, 0
    )
    cv2.putText(out, cmd_text, (2*pad, pad*4 + th_cmd), font, font_scale_hdr, (255, 255, 0), thickness_hdr, cv2.LINE_AA)
    cv2.putText(out, move_text, (2*pad, pad*2 + th_cmd + 2*th_move), font, font_scale_hdr, (255, 255, 0), thickness_hdr, cv2.LINE_AA)

    return out

























def show_img(winname, img):
    # 创建一个可调整大小的窗口
    cv2.namedWindow(winname, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(winname, 1280, 720)
    cv2.imshow(winname, img)