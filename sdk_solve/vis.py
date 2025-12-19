import cv2
import numpy as np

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

def show_img(winname, img):
    # 创建一个可调整大小的窗口
    cv2.namedWindow(winname, cv2.WINDOW_NORMAL)
    cv2.imshow(winname, img)