import numpy as np
import argparse
import cv2
from metavision_core.event_io import EventsIterator, LiveReplayEventsIterator
from preprocess import EventPreprocessor, compute_optical_flow,events_to_cnt,compute_dense_optical_flow,is_bbox_on_edge
from vis import visualize_event_frame,show_img,draw_box_with_info,draw_grid_avg_flow,visualize_cnt_frame,generate_time_surface_with_colorbar,visualize_3d_events,visualize_event_count,visualize_avg_timestamp,render_events_with_flow_roi
from ttc_single import TTCEstimator, compute_flow_divergence
from avoid_single import generate_avoidance_command
from flow_analyze import analyze_flow,analyze_roi_flow
import time
import math
from detection import EventForegroundExtractor
import pandas as pd
from old_model import infer_flow_from_events,preload_evflownet
import matplotlib
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import torch
from vis import make_base_image,color_events_inside_bbox,hsv_flow_inside_bbox,tiny_arrows_inside_bbox,hsv_flow_cv,overlay_flow_info
from sklearn.cluster import DBSCAN
def parse_args():
    parser = argparse.ArgumentParser(description='Metavision Sparse Optical Flow Demo')
    parser.add_argument('-i', '--input-event-file', type=str, default="D:/vscode/event_drone/raw_record/21.raw",
                        help="Path to input event file (RAW or HDF5).")
    parser.add_argument('--replay_factor', type=float, default=1,
                        help="Replay Factor. >1: slow-motion, <1: speed-up.")
    parser.add_argument('--dt-step', type=int, default=10000,
                        help="Time processing step (in us), affects playback speed and visualization framerate.")
    parser.add_argument('--stc-filter-thr', type=int, default=10000,
                        help="Length of the time window for filtering (in us).")
    return parser.parse_args()

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass
# 1. 相机内参   
DOWNSAMPLE = 4  # 降采样倍数
width = 1280 // DOWNSAMPLE
height = 720 // DOWNSAMPLE
f = 3.55e-3  # 焦距，单位米
px_size = 4.86e-6  # 像素尺寸，单位
latency = 800e-6
K = np.array([
    [730.45,   0, width / 4],
    [  0, 730.45, height / 4],
    [  0,   0,        1 ]
])
snnmodel = preload_evflownet(weights_path = "weights/XLIFEVFlowNet/artifacts/model/data/model.pth",device="cuda:0")
event_frame_mode = "cnt"  # "cnt" 用计数图, "event" 用彩色事件点图
class LKConfig:
    LK_WINDOW_SIZE = (15, 15)
    LK_MAX_LEVEL = 3
    LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
cfg = LKConfig()

# 定义避障指令集
AVOID_COMMANDS = {
    "0": ["HOVER"],
    "1": ["BACK"],              # 后退
    "2": ["BACK_UP"],           # 上升
    "3": ["BACK_LEFT"],         # 左移
    "4": ["BACK_RIGHT"],        # 右移
    "5": ["BACK_DOWN"],         # 下移
    "6": ["BACK_UPLEFT"],       # 左上
    "7": ["BACK_UPRIGHT"],      # 右上
    "8": ["BACK_DOWNLEFT"],     # 左下
    "9": ["BACK_DOWNRIGHT"],    # 右下
}

args = parse_args()
start_time_us = 23000000
#start_time_us = 0
mv_iterator2 = EventsIterator(input_path=args.input_event_file, start_ts=start_time_us, delta_t=args.dt_step)
mv_iterator = mv_iterator2
#mv_iterator2.reader.seek_time(start_time_us)
#mv_iterator = LiveReplayEventsIterator(mv_iterator2, replay_factor=args.replay_factor)

EventForegroundExtractor = EventForegroundExtractor(width, height, 10000)

Preprocessor = EventPreprocessor(width, height)
ttc_estimator = TTCEstimator()
prev_cnt_img = None
ttc_list = []
score_list = []
frame_idx_list = []
bbox_area_list = []
pos_and_move_type = []
commands_list = []
pre_evs_shape_list = []
fg_evs_list = []
i = 0
saved_fg = []
saved_boxes = []
for evs in mv_iterator:
    cv2.waitKey(1)
    i += 1
    if i < 150:#310~312,155~156
        continue
    if i > 156:
        break
    if evs is None or evs.shape[0] == 0:
        black_screen = np.zeros((height, width, 3), dtype=np.uint8)
        #cv2.putText(black_screen, f"Frame: {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 1)
        show_img("original Events", black_screen)
        continue
    # evs: list of (x, y, p, t)
    evs['x'] = np.clip((evs['x'] // DOWNSAMPLE).astype(np.int32), 0, width - 1)
    evs['y'] = np.clip((evs['y'] // DOWNSAMPLE).astype(np.int32), 0, height - 1)

    #avg_img = EventForegroundExtractor.extract_foreground_by_t(evs)
    #show_img("xx",get_jet_mapped_image(avg_img))
    #    visualize_3d_events(evs)
    #show_img("cnt",visualize_event_count(evs,width,height))

    evs_arr = np.array([list(e) for e in evs])  # (N, 4)
    pre_evs_shape = evs_arr.shape[0]
    t_evs = evs_arr[-1,-1]
    event_img = visualize_event_frame(evs_arr, width, height)
    #base_timestamp = evs_arr[0, -1]
    #cv2.putText(event_img, f"Frame: {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    show_img("original Events", event_img)

    #evs_n = evs[-57600:]
    #evs_n_arr = np.array([list(e) for e in evs_n])
    #event_img_n = visualize_event_frame(evs_n_arr, width, height)
    #show_img("N Events", event_img_n)

    fg_events, bboxes, bbox_area, fg_mask = EventForegroundExtractor.extract_foreground_by_t(evs)
    bbox = bboxes[0]
    fg_arr = np.array([list(e) for e in fg_events])
    flow = infer_flow_from_events(fg_events,bboxes[0],model=snnmodel)
    flow = flow.detach().cpu()
    mask = np.zeros((flow[0].shape[1], flow[0].shape[2]), dtype=bool)
    mask[fg_events['y']-bbox[1], fg_events['x']-bbox[0]] = True
    flow_masked = flow[0] * mask[np.newaxis, ...] 

    flow_data = flow[0][:,mask].T
    full_double_mask = mask.copy()
    full_double_mask2 = mask.copy()
    flow_mag = np.linalg.norm(flow[0][:,mask], axis=0)

    eps = 0.15*flow_mag.mean()
    db = DBSCAN(eps=eps, min_samples=5).fit(flow_data)
    largest_label = np.argmax(np.bincount(db.labels_[db.labels_ != -1]))  
    cluster_mask = (db.labels_ == largest_label) 
    full_double_mask[mask] = cluster_mask
    final_flow_masked = flow[0] * full_double_mask[np.newaxis, ...]


    kmeans = KMeans(n_clusters=2, random_state=42, n_init=1).fit(flow_data)
    mag0 = np.mean(flow_mag[kmeans.labels_ == 0])
    mag1 = np.mean(flow_mag[kmeans.labels_ == 1])
    cluster_mask2 = (kmeans.labels_ == 0) if mag0 > mag1 else (kmeans.labels_ == 1)
    full_double_mask2[mask] = cluster_mask2
    final_flow_masked2 = flow[0] * full_double_mask2[np.newaxis, ...]


    fg_arr = np.array([list(e) for e in fg_events])
    bbox_area_per = bbox_area / (height * width)


    base_img = make_base_image(evs_arr,height,width,bbox)
    #print(evs.shape[0],fg_events.shape[0])
    if event_frame_mode == "cnt":
        cnt = events_to_cnt(fg_arr, width, height)
        cnt_img = visualize_cnt_frame(cnt)  # (H, W, 3) float32
        curr_cnt_img = (cnt_img * 255).astype(np.uint8)  # (H, W, 3) uint8
    else:
        curr_cnt_img = visualize_event_frame(fg_arr, width, height) # (H, W, 3) uint8
    show_img("Filtered Events", curr_cnt_img) 

    if prev_cnt_img is None:
        prev_cnt_img = curr_cnt_img.copy()
    else:
        flow_dense = compute_dense_optical_flow(prev_cnt_img, curr_cnt_img) # (H, W, 2) float32
        mask_cv = np.zeros((flow_dense.shape[0], flow_dense.shape[1]), dtype=bool)
        mask_cv[fg_events['y'], fg_events['x']] = True
        flow_dense_masked = flow_dense * mask_cv[...,np.newaxis]
        cv_hsv_img = hsv_flow_cv(flow_dense,base_img, height, width, bbox)
        cv_hsv_img_masked = hsv_flow_cv(flow_dense_masked,base_img, height, width, bbox)
        #show_img("prev_img",prev_cnt_img) 
        #show_img("curt_img",curr_cnt_img) 
        show_img("cv_hsv_img",cv_hsv_img)
        show_img("cv_hsv_img_masked",cv_hsv_img_masked)
        prev_cnt_img = curr_cnt_img.copy()

    '''
    if bboxes and len(bboxes) > 0:
        mask_in_any_box = np.zeros(evs_arr.shape[0], dtype=bool)
        for bx in bboxes:
            x1, y1, x2, y2 = bx[:4]
            mask_in_box = (evs_arr[:,0] >= x1) & (evs_arr[:,0] <= x2) & \
                          (evs_arr[:,1] >= y1) & (evs_arr[:,1] <= y2)
            mask_in_any_box |= mask_in_box
        evs_in_bboxes = evs_arr[mask_in_any_box]
    else:
        evs_in_bboxes = np.empty((0, 4), dtype=evs_arr.dtype)
    '''
    #saved_fg.append((i, evs_in_bboxes.copy()))
    #saved_boxes.append((i, bboxes))


    #fg_events = np.array([list(e) for e in fg_events]) 
    #fg_mask_vis = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
    #show_img("FG Mask", fg_mask_vis)
    
    

    base_img = make_base_image(evs_arr,height,width,bbox)
    fg_img = color_events_inside_bbox(fg_arr,base_img, height, width, bbox)
    hsv_img = hsv_flow_inside_bbox(flow[0],base_img, height, width, bbox)
    hsv_img_masked = hsv_flow_inside_bbox(flow_masked,base_img, height, width, bbox)
    dbscan_hsv_img_masked = hsv_flow_inside_bbox(final_flow_masked,base_img, height, width, bbox)
    kmeans_hsv_img_masked = hsv_flow_inside_bbox(final_flow_masked2,base_img, height, width, bbox)
    arrow_img = tiny_arrows_inside_bbox(flow[0], bbox)
    show_img("fg_img", fg_img)
    show_img("hsv_img", hsv_img)
    show_img("hsv_img_masked",hsv_img_masked)
    show_img("dbscan_hsv_img_masked",dbscan_hsv_img_masked)
    show_img("kmeans_hsv_img_masked",kmeans_hsv_img_masked)
    show_img("arrow_img", arrow_img)


    '''
    if bboxes:
        bx1, by1, bx2, by2 = bboxes[0][:4]
        vis_filtered = np.zeros((height, width, 3), np.uint8)
        vis_flow = np.zeros((height, width, 3), np.uint8)
        vis_flow_arrows = np.zeros(((by2-by1)*15, (bx2-bx1)*15, 3), np.uint8)
        max_mag = np.percentile(flow, 99)
        sum_u = 0.0  # bbox内u分量总和
        sum_v = 0.0  # bbox内v分量总和
        count = 0    # 有效光流像素数（避免除以0）

        arrow_scale = 3  # 箭头长度缩放因子（像素级，建议2~5）
        arrow_thickness = 1  # 箭身宽度（1像素足够）
        arrow_tip_length = 0.2  # 箭头头部长度（0.1~0.3，越小越精致）
        arrow_color = (0, 255, 0)  # 箭头颜色（绿色，醒目）
        # 先全部置淡灰（只在有事件的位置上色）
        for x, y, p, t in evs_arr:
            x = int(x); y = int(y)
            if 0 <= x < width and 0 <= y < height:
                if (bx1 <= x <= bx2) and (by1 <= y <= by2):
                    vis_filtered[y, x] = [255, 128, 128] if p > 0 else [128, 128, 255]
                    u = flow[0, 0, y-by1, x-bx1]
                    v = -flow[0, 1, y-by1, x-bx1]
                    mag = np.sqrt(u**2 + v**2)
                    sum_u += u
                    sum_v += v
                    count += 1
                    if mag < 1e-6:  # 幅值为0（无运动）
                        vis_flow[y, x] = [160,160,160]
                    else:
                        # 步骤3：方向映射到色相H
                        angle = np.arctan2(v, u)  # [-π, π]
                        hue = (angle + np.pi) / (2 * np.pi) 
                        
                        # 步骤4：幅值映射到饱和度S（OpenCV的S范围[0,255]）
                        mag_norm = np.clip(mag / max_mag, 0, 1)  # 归一化到[0,1]
                        sat = 1
                        val = mag_norm 
                        
                        # 步骤6：HSV转RGB
                        hsv_pixel = np.array([[[hue, sat, val]]])
                        rgb_pixel = matplotlib.colors.hsv_to_rgb(hsv_pixel)[0, 0, :3]  # 0~1浮点数
                        rgb_pixel_uint8 = (rgb_pixel * 255).astype(np.uint8)  # 转0~255
                        color_bgr = (rgb_pixel_uint8[..., ::-1])
                        

                    
                        # 步骤7：赋值给颜色图的对应像素
                        vis_flow[y, x] = color_bgr  


                        dir_x = (u / mag) * arrow_scale * mag_norm  # 箭头x方向长度
                        dir_y = (v / mag) * arrow_scale * mag_norm  # 箭头y方向长度
                        
                        # 2. 箭头起点（当前像素中心）、终点
                        start_x = (x-bx1)*10
                        start_y = (y-by1)*10
                        end_x = int(start_x + dir_x*3)
                        end_y = int(start_y + dir_y*3)
                        cv2.arrowedLine(
                        vis_flow_arrows,  # 绘制在箭头可视化图上
                        (start_x, start_y),
                        (end_x, end_y),
                        arrow_color,
                        thickness=arrow_thickness,
                        tipLength=arrow_tip_length
                        )
                else:
                    vis_filtered[y, x] = [160, 160, 160]
                    vis_flow[y, x] = [160, 160, 160]
                    #vis_flow_arrows[(y-by1), (x-bx1)] = [160, 160, 160]
        if count > 0:  # 确保有有效像素
            # 1. 计算bbox内平均光流
            avg_u = sum_u / count
            avg_v = sum_v / count
            avg_mag = np.sqrt(avg_u**2 + avg_v**2)
            
            # 2. 计算bbox中心坐标
            center_x = int((bx1 + bx2) / 2)
            center_y = int((by1 + by2) / 2)
            
            # 3. 计算箭头终点坐标（长度归一化，避免过长/过短）
            # 缩放因子：根据bbox大小调整，可自定义（比如bbox宽度的1/4）
            scale = (bx2 - bx1)  
            if avg_mag > 1e-6:  # 避免除以0
                # 归一化方向向量 + 缩放
                dir_x = (avg_u / avg_mag) * scale
                dir_y = (avg_v / avg_mag) * scale
            else:
                dir_x = 0
                dir_y = 0
            # 箭头终点（OpenCV图像坐标系：y向下为正）
            end_x = int(center_x + dir_x)
            end_y = int(center_y + dir_y)
            
            # 4. 绘制箭头（颜色选醒目色，比如黄色；线宽/箭头尺寸可自定义）
            arrow_color = (0, 255, 255)  # 黄色（和bbox框同色，易识别）
            cv2.arrowedLine(
                vis_flow,                  # 绘制在光流图上
                (center_x, center_y),      # 箭头起点（bbox中心）
                (end_x, end_y),            # 箭头终点
                arrow_color,
                thickness=2,               # 箭身宽度
                tipLength=0.3              # 箭头头部长度（0~1，越大越宽）
            )
        cv2.rectangle(vis_filtered, (bx1, by1), (bx2, by2), (0, 255, 255), 1)
        cv2.rectangle(vis_flow, (bx1, by1), (bx2, by2), (0, 255, 255), 1)
        show_img("Events In/Out BBox", vis_filtered)
        show_img("flow BBox", vis_flow)
        show_img("flow ARROWS", vis_flow_arrows)
    else:
        # 无检测框，直接淡灰显示全部事件
        vis_filtered = np.zeros((height, width, 3), np.uint8)
        vis_flow = np.zeros((height, width, 3), np.uint8)
        for x, y, p, t in evs_arr:
            x = int(x); y = int(y)
            if 0 <= x < width and 0 <= y < height:
                vis_filtered[y, x] = [160, 160, 160]
                vis_flow[y, x] = [160, 160, 160]
        show_img("Events In/Out BBox", vis_filtered)
        show_img("flow BBox", vis_flow)
    '''
    if bbox_area_per > 0.5:
        ttc_list.append(0.01)
        score_list.append(1)
        pre_evs_shape_list.append(pre_evs_shape)
        fg_evs_list.append(fg_events.shape[0])
        bbox_area_list.append((bboxes[0][2] - bboxes[0][0])*(bboxes[0][3] - bboxes[0][1]) if len(bboxes) > 0 else 0)
        frame_idx_list.append(i)
        commands_list.append(["BACK"])
        pos_and_move_type.append(("Emergency Avoidance", "Emergency Avoidance"))
        continue  # 跳过后续分析
    divergence = None
    flow_info = None
    bbox = bboxes[0][:4]
    flow_x = flow_masked[0]
    flow_x = flow_x.detach().cpu().numpy()
    flow_y = -flow_masked[1]-flow_masked[1].mean()
    flow_y = flow_y.detach().cpu().numpy()
    
    flow_info = analyze_roi_flow(flow_x, flow_y, bbox, (height, width))
    divergence = compute_flow_divergence(flow_x, flow_y, bbox, (height, width))
    ttc_estimator.update(bbox, mv_iterator.get_current_time() / 1e6, divergence if divergence is not None else None)
    ttc_value = ttc_estimator.compute_fused_ttc()
    score = 0.3*bbox_area_per + 0.6*math.exp(-10*math.log(2)*ttc_value)+0.1*(math.cos(math.pi * flow_info["deg"]/360))  
    if score >= 0.4:
        tt = time.perf_counter_ns()
        commands = generate_avoidance_command(flow_info, score)#加在这里面
        ttt = time.perf_counter_ns()
        vis_with_info = overlay_flow_info(hsv_img_masked, bbox, ttc_value, score, AVOID_COMMANDS[commands], flow_info['movement_type'])
        ttc_list.append(ttc_value)
        score_list.append(score)
        pre_evs_shape_list.append(pre_evs_shape)
        fg_evs_list.append(fg_events.shape[0])
        bbox_area_list.append((bboxes[0][2] - bboxes[0][0])*(bboxes[0][3] - bboxes[0][1]) if len(bboxes) > 0 else 0)
        frame_idx_list.append(i)
        commands_list.append(AVOID_COMMANDS[commands])
        pos_and_move_type.append((flow_info['pos'], flow_info['movement_type']))
        #continue
    else:
        vis_with_info = overlay_flow_info(hsv_img_masked, bbox, ttc_value, score, ["HOVER"], flow_info['movement_type'])
        ttc_list.append(ttc_value)
        score_list.append(score)
        pre_evs_shape_list.append(pre_evs_shape)
        fg_evs_list.append(fg_events.shape[0])
        bbox_area_list.append((bboxes[0][2] - bboxes[0][0])*(bboxes[0][3] - bboxes[0][1]) if len(bboxes) > 0 else 0)
        frame_idx_list.append(i)
        commands_list.append(["HOVER"])
        pos_and_move_type.append(("Low Score", "None"))
        #continue  # 跳过后续分析
    #在box上面标TTC——value，score
    #左上角标运动模式和避障策略
    '''
        if prev_cnt_img is not None:
            x1, y1, x2, y2 = bbox
            #flow_dense = compute_optical_flow(prev_cnt_img, curr_cnt_img, bbox)
            dynamic_pixels = fg_events[:, :2]
            flow_sparse = compute_optical_flow(prev_cnt_img, curr_cnt_img, dynamic_pixels, cfg)  # (N, 2)
            
            flow_points = []
            for idx in range(dynamic_pixels.shape[0]):
                x, y = int(dynamic_pixels[idx, 0]), int(dynamic_pixels[idx, 1])
                vx, vy = flow_sparse[idx, 0], flow_sparse[idx, 1]
                flow_points.append((x, y, vx, vy))
            flow_np_struct = np.zeros(len(flow_points), dtype=[('x', np.int32), ('y', np.int32), ('vx', np.float32), ('vy', np.float32)])
            for idx, (x, y, vx, vy) in enumerate(flow_points):
                flow_np_struct[idx] = (x, y, vx, vy)
            flow_vis = draw_grid_avg_flow(flow_vis, flow_np_struct, grid_size=32, min_count=3, arrow_len=16)
            
            # 运动分析和避障逻辑
            # 需要将稀疏光流插值到全图或bbox区域用于分析
            flow_x = np.zeros((height, width), dtype=np.float32)
            flow_y = np.zeros((height, width), dtype=np.float32)
            for pt in flow_np_struct:
                flow_x[pt["y"], pt["x"]] = pt["vx"]
                flow_y[pt["y"], pt["x"]] = pt["vy"]
            flow_info = analyze_flow(flow_x, flow_y, bbox, (height, width))
            divergence = compute_flow_divergence(flow_x, flow_y, bbox, (height, width))
            ttc_estimator.update(bbox, mv_iterator.get_current_time() / 1e6, divergence if divergence is not None else None)
            ttc_value = ttc_estimator.compute_fused_ttc()
            score = bbox_area_per + 0.4*math.exp(-2*math.log(2)*ttc_value)+0.1*(math.cos(math.pi * flow_info["deg"]/360))
            if score < 0.2 :
                # 画框（如果有bbox）并显示指令
                flow_vis = draw_box_with_info(flow_vis, bbox, ttc_value, score, ["HOVER"])
                show_img("Flow Visualization", flow_vis)

                ttc_list.append(ttc_value)
                score_list.append(score)
                pre_evs_shape_list.append(pre_evs_shape)
                fg_evs_list.append(fg_events.shape[0])
                bbox_area_list.append((bboxes[0][2] - bboxes[0][0])*(bboxes[0][3] - bboxes[0][1]) if len(bboxes) > 0 else 0)
                frame_idx_list.append(i)
                commands_list.append(["HOVER"])
                pos_and_move_type.append(("Low Score", "None"))
                continue  # 跳过后续分析
            # 计算目标框内事件的光流
            else:
                commands = generate_avoidance_command(flow_info, score)
                flow_vis = draw_box_with_info(flow_vis, bbox, ttc_value, score, commands)
                show_img("Flow Visualization", flow_vis)
                ttc_list.append(ttc_value)
                score_list.append(score)
                pre_evs_shape_list.append(pre_evs_shape)
                fg_evs_list.append(fg_events.shape[0])
                bbox_area_list.append((bboxes[0][2] - bboxes[0][0])*(bboxes[0][3] - bboxes[0][1]) if len(bboxes) > 0 else 0)
                frame_idx_list.append(i)
                commands_list.append(commands)
                pos_and_move_type.append((flow_info['pos'], flow_info['movement_type']))
        prev_cnt_img = curr_cnt_img.copy()
    '''
    show_img("commandinfo", vis_with_info)
    a=1
cv2.destroyAllWindows()

#saved_fg_arr = np.array(saved_fg, dtype=object)
#np.save("fg.npy", saved_fg_arr, allow_pickle=True)

#saved_boxes_arr = np.array(saved_boxes, dtype=object)
#pd.DataFrame(saved_boxes_arr, columns=["frame", "bboxes"]).to_excel("bboxes.xlsx", index=False)

'''
# 
df = pd.DataFrame({
    "Frame": frame_idx_list,
    "TTC": ttc_list,
    "ThreatScore": score_list,
    "BBoxArae": bbox_area_list,
    "Command": commands_list,
    "Pos_MoveType": pos_and_move_type,
    "PreEventShape": pre_evs_shape_list,
    "FgEventShape": fg_evs_list
})
df.to_csv('/home/hyy/Downloads/event_drone/output_data.csv', index=True)
'''