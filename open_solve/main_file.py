import numpy as np
import argparse
import cv2
from metavision_core.event_io import EventsIterator, LiveReplayEventsIterator
from preprocess import EventPreprocessor, compute_optical_flow,events_to_cnt,compute_dense_optical_flow,is_bbox_on_edge
from vis import visualize_event_frame,show_img,draw_box_with_info,draw_grid_avg_flow,visualize_cnt_frame
from ttc_single import TTCEstimator, compute_flow_divergence
from avoid_single import generate_avoidance_command
from flow_analyze import analyze_flow
import time
def parse_args():
    parser = argparse.ArgumentParser(description='Metavision Sparse Optical Flow Demo')
    parser.add_argument('-i', '--input-event-file', type=str, default="D:/vscode/event_drone/raw_record/recording_20250928_053614.raw",
                        help="Path to input event file (RAW or HDF5).")
    parser.add_argument('--replay_factor', type=float, default=5,
                        help="Replay Factor. >1: slow-motion, <1: speed-up.")
    parser.add_argument('--dt-step', type=int, default=10000,
                        help="Time processing step (in us), affects playback speed and visualization framerate.")
    parser.add_argument('--stc-filter-thr', type=int, default=40000,
                        help="Length of the time window for filtering (in us).")
    return parser.parse_args()


# 1. 相机内参
DOWNSAMPLE = 4  # 降采样倍数
width = 1280 // DOWNSAMPLE
height = 720 // DOWNSAMPLE
f = 3.55e-3  # 焦距，单位米
px_size = 4.86e-6  # 像素尺寸，单位
latency = 800e-6
K = np.array([
    [730.45,   0, width / 2],
    [  0, 730.45, height / 2],
    [  0,   0,        1 ]
])
event_frame_mode = "cnt"  # "cnt" 用计数图, "event" 用彩色事件点图
class LKConfig:
    LK_WINDOW_SIZE = (15, 15)
    LK_MAX_LEVEL = 3
    LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
cfg = LKConfig()

args = parse_args()
mv_iterator2 = EventsIterator(input_path=args.input_event_file, delta_t=args.dt_step)
mv_iterator = LiveReplayEventsIterator(mv_iterator2, replay_factor=args.replay_factor)


Preprocessor = EventPreprocessor(width, height)
ttc_estimator = TTCEstimator()
prev_cnt_img = None
ttc_list = []
score_list = []
frame_idx_list = []
bbox_len_list = []
pos_and_move_type = []
commands_list = []
i = 0
for evs in mv_iterator:
    cv2.waitKey(1)
    i += 1
    if evs is None or evs.shape[0] == 0:
        continue
    # evs: list of (x, y, p, t)
    
    evs_arr = np.array([list(e) for e in evs])  # (N, 4)
    print("shape",evs_arr.shape[0])
    evs_arr[:, 0] = (evs_arr[:, 0] // DOWNSAMPLE).astype(np.int32)
    evs_arr[:, 1] = (evs_arr[:, 1] // DOWNSAMPLE).astype(np.int32)
    event_img = visualize_event_frame(evs_arr, width, height)
    show_img("original Events", event_img)
    fg_events, bboxes, bbox_area = Preprocessor.extract_foreground_by_t(evs_arr)
    bbox_area_per = bbox_area / (height * width)
    
    if event_frame_mode == "cnt":
        cnt = events_to_cnt(fg_events, width, height)
        cnt_img = visualize_cnt_frame(cnt)  # (H, W, 3) float32
        curr_cnt_img = (cnt_img * 255).astype(np.uint8)  # (H, W, 3) uint8
    else:
        curr_cnt_img = visualize_event_frame(fg_events, width, height) # (H, W, 3) uint8
    #show_img("Filtered Events", curr_cnt_img) 

    if bbox_area_per > 0.5:
        bbox = bboxes[0][:4]
        flow_vis = curr_cnt_img.copy()
        # 画框（如果有bbox）并显示指令 
        flow_vis = draw_box_with_info(flow_vis, bbox, 0.01, 1, ["BACK"])
        show_img("Flow Visualization", flow_vis)
        ttc_list.append(0.01)
        score_list.append(1)
        bbox_len_list.append(bboxes[0][2] - bboxes[0][0] if len(bboxes) > 0 else 0)
        frame_idx_list.append(i)
        commands_list.append(["BACK"])
        pos_and_move_type.append(("Emergency Avoidance", "Emergency Avoidance"))
        continue  # 跳过后续分析
    
    elif bbox_area_per>4e-4:
        bbox = bboxes[0][:4]
        on_edge = is_bbox_on_edge(bbox, (width, height))
        if on_edge and bbox_area_per>1:
            flow_vis = curr_cnt_img.copy()
            # 画框（如果有bbox）并显示指令
            flow_vis = draw_box_with_info(flow_vis, bbox, 0.01, 1, ["BACK"])
            show_img("Flow Visualization", flow_vis)
            ttc_list.append(0.01)
            score_list.append(1)
            bbox_len_list.append(bboxes[0][2] - bboxes[0][0] if len(bboxes) > 0 else 0)
            frame_idx_list.append(i)
            commands_list.append(["BACK"])
            pos_and_move_type.append(("ANY", "ON_EDGE"))
            continue  # 跳过后续分析
        else:
            ttc_estimator.update(bbox, mv_iterator.get_current_time() / 1e6)
            ttc_value = ttc_estimator.compute_fused_ttc()


            

            score = bbox_area_per*2
            #score = bbox_area_per + 0.4*math.exp(-2*math.log(2)*ttc_value)+0.1*(1 if on_edge else 0)
            if (ttc_value > 0.3 or ttc_value < -0.1) and score < 0.15 :
                flow_vis = curr_cnt_img.copy()
                # 画框（如果有bbox）并显示指令
                flow_vis = draw_box_with_info(flow_vis, bbox, ttc_value, score, ["HOVER"])
                show_img("Flow Visualization", flow_vis)
                ttc_list.append(ttc_value)
                score_list.append(score)
                bbox_len_list.append(bboxes[0][2] - bboxes[0][0] if len(bboxes) > 0 else 0)
                frame_idx_list.append(i)
                commands_list.append(["HOVER"])
                pos_and_move_type.append(("ANY", "HOVER"))
                continue  # 跳过后续分析
            # 计算目标框内事件的光流
            elif prev_cnt_img is not None:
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

                flow_vis = curr_cnt_img.copy()
                flow_vis = draw_grid_avg_flow(flow_vis, flow_np_struct, grid_size=32, min_count=3, arrow_len=16)
                
                # 运动分析和避障逻辑
                # 需要将稀疏光流插值到全图或bbox区域用于分析
                flow_x = np.zeros((height, width), dtype=np.float32)
                flow_y = np.zeros((height, width), dtype=np.float32)
                for pt in flow_np_struct:
                    flow_x[pt["y"], pt["x"]] = pt["vx"]
                    flow_y[pt["y"], pt["x"]] = pt["vy"]
                flow_info = analyze_flow(flow_x, flow_y, bbox, (height, width))
                # divergence = compute_flow_divergence(flow_x, flow_y, bbox, (height, width))
                
                commands = generate_avoidance_command(flow_info, ttc_value, score)
                flow_vis = draw_box_with_info(flow_vis, bbox, ttc_value, score, commands)
                show_img("Flow Visualization", flow_vis)
                ttc_list.append(ttc_value)
                score_list.append(score)
                bbox_len_list.append(bbox[3] - bbox[1])
                frame_idx_list.append(i)
                commands_list.append(commands)
                pos_and_move_type.append((flow_info['pos'], flow_info['movement_type']))
            prev_cnt_img = curr_cnt_img.copy()
    else:
        ttc_list.append(float('inf'))
        score_list.append(0)
        bbox_len_list.append(0)
        frame_idx_list.append(i)
        commands_list.append(["HOVER"])
        pos_and_move_type.append(("NONE", "NONE"))
        continue
cv2.destroyAllWindows()

import pandas as pd

# 在循环结束后添加如下代码
df = pd.DataFrame({
    "Frame": frame_idx_list,
    "TTC": ttc_list,
    "ThreatScore": score_list,
    "BBoxLen": bbox_len_list,
    "Command": commands_list,
    "Pos_MoveType": pos_and_move_type
})
df.to_csv('/home/hyy/Downloads/event_drone/output_data.csv', index=True)