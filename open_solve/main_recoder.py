import numpy as np
import cv2
from get_event import EventCameraHandler
from preprocess import EventPreprocessor, compute_optical_flow,events_to_cnt,compute_dense_optical_flow,is_bbox_on_edge,remove_event_bounces
from vis import visualize_event_frame,draw_box_with_info,draw_grid_avg_flow,visualize_cnt_frame,show_img
from ttc_single import TTCEstimator
from avoid_single import generate_avoidance_command
from flow_analyze import analyze_flow
import time
import os
from socket_send import SocketSender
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
# 2.算法参数
event_frame_mode = "cnt"  # "cnt" 用计数图, "event" 用彩色事件点图
class LKConfig:
    LK_WINDOW_SIZE = (15, 15)
    LK_MAX_LEVEL = 2
    LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
cfg = LKConfig()
# 3.避障指令
AVOID_COMMANDS = {
    "0": ["HOVER"],
    "1": ["BACK"],
    "2": ["BACK_UP"],
    "3": ["UP_LEFT"],
    "4": ["UP_RIGHT"],
    "5": ["DOWN_LEFT"],
    "6": ["DOWN_RIGHT"],
}
def main():
    print("Initializing event camera handler...")
    event_handler = EventCameraHandler(input_event_file=None)  # 实时读取相机
    event_handler.open_camera()
    # === 新增：开始录制 ===
    output_dir = "raw_record"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    raw_filename = f"recording_{time.strftime('%Y%m%d_%H%M%S')}.raw"
    raw_path = os.path.join(output_dir, raw_filename)
    device = event_handler.device
    if device is not None and device.get_i_events_stream():
        print(f"Recording raw events to {raw_path}")
        device.get_i_events_stream().log_raw_data(raw_path)

    print("Getting event stream...")
    mv_iterator = event_handler.get_event_iterator(delta_t=10000, mode='delta_t')  # 每10ms处理一次事件

    Preprocessor = EventPreprocessor(width, height)
    ttc_estimator = TTCEstimator()
    prev_cnt_img = None
    print("Processing events...")
    #t0 = time.time()
    try:
        for evs in mv_iterator:
            #print("----*****-----")
            if evs is None or evs.shape[0] == 0:
                command = "0"
                #t1 = time.time()
                #print("no event",AVOID_COMMANDS[command],t1-t0)
                yield command
                continue
            evs_arr = np.stack([evs['x'], evs['y'], evs['p'], evs['t']], axis=-1)
            evs_arr[:, 0] = (evs_arr[:, 0] // DOWNSAMPLE).astype(np.int32)
            evs_arr[:, 1] = (evs_arr[:, 1] // DOWNSAMPLE).astype(np.int32)
            #print(evs_arr.shape[0])
            #if evs_arr.shape[0] >= 20000:
            #    evs_arr = remove_event_bounces(evs_arr)
            fg_events, bboxes, bbox_area = Preprocessor.extract_foreground_by_t(evs_arr)
            bbox_area_per = bbox_area / (height * width)
            if fg_events.shape[0] == 0:
                command = "0"
                #t1 = time.time()
                #print("no fgevent",AVOID_COMMANDS[command],t1-t0)
                yield command
                continue

            if event_frame_mode == "cnt":
                cnt = events_to_cnt(fg_events, width, height)
                cnt_img = visualize_cnt_frame(cnt)  # (H, W, 3) float32
                curr_cnt_img = (cnt_img * 255).astype(np.uint8)  # (H, W, 3) uint8
            else:
                curr_cnt_img = visualize_event_frame(fg_events, width, height) # (H, W, 3) uint8
            
            if bbox_area_per > 0.3:
                command = "1"
                #t1 = time.time()
                #print("too big", AVOID_COMMANDS[command],t1-t0)
                yield command
                continue  # 跳过后续分析
            
            elif bbox_area_per>4e-4:
                bbox = bboxes[0][:4]
                #on_edge = is_bbox_on_edge(bbox, (width, height))
                #if on_edge:
                #    command = "0"
                    #t1 = time.time()
                    #print("on edge",AVOID_COMMANDS[command],t1-t0)
                #    yield command
                #    continue  # 跳过后续分析
                #else:
                ttc_estimator.update(bbox, mv_iterator.get_current_time() / 1e6)
                ttc_value = ttc_estimator.compute_fused_ttc()
                score = bbox_area_per*2
                if (ttc_value > 0.3 or ttc_value < -0.1) and score < 0.15 :
                    command = "0"
                    #t1 = time.time()
                    #print("small dangerous",AVOID_COMMANDS[command],t1-t0)
                    yield command
                    continue  # 跳过后续分析
                # 计算目标框内事件的光流
                elif prev_cnt_img is not None:
                    dynamic_pixels = fg_events[:, :2]
                    flow_sparse = compute_optical_flow(prev_cnt_img, curr_cnt_img, dynamic_pixels, cfg)  # (N, 2)
                    flow_np_struct = np.zeros(len(dynamic_pixels), dtype=[('x', np.int32), ('y', np.int32), ('vx', np.float32), ('vy', np.float32)])
                    for idx in range(dynamic_pixels.shape[0]):
                        x, y = int(dynamic_pixels[idx, 0]), int(dynamic_pixels[idx, 1])
                        vx, vy = flow_sparse[idx, 0], flow_sparse[idx, 1]
                        flow_np_struct[idx] = (x, y, vx, vy)
                    flow_x = np.zeros((height, width), dtype=np.float32)
                    flow_y = np.zeros((height, width), dtype=np.float32)
                    for pt in flow_np_struct:
                        flow_x[pt["y"], pt["x"]] = pt["vx"]
                        flow_y[pt["y"], pt["x"]] = pt["vy"]
                    flow_info = analyze_flow(flow_x, flow_y, bbox, (height, width))
                    command = generate_avoidance_command(flow_info, ttc_value, score)
                    #t1= time.time()
                    #print(flow_info['pos'],flow_info['movement_type'],AVOID_COMMANDS[command],t1-t0)
                    #print(ttc_value,score)
                prev_cnt_img = curr_cnt_img.copy()
                yield command
                continue
            else:
                command = "0"
                #t1 = time.time()
                #print("too small",AVOID_COMMANDS[command],t1-t0)
                yield command
                continue
    finally:
        # === 新增：停止录制 ===
        if device is not None and device.get_i_events_stream():
            print("Stopping raw recording...")
            device.get_i_events_stream().stop_log_raw_data()
        print("Program finished.")
if __name__ == "__main__":
    #main()
    sender = SocketSender()
    try:
        for command in main():
            # 1. 你的算法计算（10ms内完成）
            #start_time = time.time()
            # 2. 发送数字
            sender.send_number(command)
    except KeyboardInterrupt:
        sender.stop()