import numpy as np
import argparse
import cv2
from get_event import EventCameraHandler
from preprocess import EventPreprocessor,is_bbox_on_edge
from vis import visualize_event_frame,show_img,draw_box_with_info,draw_grid_avg_flow,visualize_cnt_frame,draw_hsv_arrows
from ttc_single import TTCEstimator, compute_flow_divergence
from avoid_single import generate_avoidance_command
from flow_analyze import analyze_flow
import time
import os
from metavision_sdk_core import OnDemandFrameGenerationAlgorithm
from metavision_sdk_cv import SparseOpticalFlowAlgorithm, SparseOpticalFlowConfigPreset, \
    SparseFlowFrameGeneratorAlgorithm, SpatioTemporalContrastAlgorithm
from sdk_object_tracking import SDKObjectTracker
from sdk_optical_flow import SDKOpticalFlow
from socket_send import SocketSender

def parse_args():
    parser = argparse.ArgumentParser(description='Metavision Sparse Optical Flow Demo')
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
args = parse_args()
event_frame_gen = OnDemandFrameGenerationAlgorithm(width, height, args.dt_step)
stc_filter = SpatioTemporalContrastAlgorithm(width, height, args.stc_filter_thr, True)
events_buf = SpatioTemporalContrastAlgorithm.get_empty_output_buffer()
sdk_tracker = SDKObjectTracker(width, height, min_size=50, max_size=25000, buffer_us=10000)
sdk_flow = SDKOpticalFlow(width, height)
output_img = np.zeros((height, width, 3), np.uint8)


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
    output_dir = "raw_record_sdk"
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
    print("Processing events...")
    #t0 = time.time()
    try:
        for evs in mv_iterator:
            print("----*****-----")
            if evs is None or evs.shape[0] == 0:
                command = "0"
                #t1 = time.time()
                #print("no event",AVOID_COMMANDS[command],t1-t0)
                yield command
                continue
            evs_arr = np.stack([evs['x'], evs['y'], evs['p'], evs['t']], axis=-1)
            evs_arr[:, 0] = (evs_arr[:, 0] // DOWNSAMPLE).astype(np.int32)
            evs_arr[:, 1] = (evs_arr[:, 1] // DOWNSAMPLE).astype(np.int32)
            fg_events= Preprocessor.preextrat(evs_arr)

            compensated_events_struct = np.zeros(fg_events.shape[0], dtype=[('x', 'i4'), ('y', 'i4'), ('p', 'i1'), ('t', 'u8')])
            compensated_events_struct['x'] = fg_events[:, 0]
            compensated_events_struct['y'] = fg_events[:, 1]
            compensated_events_struct['p'] = fg_events[:, 2]
            compensated_events_struct['t'] = fg_events[:, 3]

            # 4. 时空对比度滤波、事件帧生成
            stc_filter.process_events(compensated_events_struct, events_buf)
            event_frame_gen.process_events(events_buf)
            event_frame_gen.generate(mv_iterator.get_current_time(), output_img)
            event_img = visualize_event_frame(fg_events, width, height)
            show_img("Compensated Events", event_img)

            # 5. 目标跟踪与可视化
            tracking_results, tracking_img = sdk_tracker.track_and_draw(compensated_events_struct, output_img.copy())
            show_img("Event Tracking", tracking_img)

            if tracking_results is not None and tracking_results.numpy().shape[0]!=0:
                obj = tracking_results.numpy()[0]
                bboxes = [(int(obj["x"]), int(obj["y"]), int(obj["x"])+int(obj["width_"]), int(obj["y"])+int(obj["height_"]), 0)]
                x1,y1,x2,y2 = bbox[0][:4]
                
                mask =(compensated_events_struct["x"]>=x1) & (compensated_events_struct["x"]<=x2) & (compensated_events_struct["y"]>=y1) & (compensated_events_struct["y"]<=y2)

                compensated_events_struct2 = compensated_events_struct[mask]
                bbox_area = int(obj["width_"])*int(obj["height_"])
            else:
                bboxes = []
                bbox_area = 0
                compensated_events_struct2 = None
                
            bbox_area_per = bbox_area / (height * width)


            # 4. 时空对比度滤波、事件帧生成
            #events_buf = SpatioTemporalContrastAlgorithm.get_empty_output_buffer()
            #stc_filter.process_events(compensated_events_struct2, events_buf)
            #event_frame_gen.process_events(events_buf)
            #event_frame_gen.generate(mv_iterator.get_current_time(), output_img)
            #event_img = visualize_event_frame(fg_events, width, height)
            #show_img("Compensated Events", event_img)


            #光流计算
            sparse_flow_np, sparse_dense_flow = sdk_flow.compute_sparse_flow(events_buf)
            arrow_img_sparse = event_img.copy()
            arrow_img_sparse = draw_hsv_arrows(arrow_img_sparse, sparse_flow_np, arrow_len=18, step=1)
            show_img("Sparse HSV Arrow", arrow_img_sparse)

            fg_events, bboxes, bbox_area = Preprocessor.extract_foreground_by_t(evs_arr)
            bbox_area_per = bbox_area / (height * width)

            if fg_events.shape[0] == 0:
                command = "0"
                #t1 = time.time()
                #print("no fgevent",AVOID_COMMANDS[command],t1-t0)
                yield command
                continue
            
            if bbox_area_per > 0.25:
                command = "1"
                #t1 = time.time()
                #print("too big", AVOID_COMMANDS[command],t1-t0)
                yield command
                continue  # 跳过后续分析
            
            elif bbox_area_per>4e-4:
                bbox = bboxes[0][:4]
                on_edge = is_bbox_on_edge(bbox, (width, height))
                if on_edge:
                    command = "0"
                    #t1 = time.time()
                    #print("on edge",AVOID_COMMANDS[command],t1-t0)
                    yield command
                    continue  # 跳过后续分析
                else:
                    ttc_estimator.update(bbox, mv_iterator.get_current_time() / 1e6)
                    ttc_value = ttc_estimator.compute_fused_ttc()
                    score = bbox_area_per*2
                    if (ttc_value > 0.5 or ttc_value < -0.1) and score < 0.15 :
                        command = "0"
                        #t1 = time.time()
                        #print("small dangerous",AVOID_COMMANDS[command],t1-t0)
                        yield command
                        continue  # 跳过后续分析
                    # 计算目标框内事件的光流
                    else:
                        flow_info = analyze_flow(sparse_dense_flow[..., 0], sparse_dense_flow[..., 1], bbox, (height, width))
                        divergence = compute_flow_divergence(sparse_dense_flow[..., 0], sparse_dense_flow[..., 1], bbox, (height, width))
                        command = generate_avoidance_command(flow_info, ttc_value, score)
                        #t1= time.time()
                        #print(flow_info['pos'],flow_info['movement_type'],AVOID_COMMANDS[command],t1-t0)
                        #print(ttc_value,score)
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