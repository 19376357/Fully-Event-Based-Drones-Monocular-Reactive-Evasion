import numpy as np
import argparse
import cv2
from metavision_core.event_io import EventsIterator, LiveReplayEventsIterator
from preprocess import EventPreprocessor,is_bbox_on_edge
from vis import visualize_event_frame,show_img,draw_box_with_info,draw_grid_avg_flow,visualize_cnt_frame,draw_hsv_arrows
from ttc_single import TTCEstimator, compute_flow_divergence
from avoid_single import generate_avoidance_command
from flow_analyze import analyze_flow
import time

from metavision_sdk_core import OnDemandFrameGenerationAlgorithm
from metavision_sdk_cv import SparseOpticalFlowAlgorithm, SparseOpticalFlowConfigPreset, \
    SparseFlowFrameGeneratorAlgorithm, SpatioTemporalContrastAlgorithm
from sdk_object_tracking import SDKObjectTracker
from sdk_optical_flow import SDKOpticalFlow
def parse_args():
    parser = argparse.ArgumentParser(description='Metavision Sparse Optical Flow Demo')
    parser.add_argument('-i', '--input-event-file', type=str, default="/home/hyy/Downloads/event_drone/raw_record/111.raw",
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

args = parse_args()
mv_iterator2 = EventsIterator(input_path=args.input_event_file, delta_t=args.dt_step)
mv_iterator = LiveReplayEventsIterator(mv_iterator2, replay_factor=args.replay_factor)

event_frame_gen = OnDemandFrameGenerationAlgorithm(width, height, args.dt_step)
stc_filter = SpatioTemporalContrastAlgorithm(width, height, args.stc_filter_thr, True)
events_buf = SpatioTemporalContrastAlgorithm.get_empty_output_buffer()
sdk_tracker = SDKObjectTracker(width, height, min_size=50, max_size=25000, buffer_us=10000)
sdk_flow = SDKOpticalFlow(width, height)
output_img = np.zeros((height, width, 3), np.uint8)



Preprocessor = EventPreprocessor(width, height)
ttc_estimator = TTCEstimator()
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



    if bbox_area_per > 0.25:
        bbox = bboxes[0][:4]
        # 画框（如果有bbox）并显示指令
        ttc_list.append(0.01)
        score_list.append(100)
        bbox_len_list.append(bboxes[0][2] - bboxes[0][0] if len(bboxes) > 0 else 0)
        frame_idx_list.append(i)
        commands_list.append(["BACK"])
        pos_and_move_type.append(("CENTER", "FRONT_APPROACH"))
        continue  # 跳过后续分析
    
    elif bbox_area_per>4e-4:
        bbox = bboxes[0][:4]
        on_edge = is_bbox_on_edge(bbox, (width, height))
        if on_edge:
            ttc_list.append(0.01)
            score_list.append(100)
            bbox_len_list.append(bboxes[0][2] - bboxes[0][0] if len(bboxes) > 0 else 0)
            frame_idx_list.append(i)
            commands_list.append(["BACK"])
            pos_and_move_type.append(("ANY", "ON_EDGE"))
            continue  # 跳过后续分析
        else:
            ttc_estimator.update(bbox, mv_iterator.get_current_time() / 1e6)
            ttc_value = ttc_estimator.compute_fused_ttc()
            score = bbox_area_per*2
            if (ttc_value > 0.5 or ttc_value < -0.1) and score < 0.15 :
                ttc_list.append(ttc_value)
                score_list.append(score)
                bbox_len_list.append(bboxes[0][2] - bboxes[0][0] if len(bboxes) > 0 else 0)
                frame_idx_list.append(i)
                commands_list.append(["HOVER"])
                pos_and_move_type.append(("ANY", "HOVER"))
                continue  # 跳过后续分析
            # 计算目标框内事件的光流
            else:
                x1, y1, x2, y2 = bbox
                flow_info = analyze_flow(sparse_dense_flow[..., 0], sparse_dense_flow[..., 1], bbox, (height, width))
                divergence = compute_flow_divergence(sparse_dense_flow[..., 0], sparse_dense_flow[..., 1], bbox, (height, width))
                commands = generate_avoidance_command(flow_info, ttc_value, score)
                ttc_list.append(ttc_value)
                score_list.append(score)
                bbox_len_list.append(bbox[3] - bbox[1])
                frame_idx_list.append(i)
                commands_list.append(commands)
                pos_and_move_type.append((flow_info['pos'], flow_info['movement_type']))
    else:
        ttc_list.append(float('inf'))
        score_list.append(0)
        bbox_len_list.append(0)
        frame_idx_list.append(i)
        commands_list.append(["HOVER"])
        pos_and_move_type.append(("NONE", "NONE"))
        continue
cv2.destroyAllWindows()

