import numpy as np
from metavision_sdk_cv import (
    SparseOpticalFlowAlgorithm, SparseOpticalFlowConfigPreset,
    PlaneFittingFlowAlgorithm, TimeGradientFlowAlgorithm, TripletMatchingFlowAlgorithm
)

class SDKOpticalFlow:
    """
    preset 可选项（SparseOpticalFlowConfigPreset）:
        - SparseOpticalFlowConfigPreset.FastObjects
        - SparseOpticalFlowConfigPreset.HighAccuracy
        - SparseOpticalFlowConfigPreset.LowLatency
        - SparseOpticalFlowConfigPreset.Default

    dense_type 可选项:
        - "PlaneFitting"
        - "TimeGradient"
        - "TripletMatching"
    """
    def __init__(self, width, height,
                 preset=SparseOpticalFlowConfigPreset.FastObjects,
                 dense_type="TripletMatching",
                 receptive_field_radius=3,
                 min_flow=10.,
                 max_flow=1000.):
        self.width = width
        self.height = height
        self.preset = preset

        # 稀疏光流
        self.flow_algo = SparseOpticalFlowAlgorithm(width, height, preset)
        self.flow_buffer = SparseOpticalFlowAlgorithm.get_empty_output_buffer()

        # 稠密光流
        self.dense_type = dense_type
        if dense_type == "PlaneFitting":
            radius = int(receptive_field_radius)
            self.dense_algo = PlaneFittingFlowAlgorithm(width, height, radius, -1)
            self.dense_buffer = PlaneFittingFlowAlgorithm.get_empty_output_buffer()
        elif dense_type == "TimeGradient":
            radius = int(receptive_field_radius)
            self.dense_algo = TimeGradientFlowAlgorithm(width, height, radius, min_flow, 2)
            self.dense_buffer = TimeGradientFlowAlgorithm.get_empty_output_buffer()
        else:
            radius = 0.5 * receptive_field_radius
            self.dense_algo = TripletMatchingFlowAlgorithm(width, height, radius, min_flow, max_flow)
            self.dense_buffer = TripletMatchingFlowAlgorithm.get_empty_output_buffer()
    def compute_sparse_flow(self, events_buf):
        self.flow_algo.process_events(events_buf, self.flow_buffer)
        flow_np = self.flow_buffer.numpy()
        dense_flow = np.zeros((self.height, self.width, 2), np.float32)
        if flow_np.shape[0] > 0:
            xs = flow_np["x"].astype(np.int32)
            ys = flow_np["y"].astype(np.int32)
            vxs = flow_np["vx"].astype(np.float32)
            vys = flow_np["vy"].astype(np.float32)
            dense_flow[ys, xs, 0] = vxs
            dense_flow[ys, xs, 1] = vys
        return flow_np, dense_flow

    def compute_dense_flow(self, events_buf):
        self.dense_algo.process_events(events_buf, self.dense_buffer)
        flow_np = self.dense_buffer.numpy()
        dense_flow = np.zeros((self.height, self.width, 2), np.float32)
        if flow_np.shape[0] > 0:
            xs = flow_np["x"].astype(np.int32)
            ys = flow_np["y"].astype(np.int32)
            vxs = flow_np["vx"].astype(np.float32)
            vys = flow_np["vy"].astype(np.float32)
            dense_flow[ys, xs, 0] = vxs
            dense_flow[ys, xs, 1] = vys
        return flow_np, dense_flow