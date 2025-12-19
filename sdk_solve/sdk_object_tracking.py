import numpy as np
from metavision_sdk_analytics import TrackingAlgorithm, TrackingConfig, draw_tracking_results
from metavision_sdk_core import RollingEventBufferConfig, RollingEventCDBuffer, BaseFrameGenerationAlgorithm

class SDKObjectTracker:
    def __init__(
        self,
        width,
        height,
        min_size=50,
        max_size=800000,
        buffer_us=10000
    ):
        self.tracking_config = TrackingConfig()
        self.tracking_algo = TrackingAlgorithm(sensor_width=width, sensor_height=height, tracking_config=self.tracking_config)
        self.tracking_algo.min_size = min_size
        self.tracking_algo.max_size = max_size
        self.tracking_results = self.tracking_algo.get_empty_output_buffer()
        self.buffer_config = RollingEventBufferConfig.make_n_us(buffer_us)
        self.rolling_buffer = RollingEventCDBuffer(self.buffer_config)

    def track_and_draw(self, events_struct, output_img):
        """
        输入结构化事件流，返回绘制了目标框的 output_img
        events_struct: numpy结构化数组，字段 x, y, p, t
        output_img: 原始帧（会被覆盖绘制）
        返回: tracking_results, output_img
        """
        self.rolling_buffer.insert_events(events_struct)
        self.tracking_algo.process_events(self.rolling_buffer, self.tracking_results)
        BaseFrameGenerationAlgorithm.generate_frame(self.rolling_buffer, output_img)
        # 使用最后一个事件的时间戳作为当前帧时间
        if events_struct.shape[0] > 0:
            last_t = events_struct['t'][-1]
        else:
            last_t = 0
        draw_tracking_results(last_t, self.tracking_results, output_img)
        return self.tracking_results, output_img