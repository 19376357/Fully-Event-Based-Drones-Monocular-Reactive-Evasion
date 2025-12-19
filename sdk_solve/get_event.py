from metavision_core.event_io.raw_reader import initiate_device
from metavision_core.event_io import EventsIterator
from metavision_hal import DeviceConfig, DeviceDiscovery
import os

class EventCameraHandler:
    def __init__(self, input_event_file=None):
        self.input_event_file = input_event_file
        self.device = None

    def open_camera(self):
        if self.input_event_file:
            print(f"Reading events from file: {self.input_event_file}")
            self.device = None
        else:
            device_config = DeviceConfig()
            device_config.enable_biases_range_check_bypass(True)
            self.device = DeviceDiscovery.open("", device_config)
            # 可选：设置bias
            biases = self.device.get_i_ll_biases()
            biases.set("bias_diff_off", 45)
            biases.set("bias_diff_on", 50)
            biases.set("bias_fo",40)
            biases.set("bias_hpf", 60)
            biases.set("bias_refr", 10)
            print("Set biases:", biases.get_all_biases())

    def get_event_iterator(self, 
                          delta_t=10000, 
                          n_events=10000, 
                          mode='delta_t', 
                          relative_timestamps=False,
                          start_ts=0,
                          max_duration=None):
        """
        获取事件流迭代器
        :param delta_t: 每帧时间长度（微秒）
        :param n_events: 每帧事件数
        :param mode: 'delta_t'（按时间切片）或 'n_events'（按事件数切片）
        :param relative_timestamps: 是否输出相对时间戳
        :param start_ts: 起始时间戳（微秒）
        :param max_duration: 最大持续时间（秒）
        """
        kwargs = dict(
            start_ts=start_ts,
            mode=mode,
            delta_t=delta_t,
            n_events=n_events,
            max_duration=max_duration,
            relative_timestamps=relative_timestamps
        )
        if self.input_event_file:
            mv_iterator = EventsIterator(self.input_event_file, **kwargs)
        else:
            mv_iterator = EventsIterator.from_device(device=self.device, **kwargs)
        return mv_iterator

    def start_recording(self, output_dir="", raw_filename=None):
        """
        直接录制为RAW格式，直到手动停止（Ctrl+C）。
        :param output_dir: 输出目录
        :param raw_filename: 保存的RAW文件名
        """
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        if raw_filename is None:
            raw_filename = f"recording_{time.strftime('%Y%m%d_%H%M%S')}.raw"
        raw_path = os.path.join(output_dir, raw_filename) if output_dir else raw_filename
        print(f"开始录制事件流到 {raw_path}，按 Ctrl+C 停止...")
        try:
            # 开始录制
            self.device.get_i_events_stream().log_raw_data(raw_path)
            # 持续等待直到手动停止
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("录制已手动停止。")
            # 停止录制
            self.device.get_i_events_stream().stop_log_raw_data()