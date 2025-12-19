import os
import numpy as np
import torch
from models.model import XLIFRecEVFlowNet,SpikingRecEVFlowNet,PLIFRecEVFlowNet
import time
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

def preload_evflownet(
    weights_path,
    device=None,
    encoding="cnt",
    round_encoding=False,
    norm_input=False,
    num_bins=2,
    base_num_channels=32,
    kernel_size=3,
    activations=("arctanspike", "arctanspike"),
    mask_output=True,
    spiking_neuron=None,
):
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model_cfg = {
        "name": "XLIFRecEVFlowNet",
        "encoding": encoding,
        "round_encoding": round_encoding,
        "norm_input": norm_input,
        "num_bins": num_bins,
        "base_num_channels": base_num_channels,
        "kernel_size": kernel_size,
        "activations": list(activations),
        "mask_output": mask_output,
        "spiking_neuron": spiking_neuron,
    }
    model = XLIFRecEVFlowNet(model_cfg).to(device)
    state = torch.load(weights_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model" in state:
        model.load_state_dict(state["model"])
    elif isinstance(state, dict):
        model.load_state_dict(state)
    else:
        model.load_state_dict(state.state_dict())
    model.eval()
    # 输入/权重改为 channels-last；CUDA 上可用半精度
    model.to(memory_format=torch.channels_last)
    if device == torch.device("cuda:0"):
        model.half()
        try:
            model = torch.compile(model, mode="reduce-overhead")  # PyTorch 2.x
        except Exception:
            pass
    return model



def remap_256_to_events(flow_256, h, w):
    # 仅去填充，不做缩放或流值缩放
    flow_valid = flow_256[..., :h+1, :w+1]  # [1,2,Hsrc,Wsrc]
    return flow_valid


def encode_events_cnt_voxel_fast(events, x_min, y_min, H, W):
    # 先验：
    # - events['x'], events['y'] 为整型且已在 [0,W-1]/[0,H-1] 范围内（减去 x_min/y_min 后）
    # - events['p'] ∈ {0,1} 或 {1,-1}（此处按 {0,1} 输入，统一转 {1,-1}）
    # - events['t'] 单调递增，float32
    # - num_bins == 2
    # - 不需要任何健壮性处理

    xs = events['x'] - x_min
    ys = events['y'] - y_min
    ps = events['p'] * 2 - 1
    t0 = events['t'][0]
    t1 = events['t'][-1]
    ts = (events['t'] - t0) / (t1 - t0)  # [0,1]

    # 零拷贝转换（若已是 torch，则直接用）：
    if isinstance(xs, np.ndarray):
        xs = torch.from_numpy(xs.astype(np.int64, copy=False))
        ys = torch.from_numpy(ys.astype(np.int64, copy=False))
        ps = torch.from_numpy(ps.astype(np.float32, copy=False))
        ts = torch.from_numpy(ts.astype(np.float32, copy=False))
    else:
        xs = xs.long()
        ys = ys.long()
        ps = ps.float()
        ts = ts.float()

    # cnt 通道（正/负极性分别累加）
    img_pos = torch.zeros((H, W), dtype=ps.dtype)
    img_neg = torch.zeros((H, W), dtype=ps.dtype)
    flat = ys * W + xs
    mask_pos = (ps > 0)
    img_pos.view(-1).scatter_add_(0, flat[mask_pos], ps[mask_pos])
    img_neg.view(-1).scatter_add_(0, flat[~mask_pos], ps[~mask_pos])
    event_cnt = torch.stack([img_pos, img_neg])

    # voxel 两个分箱：线性插值权重
    w0 = 1.0 - ts
    w1 = ts
    img0 = torch.zeros((H, W), dtype=ps.dtype)
    img1 = torch.zeros((H, W), dtype=ps.dtype)
    img0.view(-1).scatter_add_(0, flat, ps * w0)
    img1.view(-1).scatter_add_(0, flat, ps * w1)
    event_voxel = torch.stack([img0, img1])

    return event_cnt, event_voxel



def encode_events_cnt_voxel(events,x_min,y_min, H, W,num_bins=2):
    t1 = time.perf_counter_ns()
    xs = events['x']- x_min
    ys = events['y']- y_min
    ps = events['p']*2-1
    ts = (events['t']-events['t'][0])/(events['t'][-1]-events['t'][0])
    t2 = time.perf_counter_ns()
    xs = torch.as_tensor(xs, dtype=torch.long)
    ys = torch.as_tensor(ys, dtype=torch.long)
    ps = torch.as_tensor(ps, dtype=torch.float32)
    ts = torch.as_tensor(ts, dtype=torch.float32)
    event_cnt = events_to_channels(xs, ys, ps, H, W)
    event_voxel = events_to_voxel(xs, ys, ts, ps, num_bins,H,W)
    return event_cnt, event_voxel
def events_to_channels(xs, ys, ps, H,W):
    assert len(xs) == len(ys) == len(ps)
    mask_pos = ps.clone()
    mask_neg = ps.clone()
    mask_pos[ps < 0] = 0
    mask_neg[ps > 0] = 0
    pos_cnt = events_to_image(xs, ys, ps * mask_pos, H,W)
    neg_cnt = events_to_image(xs, ys, ps * mask_neg, H,W)
    return torch.stack([pos_cnt, neg_cnt])
def events_to_voxel(xs, ys, ts, ps, num_bins, H,W):
    assert len(xs) == len(ys) == len(ts) == len(ps)
    voxel = []
    ts = ts * (num_bins - 1)
    zeros = torch.zeros_like(ts)
    for b_idx in range(num_bins):
        weights = torch.max(zeros, 1.0 - torch.abs(ts - b_idx))
        voxel_bin = events_to_image(xs, ys, ps * weights, H,W)
        voxel.append(voxel_bin)
    return torch.stack(voxel)
def events_to_image(xs, ys, ps, H,W, accumulate=True):
    device = xs.device
    img_size = (H,W)
    img = torch.zeros(img_size, device=device, dtype=ps.dtype)
    if xs.dtype is not torch.long:
        xs = xs.long()
    if ys.dtype is not torch.long:
        ys = ys.long()
    img.index_put_((ys, xs), ps, accumulate=accumulate)#重复索引进行累加
    return img

def infer_flow_from_events(
    events,
    bbox,
    model,
    resolution=(256, 256),
):
    """
    传入 N×4 事件，返回光流张量 [1, 2, H, W]（最高分辨率输出）。
    一行调用示例：
        flow = infer_flow_from_events(events_np, weights_path="weights/XLIFEVFlowNet/artifacts/model/data/model.pth")
    """
    device = next(model.parameters()).device
    x_min = bbox[0]
    y_min = bbox[1]
    h = bbox[3]-bbox[1]
    w = bbox[2]-bbox[0]
    max_len = max(h,w)
    H,W = resolution
    if max_len <= 32:
        H = W = 32
    elif max_len <= 64:
        H = W = 64
    elif max_len <= 128:
        H = W = 128
    else:
        H, W = resolution 
    # 事件 -> cnt / voxel（照本项目评估流程：极性分离、计数、时间均值、体素分箱）
    event_cnt, event_voxel = encode_events_cnt_voxel(events,x_min,y_min, H, W)
    t1 = time.perf_counter_ns()
    #event_cnt = event_cnt.float()
    #event_cnt = event_cnt.unsqueeze(0)
    #event_voxel = event_voxel.float().to(device)
    #event_voxel = event_voxel.unsqueeze(0).to(device)
    event_cnt = event_cnt.float().unsqueeze(0).contiguous(memory_format=torch.channels_last)
    event_voxel = event_voxel.float().unsqueeze(0).contiguous(memory_format=torch.channels_last)
    event_cnt = event_cnt.to(device)
    event_voxel = event_voxel.to(device)
    # 模型构造参数（不依赖 YAML）
    # 关键：清空多尺度 U-Net 的缓存状态，避免分辨率切换导致尺寸不匹配
    if hasattr(model, "multires_unetrec") and hasattr(model.multires_unetrec, "states") and model.multires_unetrec.states is not None:
        model.multires_unetrec.states = [None] * len(model.multires_unetrec.states)
    use_amp = (device.type == "cuda")
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        x = model(event_voxel, event_cnt, log=False)
        flow = x["flow"][-1]  # [1,2,H,W]
    flow_orig = remap_256_to_events(flow, h, w)
    return flow_orig