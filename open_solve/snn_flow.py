from models.model import EVFlowNet
import torch
import numpy as np
import cv2

_SNN_MODEL = None
_SNN_DEVICE = "cpu"
import torch
import numpy as np
import cv2
from models.model import EVFlowNet


_SNN_MODEL = None
_SNN_DEVICE = "cpu"

def init_snn_flow(model_cfg: dict,
                  runid: str = "LIFEVFlowNet",
                  device: str = "cpu",
                  weights_root: str = "weights"):
    """
    一次性初始化并缓存 EVFlowNet:
    - model_cfg: 等价于 test.py 中的 config["model"].copy()
    - 权重路径: weights/{runid}/artifacts/model/data/model.pth
    """
    global _SNN_MODEL, _SNN_DEVICE
    if _SNN_MODEL is not None:
        return
    _SNN_DEVICE = device
    model = EVFlowNet(model_cfg).to(device)
    ckpt = f"{weights_root}/{runid}/artifacts/model/data/model.pth"
    _SNN_MODEL = load_model(ckpt, model, device)
    _SNN_MODEL.eval()

def compute_event_cnt_and_voxel_fast(xs, ys, ps, sensor_size=(256, 256)):
    img_size = list(sensor_size)
    event_cnt = torch.zeros((2, *img_size), dtype=torch.float32, device=xs.device)
    # 统一转换为 float
    ps_f = ps.to(torch.float32)

    pos_mask = ps_f > 0
    neg_mask = ps_f < 0
    if pos_mask.any():
        event_cnt[0].index_put_((ys[pos_mask], xs[pos_mask]), ps_f[pos_mask], accumulate=True)
    if neg_mask.any():
        # 使用绝对值或原值，根据你设计，这里保持原值
        event_cnt[1].index_put_((ys[neg_mask], xs[neg_mask]), ps_f[neg_mask], accumulate=True)

    voxel = event_cnt.clone()
    return event_cnt.unsqueeze(0), voxel.unsqueeze(0)

def infer_flow(model, event_voxel, event_cnt, device='cpu'):
    with torch.no_grad():
        out = model(
            torch.as_tensor(event_voxel, dtype=torch.float32, device=device),
            torch.as_tensor(event_cnt,   dtype=torch.float32, device=device)
        )
    if isinstance(out, dict):
        flow = out.get("flow", out)
        flow = flow[-1] if isinstance(flow, (list, tuple)) else flow
    else:
        flow = out
    return flow  # (2,H,W) 或 (B,2,H,W)

def compute_snn_flow(fg_events: np.ndarray,
                     bbox: tuple,
                     width: int,
                     height: int,
                     target_size=(256, 256),
                     min_events: int = 40):
    """
    已初始化模型后调用。返回:
      flow_bbox: (h_roi, w_roi, 2)
      flow_full: (height, width, 2) 仅在 bbox 内填值
    """
    if fg_events is None or fg_events.shape[0] == 0:
        return None, None
    if _SNN_MODEL is None:
        raise RuntimeError("SNN 模型未初始化，请先调用 init_snn_flow(model_cfg, runid, device)")

    x1, y1, x2, y2 = [int(v) for v in bbox]
    w_roi = max(1, x2 - x1 + 1)
    h_roi = max(1, y2 - y1 + 1)

    # 仅保留 bbox 内事件
    m = (fg_events[:, 0] >= x1) & (fg_events[:, 0] <= x2) & (fg_events[:, 1] >= y1) & (fg_events[:, 1] <= y2)
    roi_events = fg_events[m]
    if roi_events.shape[0] < min_events:
        return None, None

    # 事件坐标归一到 ROI，并缩放到模型输入尺寸
    xs = roi_events[:, 0].astype(np.float32) - x1
    ys = roi_events[:, 1].astype(np.float32) - y1
    ps = roi_events[:, 2].astype(np.int32)

    sx = target_size[1] / float(w_roi)
    sy = target_size[0] / float(h_roi)
    xs_s = np.clip((xs * sx).astype(np.int32), 0, target_size[1] - 1)
    ys_s = np.clip((ys * sy).astype(np.int32), 0, target_size[0] - 1)

    xs_t = torch.from_numpy(xs_s).to(_SNN_DEVICE)
    ys_t = torch.from_numpy(ys_s).to(_SNN_DEVICE)
    ps_t = torch.from_numpy(ps).to(_SNN_DEVICE)

    cnt, voxel = compute_event_cnt_and_voxel_fast(xs_t, ys_t, ps_t, sensor_size=target_size)
    flow_pred = infer_flow(_SNN_MODEL, voxel, cnt, device=_SNN_DEVICE)  # (2,H,W) or (B,2,H,W)
    if flow_pred.ndim == 4:
        flow_pred = flow_pred[0]
    flow_np = flow_pred.detach().cpu().numpy()  # (2,H,W)
    flow_hw = np.transpose(flow_np, (1, 2, 0)).astype(np.float32)  # (H,W,2)

    # resize 到 bbox 尺寸
    fx = cv2.resize(flow_hw[..., 0], (w_roi, h_roi), interpolation=cv2.INTER_LINEAR)
    fy = cv2.resize(flow_hw[..., 1], (w_roi, h_roi), interpolation=cv2.INTER_LINEAR)
    flow_bbox = np.stack([fx, fy], axis=-1)

    # 放回全图
    flow_full = np.zeros((height, width, 2), dtype=np.float32)
    flow_full[y1:y2+1, x1:x2+1] = flow_bbox
    return flow_bbox, flow_full