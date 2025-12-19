import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
def build_voxel_5bins(events, W=160, H=96):
    """
    events: (N,4) [x,y,p,t] 已裁剪为 bbox 内并做坐标平移且缩放到 W,H
    返回 voxel: (5,2,H,W) float32
    1. 时间归一到 [0,1]
    2. 线性插值到 5 个锚点 t∈[0,0.25,0.5,0.75,1]
    """
    if events.shape[0] == 0:
        return np.zeros((5,2,H,W), dtype=np.float32)
    t = events[:,3].astype(np.float32)
    t0, t1 = t.min(), t.max()
    t_norm = (t - t0) / max(1e-6, (t1 - t0))
    anchors = np.array([0.0,0.25,0.5,0.75,1.0], dtype=np.float32)

    voxel = np.zeros((5,2,H,W), dtype=np.float32)
    xs = np.clip(events[:,0].astype(np.int32), 0, W-1)
    ys = np.clip(events[:,1].astype(np.int32), 0, H-1)
    ps = (events[:,2] > 0).astype(np.int32)  # 极性: 0/1

    # 对每个事件分配到两个相邻锚点线性插值
    for x,y,p,tn in zip(xs, ys, ps, t_norm):
        j = np.searchsorted(anchors, tn)
        if j == 0:
            w0, w1 = 1.0, 0.0
            a0, a1 = 0, 0
        elif j >= anchors.size:
            w0, w1 = 1.0, 0.0
            a0, a1 = anchors.size-1, anchors.size-1
        else:
            a1 = j
            a0 = j-1
            t0a, t1a = anchors[a0], anchors[a1]
            span = max(1e-6, t1a - t0a)
            w1 = (tn - t0a)/span
            w0 = 1 - w1
        voxel[a0, p, y, x] += w0
        voxel[a1, p, y, x] += w1
    return voxel
class MembraneUnit(nn.Module):
    def __init__(self, channels, decay=0.5):
        super().__init__()
        self.decay = decay
        self.register_buffer("V", torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        # x: (B,C,H,W) 输入电流
        if self.V.shape[1] != x.shape[1]:
            self.V = torch.zeros_like(x[:, :, :1, :1])
        self.V = self.decay * self.V + x.mean(dim=(2,3), keepdim=True)
        return self.V

class SpikingUNet(nn.Module):
    def __init__(self, in_ch=2, base=32):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, base, 3,1,1), nn.ReLU(),
                                  nn.Conv2d(base, base,3,1,1), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv2d(base, base*2,3,2,1), nn.ReLU(),
                                  nn.Conv2d(base*2, base*2,3,1,1), nn.ReLU())
        self.enc3 = nn.Sequential(nn.Conv2d(base*2, base*4,3,2,1), nn.ReLU(),
                                  nn.Conv2d(base*4, base*4,3,1,1), nn.ReLU())
        self.dec2 = nn.Sequential(nn.ConvTranspose2d(base*4, base*2,2,2), nn.ReLU(),
                                  nn.Conv2d(base*2, base*2,3,1,1), nn.ReLU())
        self.dec1 = nn.Sequential(nn.ConvTranspose2d(base*2, base,2,2), nn.ReLU(),
                                  nn.Conv2d(base, base,3,1,1), nn.ReLU())
        self.head = nn.Conv2d(base, 2, 3,1,1)
        self.mem = MembraneUnit(channels=2, decay=0.6)

    def forward(self, x5):  # x5: (T,B,2,H,W)
        flows = []
        for xt in x5:  # (B,2,H,W)
            e1 = self.enc1(xt)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            d2 = self.dec2(e3)
            d1 = self.dec1(d2)
            flow_t = self.head(d1)  # (B,2,H,W)
            _ = self.mem(flow_t)    # 膜电位累积（可用于附加正则/可视化）
            flows.append(flow_t)
        flows = torch.stack(flows, dim=0)  # (T,B,2,H,W)
        flow_mean = flows.mean(dim=0)      # (B,2,H,W)
        return flows, flow_mean
def warp_events_contrast(img_cnt, flow):
    """
    简化的 CMax：用反向光流对计数图做单步扭曲，计算负方差。
    img_cnt: (B,1,H,W) 事件计数或强度
    flow: (B,2,H,W) 光流
    """
    B,_,H,W = img_cnt.shape
    # 构造采样网格
    yy, xx = torch.meshgrid(torch.arange(H, device=flow.device),
                            torch.arange(W, device=flow.device), indexing='ij')
    xx = xx.float(); yy = yy.float()
    xw = xx + (-flow[:,0])  # 反扭曲
    yw = yy + (-flow[:,1])
    x_norm = 2*(xw / (W-1)) - 1
    y_norm = 2*(yw / (H-1)) - 1
    grid = torch.stack([x_norm, y_norm], dim=-1)
    warped = F.grid_sample(img_cnt, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
    var = warped.var(dim=(2,3))
    return -var.mean()  # 最大化对比度 → 最小化负方差

def spatial_smooth(flow):
    dx = flow[:,:, :,1:] - flow[:,:,:, :-1]
    dy = flow[:,:,1:,:] - flow[:,:, :-1,:]
    return (dx.pow(2).mean() + dy.pow(2).mean())

def temporal_smooth(flows_T):
    # flows_T: (T,B,2,H,W)
    diffs = flows_T[1:] - flows_T[:-1]
    return diffs.pow(2).mean()