import torch, numpy as np
from new_model import SpikingUNet
from new_model import build_voxel_5bins
from new_model import warp_events_contrast, spatial_smooth, temporal_smooth

def prepare_sample(fg_events_frame, bbox, W=160, H=96):
    x1,y1,x2,y2 = bbox
    # 筛 bbox 内事件并平移缩放
    m = (fg_events_frame[:,0]>=x1)&(fg_events_frame[:,0]<=x2)&(fg_events_frame[:,1]>=y1)&(fg_events_frame[:,1]<=y2)
    ev = fg_events_frame[m].copy()
    if ev.shape[0]==0: return None
    ev[:,0] = (ev[:,0]-x1) * (W/(x2-x1+1))
    ev[:,1] = (ev[:,1]-y1) * (H/(y2-y1+1))
    voxel = build_voxel_5bins(ev, W=W, H=H)  # (5,2,H,W)
    cnt = voxel.sum(axis=0, keepdims=True).sum(axis=1, keepdims=True)  # (1,1,H,W)
    return voxel, cnt

def train(model, samples, epochs=500, lr=1e-4, lam_s=0.05, lam_t=0.02, device="cpu"):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    for ep in range(1, epochs+1):
        total = 0
        for voxel, cnt in samples:
            v = torch.from_numpy(voxel).float().to(device)      # (5,2,H,W)
            c = torch.from_numpy(cnt).float().to(device)        # (1,1,H,W)
            flows_T, flow_mean = model(v.unsqueeze(1))          # (T,B,2,H,W)
            loss_c = warp_events_contrast(c, flow_mean)
            loss_s = spatial_smooth(flow_mean.unsqueeze(0))
            loss_t = temporal_smooth(flows_T)
            loss = loss_c + lam_s*loss_s + lam_t*loss_t
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        if ep % 20 == 0:
            print(f"Epoch {ep} loss {total/len(samples):.4f}")
    return model