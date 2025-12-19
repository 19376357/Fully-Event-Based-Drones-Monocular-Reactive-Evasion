import numpy as np

def analyze_flow(flow_x: np.ndarray, flow_y: np.ndarray, bbox: tuple, img_size: tuple):
    """
    对检测框区域进行光流主方向和运动趋势分析
    返回: dict 包含主方向、主分量、运动类型、障碍物中心等
    """
    x1, y1, x2, y2 = bbox
    roi_flow_x = flow_x[y1:y2, x1:x2].flatten()
    roi_flow_y = flow_y[y1:y2, x1:x2].flatten()
    # 只保留有效（非nan、非inf）的点
    valid_mask = np.isfinite(roi_flow_x) & np.isfinite(roi_flow_y)
    roi_flow_x = roi_flow_x[valid_mask]
    roi_flow_y = roi_flow_y[valid_mask]
    cov_matrix = np.cov(roi_flow_x, roi_flow_y)
    eig_vals, eig_vecs = np.linalg.eig(cov_matrix)
    principal_idx = np.argmax(eig_vals)
    principal_vec = eig_vecs[:, principal_idx]
    principal_angle = np.arctan2(principal_vec[1], principal_vec[0])
    principal_magnitude = np.linalg.norm(principal_vec)
    

    # 运动分类
    obs_center = ((x1 + x2) // 2, (y1 + y2) // 2)
    img_center = (img_size[1] // 2, img_size[0] // 2)
    offset_vec = np.array(obs_center) - np.array(img_center)
    offset_angle = np.arctan2(offset_vec[1], offset_vec[0])
    angle_diff = abs((principal_angle - offset_angle + np.pi) % (2 * np.pi) - np.pi) 
    deg = np.degrees(angle_diff)
    # 象限（均分为九宫格）
    w0 = img_size[1] // 3  # 水平方向每格宽度
    h0 = img_size[0] // 3  # 垂直方向每格高度
    if offset_vec[0] < -w0 and offset_vec[1] < -h0:
        pos = "LEFT_UP"
    elif -w0 <= offset_vec[0] <= w0 and offset_vec[1] < -h0:
        pos = "CENTER_UP"
    elif offset_vec[0] > w0 and offset_vec[1] < -h0:
        pos = "RIGHT_UP"
    elif offset_vec[0] < -w0 and -h0 <= offset_vec[1] <= h0:
        pos = "LEFT_CENTER"
    elif -w0 <= offset_vec[0] <= w0 and -h0 <= offset_vec[1] <= h0:
        pos = "CENTER"
    elif offset_vec[0] > w0 and -h0 <= offset_vec[1] <= h0:
        pos = "RIGHT_CENTER"
    elif offset_vec[0] < -w0 and offset_vec[1] > h0:
        pos = "LEFT_DOWN"
    elif -w0 <= offset_vec[0] <= w0 and offset_vec[1] > h0:
        pos = "CENTER_DOWN"
    elif offset_vec[0] > w0 and offset_vec[1] > h0:
        pos = "RIGHT_DOWN"


    if deg < 30:
        movement = "FRONT_APPROACH"
    elif deg < 70:
        movement = "SLANT_APPROACH"
    elif deg < 140:
        movement = "SIDE_PASS"
    elif deg < 160:
        movement = "SLANT_RECEDING"
    else:
        movement = "FRONT_RECEDING"

    return {
        "principal_angle": principal_angle,
        "principal_magnitude": principal_magnitude,
        "movement_type": movement,
        "pos": pos,
        "deg": deg,
    }
def analyze_roi_flow(flow_x, flow_y, bbox: tuple, img_size: tuple):
    """
    对检测框区域进行光流主方向和运动趋势分析
    返回: dict 包含主方向、主分量、运动类型、障碍物中心等
    """
    x1, y1, x2, y2 = bbox
    # 只保留有效（非nan、非inf）的点
    roi_flow_x = np.asarray(flow_x, dtype=np.float64).flatten()
    roi_flow_y = np.asarray(flow_y, dtype=np.float64).flatten()
    valid_mask = np.isfinite(roi_flow_x) & np.isfinite(roi_flow_y)
    roi_flow_x = roi_flow_x[valid_mask]
    roi_flow_y = roi_flow_y[valid_mask]
    cov_matrix = np.cov(roi_flow_x, roi_flow_y)
    eig_vals, eig_vecs = np.linalg.eig(cov_matrix)
    principal_idx = np.argmax(eig_vals)
    principal_vec = eig_vecs[:, principal_idx]
    principal_angle = np.arctan2(principal_vec[1], principal_vec[0])
    principal_magnitude = np.linalg.norm(principal_vec)
    

    # 运动分类
    obs_center = ((x1 + x2) // 2, (y1 + y2) // 2)
    img_center = (img_size[1] // 2, img_size[0] // 2)
    offset_vec = np.array(obs_center) - np.array(img_center)
    offset_angle = np.arctan2(offset_vec[1], offset_vec[0])
    angle_diff = abs((principal_angle - offset_angle + np.pi) % (2 * np.pi) - np.pi) 
    deg = np.degrees(angle_diff)
    # 象限（均分为九宫格）
    w0 = img_size[1] // 6  # 水平方向每格宽度
    h0 = img_size[0] // 6  # 垂直方向每格高度
    if offset_vec[0] < -w0 and offset_vec[1] < -h0:
        pos = "LEFT_UP"
    elif -w0 <= offset_vec[0] <= w0 and offset_vec[1] < -h0:
        pos = "CENTER_UP"
    elif offset_vec[0] > w0 and offset_vec[1] < -h0:
        pos = "RIGHT_UP"
    elif offset_vec[0] < -w0 and -h0 <= offset_vec[1] <= h0:
        pos = "LEFT_CENTER"
    elif -w0 <= offset_vec[0] <= w0 and -h0 <= offset_vec[1] <= h0:
        pos = "CENTER"
    elif offset_vec[0] > w0 and -h0 <= offset_vec[1] <= h0:
        pos = "RIGHT_CENTER"
    elif offset_vec[0] < -w0 and offset_vec[1] > h0:
        pos = "LEFT_DOWN"
    elif -w0 <= offset_vec[0] <= w0 and offset_vec[1] > h0:
        pos = "CENTER_DOWN"
    elif offset_vec[0] > w0 and offset_vec[1] > h0:
        pos = "RIGHT_DOWN"


    if deg < 30:
        movement = "FRONT_APPROACH"
    elif deg < 70:
        movement = "SLANT_APPROACH"
    elif deg < 140:
        movement = "SIDE_PASS"
    elif deg < 160:
        movement = "SLANT_RECEDING"
    else:
        movement = "FRONT_RECEDING"

    return {
        "principal_angle": principal_angle,
        "principal_magnitude": principal_magnitude,
        "movement_type": movement,
        "pos": pos,
        "deg": deg,
    }