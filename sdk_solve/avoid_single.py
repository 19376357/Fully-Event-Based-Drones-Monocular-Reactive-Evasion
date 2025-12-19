import numpy as np
# 定义避障指令集
AVOID_COMMANDS = {
    "0": ["HOVER"],
    "1": ["BACK"],
    "2": ["BACK_UP"],
    "3": ["UP_LEFT"],
    "4": ["UP_RIGHT"],
    "5": ["DOWN_LEFT"],
    "6": ["DOWN_RIGHT"],
}
def generate_avoidance_command(flow_info, ttc, score, threshold=1.0):
    pos = flow_info.get('pos', 'CENTER')
    move = flow_info.get('movement_type', 'STATIC')
    #if (ttc > threshold or ttc < 0) and score < 0.15 :
    #    return ["HOVER"]
    # 四个象限靠近，斜向后躲避
    if pos == "LEFT_UP" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "6"   # DOWN_RIGHT
    elif pos == "RIGHT_UP" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "5"   # DOWN_LEFT
    elif pos == "LEFT_DOWN" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "4"   # UP_RIGHT
    elif pos == "RIGHT_DOWN" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "3"  # UP_LEFT
    # 中心靠近，直接后退上升
    elif pos == "CENTER" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "2" 
    # 侧面经过，直接向后避障
    elif move == "SIDE_PASS" and score>0.1:
        return "1" 
    # 远离或其他情况，悬停
    else:
        return "0" 