import numpy as np



def generate_avoidance_command(flow_info, score):
    pos = flow_info.get('pos', 'CENTER')
    move = flow_info.get('movement_type', 'STATIC')

    # 根据九宫格位置决定避障方向
    if pos == "LEFT_UP" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "9"  # DOWN_RIGHT
    elif pos == "CENTER_UP" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "5"  # DOWN
    elif pos == "RIGHT_UP" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "8"  # DOWN_LEFT
    elif pos == "LEFT_CENTER" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "4"  # RIGHT
    elif pos == "CENTER" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "1"  # BACK
    elif pos == "RIGHT_CENTER" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "3"  # LEFT
    elif pos == "LEFT_DOWN" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "7"  # UP_RIGHT
    elif pos == "CENTER_DOWN" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "2"  # UP
    elif pos == "RIGHT_DOWN" and move in ["FRONT_APPROACH", "SLANT_APPROACH"]:
        return "6"  # UP_LEFT
    # 侧面经过，直接向后避障
    elif move == "SIDE_PASS" and score > 0.6:
        return "1"  # BACK
    # 远离或其他情况，悬停
    else:
        return "0"  # HOVER