#!/usr/bin/env python3
import socket
import rospy
from std_msgs.msg import Int32

def socket_ros_bridge():
    # 初始化ROS节点
    rospy.init_node('socket_to_ros_bridge', anonymous=True)
    cmd_pub = rospy.Publisher('/drone/avoid_command', Int32, queue_size=10)
    
    # 创建Socket服务器（监听主机发送的连接）
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.bind(('0.0.0.0', 12345))  # 绑定所有网络接口，接收主机连接
    server_sock.listen(1)
    rospy.loginfo("等待主机连接...")
    
    conn, addr = server_sock.accept()
    rospy.loginfo(f"已连接：{addr}")
    
    try:
        while not rospy.is_shutdown():
            # 接收数据（按行解析，与主机发送格式对应）
            data = conn.recv(1024).decode().strip()
            if not data:
                continue
            # 转换为数字并发布
            try:
                command = int(data)
                cmd_pub.publish(command)
                rospy.loginfo(f"转发指令：{command}")
            except ValueError:
                rospy.logwarn(f"无效数据：{data}")
    finally:
        conn.close()
        server_sock.close()

if __name__ == '__main__':
    try:
        socket_ros_bridge()
    except rospy.ROSInterruptException:
        pass