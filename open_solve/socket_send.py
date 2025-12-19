'''
import socket
class SocketSender:
    def __init__(self):
        # 初始化Socket连接（本地回环地址，容器共享）
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect(('127.0.0.1', 12345))  # 与容器内端口一致
        self.running = True

    def send_number(self, num):
        """数字"""
        try:
            #num="1"
            # 发送格式：数字+换行（方便容器解析）
            self.sock.sendall(f"{num}\n".encode())
            return True
        except Exception as e:
            print(f"发送失败: {e}")
            return False

    def stop(self):
        self.running = False
        self.sock.close()
'''
import socket
import time

class SocketSender:
    def __init__(self):
        # 初始化Socket连接（本地回环地址，容器共享）
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect(('127.0.0.1', 12345))  # 与容器内端口一致
        self.running = True
        self.refractory_period = 20  # 不应期时长（秒）
        self.last_send_time = 0  # 上次发送非0信号的时间

    def send_number(self, num):
        """数字信号发送，0代表不动（不发送），非0信号触发避障"""
        current_time = time.time()
        
        # 检查是否处于不应期
        if current_time - self.last_send_time < self.refractory_period:
            return False
        
        # 过滤0值信号（不发送不动信号）
        if num == "0":
            return False
        
        try:
            # 发送非0信号（代表加大幅度的避障动作）
            # 这里可以根据需要对num进行处理以实现更大幅度的动作
            self.sock.sendall(f"{num}\n".encode())
            self.last_send_time = current_time  # 更新上次发送时间
            return True
        except Exception as e:
            print(f"发送失败: {e}")
            return False

    def stop(self):
        self.running = False
        self.sock.close()
