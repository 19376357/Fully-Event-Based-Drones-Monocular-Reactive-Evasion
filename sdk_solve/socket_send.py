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
            # 发送格式：数字+换行（方便容器解析）
            self.sock.sendall(f"{num}\n".encode())
            return True
        except Exception as e:
            print(f"发送失败: {e}")
            return False

    def stop(self):
        self.running = False
        self.sock.close()