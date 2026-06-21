import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
import zmq
import numpy as np


class CmdVelBridge(Node):
    def __init__(self):
        super().__init__('cmd_vel_bridge')

        # Stato corrente del comando — aggiornato dalla callback, letto dal timer
        self.current_cmd = np.zeros(3, dtype=np.float32)

        self.sub = self.create_subscription(
            Twist,
            'g1/cmd_vel',
            self.cmd_vel_callback,
            10
        )

        # ZeroMQ verso conda env
        self.ctx = zmq.Context()
        self.socket = self.ctx.socket(zmq.PUB)
        self.socket.connect("tcp://localhost:5555")

        # Timer che invia il comando corrente a frequenza fissa (es. 50Hz)
        self.timer = self.create_timer(0.02, self.send_cmd)

    def cmd_vel_callback(self, msg):
        self.current_cmd = np.array([
            msg.linear.x,
            msg.linear.y,
            msg.angular.z
        ], dtype=np.float32)

    def send_cmd(self):
        self.socket.send(self.current_cmd.tobytes())


def main():
    rclpy.init()
    node = CmdVelBridge()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()