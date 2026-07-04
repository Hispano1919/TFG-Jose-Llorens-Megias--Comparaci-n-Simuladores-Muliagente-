import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

class BrainNode(Node):
    def __init__(self):
        super().__init__('brain_node')
        self.pub_0 = self.create_publisher(Twist, '/robot_0/cmd_vel', 10)
        self.pub_1 = self.create_publisher(Twist, '/robot_1/cmd_vel', 10)
        self.create_timer(0.1, self.timer_callback)
        self.get_logger().info("🧠 Enviando velocidad a robot_0 y robot_1...")

    def timer_callback(self):
        cmd = Twist()
        cmd.linear.x = 0.5
        cmd.angular.z = 0.0
        self.pub_0.publish(cmd)
        self.pub_1.publish(cmd)
        self.get_logger().info("Publicando cmd_vel")

def main(args=None):
    rclpy.init(args=args)
    node = BrainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()