import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped

class GlobalPosePublisher(Node):

    def __init__(self):
        super().__init__('target_pub')

        self.pub = self.create_publisher(
            PoseStamped,
            '/goal_pose',
            10
        )

        self.timer = self.create_timer(1.0, self.publish_pose)

    def publish_pose(self):
        msg = PoseStamped()

        msg.header.frame_id = "odom"
        msg.header.stamp = self.get_clock().now().to_msg()

        msg.pose.position.x = 2.0
        msg.pose.position.y = 2.0
        msg.pose.orientation.w = 0.0
        print(f"Publishing target pose: ({msg.pose.position.x}, {msg.pose.position.y})")

        self.pub.publish(msg)

def main():
    rclpy.init()
    node = GlobalPosePublisher()
    rclpy.spin(node)
    rclpy.shutdown()

main()