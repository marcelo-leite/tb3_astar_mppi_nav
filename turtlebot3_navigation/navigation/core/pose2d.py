#!/usr/bin/env python3
from geometry_msgs.msg import Pose as GeometryPose, PoseStamped
from typing import Optional
import rclpy


class Pose2D:
    x: float
    y: float
    theta: float
    def __init__(self, x: float, y: float, theta: float = 0.0):
        self.x = x
        self.y = y
        self.theta = theta
    
    def to_deslocation_origin(self, deslocation):
        x = self.x - deslocation.x
        y = self.y - deslocation.y
        theta = self.theta
        return Pose2D(x, y, theta)


    @staticmethod
    def from_geometry_pose(msg_pose: GeometryPose):
        from scipy.spatial.transform import Rotation

        x = msg_pose.position.x
        y = msg_pose.position.y

        q = [
            msg_pose.orientation.x,
            msg_pose.orientation.y,
            msg_pose.orientation.z,
            msg_pose.orientation.w
        ]
        r = Rotation.from_quat(q)
        _, _, theta = r.as_euler('xyz')

        return Pose2D(x, y, theta)
    
    def to_pose_stamped(self, frame_id: str, stamp) -> PoseStamped:
        from tf_transformations import quaternion_from_euler
        
        pose_stamped = PoseStamped()
        pose_stamped.header.frame_id = frame_id
        pose_stamped.header.stamp = stamp
        pose_stamped.pose.position.x = self.x
        pose_stamped.pose.position.y = self.y
        pose_stamped.pose.position.z = 0.0
        
        q = quaternion_from_euler(0, 0, self.theta)
        pose_stamped.pose.orientation.x = q[0]
        pose_stamped.pose.orientation.y = q[1]
        pose_stamped.pose.orientation.z = q[2]
        pose_stamped.pose.orientation.w = q[3]
        
        return pose_stamped
    
    @staticmethod
    def from_pose_stamped(pose_stamped: PoseStamped):
        from tf_transformations import euler_from_quaternion
        
        x = pose_stamped.pose.position.x
        y = pose_stamped.pose.position.y
        
        q = pose_stamped.pose.orientation
        _, _, theta = euler_from_quaternion([q.x, q.y, q.z, q.w])
        
        return Pose2D(x, y, theta)
    
    @staticmethod
    def transform_pose(pose, source_frame: str, target_frame: str, 
                      tf_buffer, node) -> Optional['Pose2D']:
        try:
            from tf2_geometry_msgs import do_transform_pose_stamped
            
            # Converte para PoseStamped
            pose_stamped = pose.to_pose_stamped(source_frame, node.get_clock().now().to_msg())
            
            # Busca transformação
            transform = tf_buffer.lookup_transform(
                target_frame,
                source_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.5)
            )
            
            # Aplica transformação
            transformed = do_transform_pose_stamped(pose_stamped, transform)
            
            return Pose2D.from_pose_stamped(transformed)
            
        except Exception as e:
            node.get_logger().warn(
                f'TF transform failed ({source_frame} → {target_frame}): {e}'
            )
            return None
    
    def __str__(self):
        return f"Pose2D(x={self.x}, y={self.y}, theta={self.theta})"