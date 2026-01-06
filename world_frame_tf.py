#!/usr/bin/env python

import roslib
roslib.load_manifest('world_tf')

import rospy
import tf
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped, Quaternion
import math

# Global TF broadcaster instance
br = tf.TransformBroadcaster()

def handle_robot_odom(msg, robot_name):
    """
    Callback function to handle odometry messages for a specific robot.
    It broadcasts the world -> odom transform for that robot.
    """
    # The world frame should be static relative to the first odom frame received.
    # In a typical simulation, the 'odom' frame already defines the robot's pose relative to its
    # starting point. To ground both robots in a single world, we use the
    # 'world' -> 'robot_x/odom' transform.

    t = TransformStamped()

    # The transform should be published as 'world' -> '<robot_name>/odom'
    t.header.stamp = rospy.Time.now()
    t.header.frame_id = "world"
    # The child frame is the 'odom' frame of the specific robot
    t.child_frame_id = f"{robot_name}/base_footprint"

    # Set the translation (assuming 'world' frame is at the origin of the first robot's start)
    # For a simple setup with two separate odometry sources, you can set an initial
    # offset if necessary. Here we assume the robots start at their respective origins.
    t.transform.translation = msg.pose.pose.position
    t.transform.rotation = msg.pose.pose.orientation
    #t.transform.translation.x = 0.0
    #t.transform.translation.y = 0.0
    #t.transform.translation.z = 0.0

    # Set the rotation (identity quaternion as there's no initial rotation offset)
    #q = tf.transformations.quaternion_from_euler(0, 0, 0)
    #t.transform.rotation.x = q[0]
    #t.transform.rotation.y = q[1]
    #t.transform.rotation.z = q[2]
    #t.transform.rotation.w = q[3]

    # Publish the transform
    br.sendTransformMessage(t)

def world_frame_publisher():
    rospy.init_node('world_frame_publisher_node', anonymous=True)

    # Subscribe to the odometry topics for both robots
    # The second argument to the callback is passed using functools.partial or lambda
    # Here, we use lambda to pass the robot name to the handler function
    rospy.Subscriber('/UAV1/CERLAB/quadcopter/odom', Odometry, lambda msg: handle_robot_odom(msg, 'UAV1_tf'))
    rospy.Subscriber('/UAV2/CERLAB/quadcopter/odom', Odometry, lambda msg: handle_robot_odom(msg, 'UAV2_tf'))

    rospy.spin()

if __name__ == '__main__':
    try:
        world_frame_publisher()
    except rospy.ROSInterruptException:
        pass
