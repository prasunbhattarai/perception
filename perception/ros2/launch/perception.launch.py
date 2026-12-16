"""Example launch file (ROS 2 Jazzy; UNTESTED against a live graph). The node is a plain Python module, not an ament
package, so it is started with ExecuteProcess. Remap the topics to your camera driver, e.g. realsense2_camera with
align_depth.enable:=true:

    ros2 launch perception/ros2/launch/perception.launch.py template_obj:=/data/tshirt_template.obj
"""
import sys
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    args = [DeclareLaunchArgument("template_obj", description="template mesh .obj, metres, table frame"),
            DeclareLaunchArgument("table_frame", default_value="table"),
            DeclareLaunchArgument("camera_frame", default_value="camera_color_optical_frame"),
            DeclareLaunchArgument("color", default_value="/camera/camera/color/image_raw"),
            DeclareLaunchArgument("depth", default_value="/camera/camera/aligned_depth_to_color/image_raw"),
            DeclareLaunchArgument("camera_info", default_value="/camera/camera/color/camera_info")]
    L = LaunchConfiguration
    node = ExecuteProcess(cmd=[
        sys.executable, "-m", "perception.ros2.perception_node", "--ros-args",
        "-p", ["template_obj:=", L("template_obj")],
        "-p", ["table_frame:=", L("table_frame")],
        "-p", ["camera_frame:=", L("camera_frame")],
        "-p", "preset:=tshirt",
        "-p", "gripper_frames:=['left_tcp', 'right_tcp']",
        "-p", "gripper_state_topics:=['/left_gripper/closed', '/right_gripper/closed']",
        "-p", "gripper_state_type:=bool",
        "-r", ["~/color:=", L("color")],
        "-r", ["~/depth:=", L("depth")],
        "-r", ["~/camera_info:=", L("camera_info")],
    ], output="screen")
    return LaunchDescription(args + [node])
