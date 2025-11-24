from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        # 数据收集节点
        Node(
            package='auto_data_collector',
            executable='auto_data_collector',
            name='auto_data_collector',
            output='screen',
            parameters=[{
                'data_dir': '~/Vision_Arena_2025/training_data',
                'samples_per_pose': 5,
                'collect_interval_ms': 1000
            }]
        )
    ])
