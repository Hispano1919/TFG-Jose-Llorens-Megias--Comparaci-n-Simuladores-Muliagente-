import os
import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

def generate_launch_description():
    pkg_share  = get_package_share_directory('my_robot_simulation')
    xacro_file = os.path.join(pkg_share, 'urdf', 'my_robot.urdf.xacro')
    world_file = os.path.join(pkg_share, 'worlds', 'arena.sdf')

    robots = [
        {'name': 'robot_0', 'x': '0', 'y':  '2.5'},
        {'name': 'robot_1', 'x': '0', 'y': '-2.5'},
    ]
    print("servidor")
    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': f' -s {world_file}'}.items(),
    )

    base_urdf = xacro.process_file(
        xacro_file, mappings={'robot_name': 'robot_0'}
    ).toxml()

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': base_urdf, 'use_sim_time': True}]
    )

    spawners = []
    bridges   = []

    for robot in robots:
        name = robot['name']

        urdf = xacro.process_file(
            xacro_file, mappings={'robot_name': name}
        ).toxml()

        spawners.append(Node(
            package='ros_gz_sim',
            executable='create',
            arguments=['-string', urdf, '-name', name,
                       '-x', robot['x'], '-y', robot['y'], '-z', '0.15'],
            output='screen'
        ))

        # UN solo bridge por robot con todos los topics
        bridges.append(Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=[
                f'/{name}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
                f'/{name}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                f'/model/{name}/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            ],
            remappings=[(f'/model/{name}/odometry', f'/{name}/odometry')],
            output='screen'
        ))

    world_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/world/arena/control@ros_gz_interfaces/srv/ControlWorld',
            '/world/arena/set_pose@ros_gz_interfaces/srv/SetEntityPose',
        ],
        output='screen'
    )

    return LaunchDescription(
        [gazebo, robot_state_publisher, world_bridge] + spawners + bridges
    )