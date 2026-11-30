import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import LaunchConfiguration


_SINGLE_THREAD_BLAS = {
    'OPENBLAS_NUM_THREADS': '1',
    'OMP_NUM_THREADS': '1',
    'MKL_NUM_THREADS': '1',
    'NUMEXPR_NUM_THREADS': '1',
}


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')

    mppi_viz_enabled = LaunchConfiguration('mppi_viz_enabled')
    mppi_viz_rate    = LaunchConfiguration('mppi_viz_rate')

    use_rviz   = LaunchConfiguration('rviz')
    auto_goal  = LaunchConfiguration('auto_goal')
    goal_x     = LaunchConfiguration('goal_x')
    goal_y     = LaunchConfiguration('goal_y')
    goal_yaw   = LaunchConfiguration('goal_yaw')
    batch      = LaunchConfiguration('batch')
    collection = LaunchConfiguration('collection')

    slam_params_file = os.path.join(
        get_package_share_directory('turtlebot3_navigation'),
        'config', 'slam_toolbox_params.yaml')

    rviz_config_dir = os.path.join(
        get_package_share_directory('turtlebot3_navigation'),
        'rviz', 'navigation.rviz')

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation (Gazebo) clock if true'),

        DeclareLaunchArgument(
            'mppi_viz_enabled',
            default_value='true',
            description='Publica a trajetoria escolhida pelo MPPI para o RViz'),

        DeclareLaunchArgument(
            'mppi_viz_rate',
            default_value='10.0',
            description='Frequencia de publicacao da trajetoria escolhida (Hz)'),

        DeclareLaunchArgument(
            'rviz',
            default_value='true',
            description='Abre o RViz (false nas coletas em lote)'),

        DeclareLaunchArgument(
            'auto_goal',
            default_value='false',
            description='Publica o objetivo automaticamente, sem clique no RViz'),

        DeclareLaunchArgument(
            'goal_x',
            default_value='2.55',
            description='Objetivo x [m] quando auto_goal:=true'),

        DeclareLaunchArgument(
            'goal_y',
            default_value='2.55',
            description='Objetivo y [m] quando auto_goal:=true'),

        DeclareLaunchArgument(
            'goal_yaw',
            default_value='0.0',
            description='Objetivo yaw [rad] quando auto_goal:=true'),

        DeclareLaunchArgument(
            'batch',
            default_value='',
            description='Pasta do lote em nav_logs/ (vazio: run_<timestamp>)'),

        DeclareLaunchArgument(
            'collection',
            default_value='0',
            description='Indice da coleta c<k> dentro do lote (0: proximo livre)'),

        Node(
            package='slam_toolbox',
            executable='async_slam_toolbox_node',
            name='slam_toolbox',
            output='screen',
            parameters=[slam_params_file, {'use_sim_time': use_sim_time}]),

        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_config_dir],
            parameters=[{'use_sim_time': use_sim_time}],
            condition=IfCondition(use_rviz),
            output='screen'),

        Node(
            package='turtlebot3_navigation',
            executable='map_node',
            name='map_node',
            output='screen',
            additional_env=_SINGLE_THREAD_BLAS,
            parameters=[{'use_sim_time': True}]),

        Node(
            package='turtlebot3_navigation',
            executable='global_planner',
            name='global_planner_node',
            output='screen',
            additional_env=_SINGLE_THREAD_BLAS,
            parameters=[{'use_sim_time': True}]),

        Node(
            package='turtlebot3_navigation',
            executable='local_planner',
            name='local_planner_node',
            output='screen',
            additional_env=_SINGLE_THREAD_BLAS,
            parameters=[{
                'use_sim_time': True,
                'mppi_viz_enabled': ParameterValue(mppi_viz_enabled, value_type=bool),
                'mppi_viz_rate': ParameterValue(mppi_viz_rate, value_type=float),
                'seed': ParameterValue(collection, value_type=int),
            }]),

        Node(
            package='turtlebot3_navigation',
            executable='analysis_collector',
            name='analysis_collector_node',
            output='screen',
            parameters=[{
                'use_sim_time': True,
                'batch': ParameterValue(batch, value_type=str),
                'collection': ParameterValue(collection, value_type=int),
            }]),

        Node(
            package='turtlebot3_navigation',
            executable='goal_publisher',
            name='goal_publisher_node',
            output='screen',
            condition=IfCondition(auto_goal),
            parameters=[{
                'use_sim_time': True,
                'goal_x': ParameterValue(goal_x, value_type=float),
                'goal_y': ParameterValue(goal_y, value_type=float),
                'goal_yaw': ParameterValue(goal_yaw, value_type=float),
            }]),
    ])
