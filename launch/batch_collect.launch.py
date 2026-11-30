import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction, SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import EnvironmentVariable, LaunchConfiguration


_ARGS = [
    ('batch',            '',             str),
    ('collection',       '0',            int),
    ('collections',      '5',            int),
    ('skip_existing',    'true',         bool),
    ('goal_x',           '2.55',         float),
    ('goal_y',           '2.55',         float),
    ('goal_yaw',         '0.0',          float),
    ('mppi_viz_enabled', 'true',         bool),
    ('timeout',          '900.0',        float),
    ('settle',           '5.0',          float),
    ('save_grace',       '3.0',          float),
    ('gazebo_timeout',   '120.0',        float),
    ('reset_service',    '/reset_world', str),
]

_WORLD_PACKAGES = ('turtlebot3_navigation', 'turtlebot3_gazebo')


def _world_include(context, *args, **kwargs):
    cfg = context.launch_configurations
    if cfg['gazebo'].strip().lower() not in ('true', '1', 'yes', 'on'):
        return []

    world = cfg['world'].strip()
    if not world.endswith('.py'):
        world += '.launch.py'
    candidates = [
        os.path.join(get_package_share_directory(pkg), 'launch', world)
        for pkg in _WORLD_PACKAGES]
    world_launch = next((p for p in candidates if os.path.isfile(p)), None)
    if world_launch is None:
        raise RuntimeError(
            'Launch de mundo inexistente. Procurado em: ' + ', '.join(candidates))

    pose = {}
    for key in ('x_pose', 'y_pose'):
        value = cfg.get(key, '').strip()
        if value:
            pose[key] = value
        else:
            cfg.pop(key, None)
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(world_launch),
        launch_arguments=pose.items())]


def generate_launch_description():
    use_rviz = LaunchConfiguration('rviz')

    rviz_config_dir = os.path.join(
        get_package_share_directory('turtlebot3_navigation'),
        'rviz', 'navigation.rviz')

    return LaunchDescription([
        *[DeclareLaunchArgument(name, default_value=default)
          for name, default, _ in _ARGS],

        DeclareLaunchArgument('gazebo', default_value='true'),
        DeclareLaunchArgument('world', default_value='turtlebot3_maze'),
        DeclareLaunchArgument('x_pose', default_value=''),
        DeclareLaunchArgument('y_pose', default_value=''),
        DeclareLaunchArgument('rviz', default_value='true'),

        SetEnvironmentVariable(
            'TURTLEBOT3_MODEL',
            EnvironmentVariable('TURTLEBOT3_MODEL', default_value='burger')),

        OpaqueFunction(function=_world_include),

        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_config_dir],
            parameters=[{'use_sim_time': True}],
            condition=IfCondition(use_rviz),
            output='screen'),

        Node(
            package='turtlebot3_navigation',
            executable='batch_runner',
            name='batch_runner_node',
            output='screen',
            emulate_tty=True,
            parameters=[{
                'use_sim_time': False,
                **{name: ParameterValue(LaunchConfiguration(name), value_type=vtype)
                   for name, _, vtype in _ARGS},
            }]),
    ])
