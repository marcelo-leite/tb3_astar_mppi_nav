from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'turtlebot3_navigation'


def data_tree(src):
    return [
        (os.path.join('share', package_name, root), [os.path.join(root, f) for f in files])
        for root, _, files in os.walk(src) if files
    ]


setup(
    name=package_name,
    version='0.0.0',
    packages=[
        'turtlebot3_navigation',
        'turtlebot3_navigation.nodes',
        'turtlebot3_navigation.navigation',
        'turtlebot3_navigation.navigation.core',
        'turtlebot3_navigation.navigation.tools',
        'turtlebot3_navigation.navigation.global_planners',
        'turtlebot3_navigation.navigation.global_planners.astar_planner',
        'turtlebot3_navigation.navigation.local_planners',
    ],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.world')),
        *data_tree('models'),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='marcelo',
    maintainer_email='leite_marcelo@outlook.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'global_planner = turtlebot3_navigation.nodes.global_planner_node:main',
            'local_planner = turtlebot3_navigation.nodes.local_planner_node:main',
            'map_node = turtlebot3_navigation.nodes.map_node:main',
            'robot_path_recorder = turtlebot3_navigation.nodes.robot_path_recorder_node:main',
            'analysis_collector = turtlebot3_navigation.nodes.analysis_collector_node:main',
            'goal_publisher = turtlebot3_navigation.nodes.goal_publisher_node:main',
            'batch_runner = turtlebot3_navigation.nodes.batch_runner_node:main',
        ],
    },
)
