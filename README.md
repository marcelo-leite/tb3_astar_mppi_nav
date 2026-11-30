<!-- DOCUMENTAÇÃO -->

https://emanual.robotis.com/docs/en/platform/turtlebot3/slam_simulation/

```
ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py
ros2 launch turtlebot3_gazebo turtlebot3_house.launch.py
```

```
ros2 run turtlebot3_teleop teleop_keyboard
```

<!-- WORKSPACE -->

cd ~/workspace/ros2_ws/turtlebot3_ws
vcs import src < src/turtlebot3_navigation/deps.repos

<!-- BUILD -->

colcon build --symlink-install
source install/setup.bash

<!-- BUILD ONLY turtlebot3_navigation -->

colcon build --packages-select turtlebot3_navigation --symlink-install


cd ~/workspace/ros2_ws/turtlebot3_ws/src/turtlebot3_navigation
pip install -e .

3 EXECUTE

<!-- WORLD -->

ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py
ros2 launch turtlebot3_gazebo turtlebot3_house.launch.py x_pose:=2 y_pose:=-2

<!-- WORLD - mundos próprios -->

ros2 launch turtlebot3_navigation turtlebot3_maze.launch.py
ros2 launch turtlebot3_navigation willowgarage.launch.py

<!-- RVIZ -->

ros2 launch turtlebot3_navigation navigation_with_rviz.launch.py
<!-- RVIZ - AUTO GOAL -->
ros2 launch turtlebot3_navigation navigation_with_rviz.launch.py \
  auto_goal:=true goal_x:=-6 goal_y:=0

<!-- COLETA -->

 ros2 launch turtlebot3_navigation batch_collect.launch.py   batch:=house01 world:=turtlebot3_house goal_x:=-6 goal_y:=0