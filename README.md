# TurtleBot3 — Navegação A* + MPPI

Requisitos: Ubuntu 22.04 - ROS 2 Humble - Gazebo Classic

---

## 1. Instalacao

```bash
sudo apt update
sudo apt install -y \
  ros-humble-gazebo-ros-pkgs ros-humble-slam-toolbox ros-humble-rviz2 \
  ros-humble-tf-transformations \
  python3-colcon-common-extensions git \
  python3-numpy python3-scipy python3-matplotlib
```

## 2. Criar o workspace e clonar os repositórios

```bash
mkdir -p ~/turtlebot3_ws/src && cd ~/turtlebot3_ws/src

git clone https://github.com/marcelo-leite/tb3_astar_mppi_nav.git turtlebot3_navigation

git clone -b humble-devel https://github.com/ROBOTIS-GIT/turtlebot3.git
git clone -b humble-devel https://github.com/ROBOTIS-GIT/turtlebot3_simulations.git
git clone -b humble-devel https://github.com/ROBOTIS-GIT/turtlebot3_msgs.git
git clone -b humble-devel https://github.com/ROBOTIS-GIT/DynamixelSDK.git
```

Versões testadas (opcional, para reproduzir exatamente):

```bash
git -C turtlebot3             checkout a7dd05a
git -C turtlebot3_simulations checkout d16cdbe
git -C turtlebot3_msgs        checkout 2e8f63d
git -C DynamixelSDK           checkout bd0c2e8
```

## 3. Compilar

```bash
cd ~/turtlebot3_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
```
## 4. Configurar 

```bash
source /opt/ros/humble/setup.bash
source ~/turtlebot3_ws/install/setup.bash
export TURTLEBOT3_MODEL=burger
```

---

## 5. Executar



### A) Mundo + RViz (manual)

**Terminal 1 - mundo no Gazebo** (escolha um dos quatro):

```bash
ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py
ros2 launch turtlebot3_gazebo turtlebot3_house.launch.py
ros2 launch turtlebot3_navigation turtlebot3_maze.launch.py
ros2 launch turtlebot3_navigation willowgarage.launch.py
```

**Terminal 2 — navegação + RViz:**

```bash
ros2 launch turtlebot3_navigation navigation_with_rviz.launch.py
```

No RViz, clicar em **2D Goal Pose** e marque o destino no mapa
Outra opção é usar parametros goal_x e goal_y para ja começar com destino predefinido.

```bash
ros2 launch turtlebot3_navigation navigation_with_rviz.launch.py \
  auto_goal:=true goal_x:=-6 goal_y:=0
```

