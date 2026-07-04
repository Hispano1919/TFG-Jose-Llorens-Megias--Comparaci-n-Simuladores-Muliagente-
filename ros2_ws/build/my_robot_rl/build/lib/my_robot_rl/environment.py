import threading
import subprocess
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from gymnasium import spaces
from pettingzoo import ParallelEnv
from ros_gz_interfaces.srv import ControlWorld, SetEntityPose
from geometry_msgs.msg import Point
# ── Constantes (equivalentes a PyBullet) ──────────────────────────────────────
N_ROBOTS       = 2
LIDAR_RANGE    = 100.0
WHEEL_RADIUS   = 0.1
WHEEL_SEP      = 0.45
MAX_WHEEL_VEL  = 10.0
EPISODE_STEPS  = 10000
WORLD_NAME     = 'arena'

START_POSITIONS = [(0.0, 2.5, 0.15), (0.0, -2.5, 0.15)]

lidar_qos = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10
)
odom_qos = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10
)

# ── Nodo ROS2 interno ─────────────────────────────────────────────────────────
class _RLBridgeNode(Node):
    def __init__(self):
        super().__init__('rl_bridge_node')

        self._scans  = [None] * N_ROBOTS
        self._odoms  = [None] * N_ROBOTS
        self._scan_events = [threading.Event() for _ in range(N_ROBOTS)]

        self._cmd_pubs = [
            self.create_publisher(Twist, f'/robot_{i}/cmd_vel', 10)
            for i in range(N_ROBOTS)
        ]

        self._step_client = self.create_client(
            ControlWorld, '/world/arena/control'
        )
        self._pose_client = self.create_client(
            SetEntityPose, '/world/arena/set_pose'
        )

        for i in range(N_ROBOTS):
            self.create_subscription(
                LaserScan, f'/robot_{i}/scan',
                lambda msg, idx=i: self._on_scan(msg, idx),
                lidar_qos
            )
            self.create_subscription(
                Odometry, f'/robot_{i}/odometry',
                lambda msg, idx=i: self._on_odom(msg, idx),
                odom_qos
            )

    def gz_step(self, iterations: int = 10):
        req = ControlWorld.Request()
        req.world_control.multi_step = iterations
        future = self._step_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)

    def gz_set_pose(self, name: str, x: float, y: float, z: float):
        req = SetEntityPose.Request()
        req.entity.name = name
        req.entity.type = 2  # MODEL
        req.pose.position.x = x
        req.pose.position.y = y
        req.pose.position.z = z
        req.pose.orientation.w = 1.0
        future = self._pose_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)

    def _on_scan(self, msg, idx):
        self._scans[idx] = msg
        self._scan_events[idx].set()

    def _on_odom(self, msg, idx):
        self._odoms[idx] = msg

    def publish_cmd(self, robot_idx: int, left_vel: float, right_vel: float):
        """Convierte velocidades de rueda a Twist (igual que PyBullet → diff drive)."""
        linear  = (right_vel + left_vel) / 2.0 * WHEEL_RADIUS
        angular = (right_vel - left_vel) / WHEEL_SEP * WHEEL_RADIUS
        msg = Twist()
        msg.linear.x = float(np.clip(linear, -1.0, 0.0))
        msg.angular.z = float(np.clip(angular, -4.0, 4.0))
        self._cmd_pubs[robot_idx].publish(msg)

    def wait_for_scans(self, timeout: float = 3.0):
        for ev in self._scan_events:
            ev.wait(timeout=timeout)
            ev.clear()

    def get_obs(self, robot_idx: int) -> np.ndarray:
        """obs = [lidar_frente, vel_rueda_izq, vel_rueda_der] — igual que PyBullet."""
        obs = np.zeros(3, dtype=np.float32)

        # LiDAR — rayo del frente (índice central)
        scan = self._scans[robot_idx]
        if scan is not None:
            ranges = np.array(scan.ranges, dtype=np.float32)
            ranges = np.where(np.isinf(ranges) | np.isnan(ranges), LIDAR_RANGE, ranges)
            ranges = np.clip(ranges, 0.0, LIDAR_RANGE)
            obs[0] = ranges[len(ranges) // 2]
        else:
            obs[0] = LIDAR_RANGE

        # Velocidades de rueda derivadas de la odometría
        odom = self._odoms[robot_idx]
        if odom is not None:
            v = odom.twist.twist.linear.x
            w = odom.twist.twist.angular.z
            obs[1] = (v - w * WHEEL_SEP / 2.0) / WHEEL_RADIUS  # rueda izq
            obs[2] = (v + w * WHEEL_SEP / 2.0) / WHEEL_RADIUS  # rueda der
        return obs


# ── Helpers Gazebo ────────────────────────────────────────────────────────────
def _gz_set_pose(name: str, x: float, y: float, z: float):
    subprocess.run([
        'gz', 'service', '-s', f'/world/{WORLD_NAME}/set_pose',
        '--reqtype', 'gz.msgs.Pose',
        '--reptype', 'gz.msgs.Boolean',
        '--timeout', '2000',
        '--req', f"name: '{name}' position {{ x: {x} y: {y} z: {z} }} orientation {{ w: 1 }}"
    ], capture_output=True)

def _gz_step(iterations: int = 10):
    subprocess.run([
        'gz', 'service', '-s', f'/world/{WORLD_NAME}/control',
        '--reqtype', 'gz.msgs.WorldControl',
        '--reptype', 'gz.msgs.Boolean',
        '--timeout', '2000',
        '--req', f'multi_step: {iterations}'
    ], capture_output=True)

# ── Entorno PettingZoo ────────────────────────────────────────────────────────
class CustomEnvironment(ParallelEnv):
    metadata = {"name": "gazebo_marl_v0"}

    def __init__(self):
        self.render_mode      = None
        self.possible_agents  = [f"robot_{i}" for i in range(N_ROBOTS)]
        self.agents           = self.possible_agents[:]
        self._step_count      = 0
        self._node            = None
        self._ros_thread      = None

        # Equivalente exacto a PyBullet:
        # obs = [lidar_frente, vel_izq, vel_der]
        self.observation_spaces = {
            agent: spaces.Box(
                low=np.array([0.0, -MAX_WHEEL_VEL, -MAX_WHEEL_VEL], dtype=np.float32),
                high=np.array([LIDAR_RANGE, MAX_WHEEL_VEL, MAX_WHEEL_VEL], dtype=np.float32),
            )
            for agent in self.possible_agents
        }
        # Equivalente a PyBullet: [vel_rueda_izq, vel_rueda_der]
        self.action_spaces = {
            agent: spaces.Box(low=10.0, high=0.1, shape=(2,), dtype=np.float32)
            for agent in self.possible_agents
        }

    def _ensure_initialized(self):
        if self._node is not None:
            return
        if not rclpy.ok():
            rclpy.init()
        self._node = _RLBridgeNode()
        self._ros_thread = threading.Thread(
            target=rclpy.spin, args=(self._node,), daemon=True
        )
        self._ros_thread.start()

    def reset(self, seed=None, options=None):
        self._ensure_initialized()
        self.agents      = self.possible_agents[:]
        self._step_count = 0

        for i in range(N_ROBOTS):
            self._node.publish_cmd(i, 0.0, 0.0)

        for i, (x, y, z) in enumerate(START_POSITIONS):
            self._node.gz_set_pose(f'robot_{i}', x, y, z)

        self._node.gz_step(10)
        self._node.wait_for_scans(timeout=3.0)

        obs   = {a: self._node.get_obs(i) for i, a in enumerate(self.agents)}
        return obs, {a: {} for a in self.agents}

    def step(self, actions):
        #print("step")
        # Aplicar acciones (velocidades de rueda)
        for i, agent in enumerate(self.agents):
            action = actions.get(agent, np.zeros(2, dtype=np.float32))
            self._node.publish_cmd(i, float(action[0]), float(action[1]))

        self._node.gz_step(10) #
        self._node.wait_for_scans(timeout=3.0)
        self._step_count += 1
        # Esperar siguiente lectura del LiDAR
        # Publicar acciones
        #for i, agent in enumerate(self.agents):
        #    action = actions.get(agent, np.zeros(2, dtype=np.float32))
        #    self._node.publish_cmd(i, float(action[0]), float(action[1]))

        # Avanzar simulación y esperar scan
        #_gz_step(10)
        #self._node.wait_for_scans(timeout=3.0)
        #self._step_count += 1

        observations, rewards, terminations, truncations = {}, {}, {}, {}

        for i, agent in enumerate(self.agents):
            obs   = self._node.get_obs(i)
            observations[agent] = obs

            lidar_dist = float(obs[0])
            v_lineal   = (float(obs[1]) + float(obs[2])) / 2.0 * WHEEL_RADIUS
            v_angular = abs(float(obs[1]) - float(obs[2]))

            # Recompensa equivalente a PyBullet
            reward = 0.0
            if lidar_dist < 0.5:
                reward -= 0.1
                reward += abs(v_angular * 1) #0.5

            if v_lineal > 0.05:
                reward += abs(v_lineal * 10)

            if lidar_dist < 0.4:
                reward += -1000

            terminations[agent] = lidar_dist < 0.4
            truncations[agent]  = self._step_count >= EPISODE_STEPS
            rewards[agent]      = reward

        if all(terminations[a] or truncations[a] for a in self.agents):
            self.agents = []

        return observations, rewards, terminations, truncations, {a: {} for a in self.possible_agents}

    def observation_space(self, agent): return self.observation_spaces[agent]
    def action_space(self, agent):      return self.action_spaces[agent]

    def close(self):
        if rclpy.ok():
            rclpy.shutdown()