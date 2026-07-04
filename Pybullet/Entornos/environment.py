import os
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces
from pettingzoo import ParallelEnv

URDF_PATH       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "my_robot.urdf")
WHEEL_RADIUS    = 0.1
LIDAR_RANGE     = 100.0
MAX_WHEEL_FORCE = 20.0
N_SUBSTEPS      = 5
TIMESTEP        = 1.0 / 500.0
EPISODE_TIME    = 20.0
EPISODE_STEPS = 10_000

def _make_start_positions(n: int) -> list:
    return [
    [ 0,  2.5, 0.1],  # Posición para el robot_0 [X, Y, Z]
    [ 0, -2.5, 0.1],  # Posición para el robot_1 [X, Y, Z]
]


class CustomEnvironment(ParallelEnv):
    metadata = {
        "name": "pybullet_multiagent_v0",
        "render_modes": ["human", "rgb_array"],
    }

    def __init__(self, n_robots: int = 2, render_mode=None):
        self.render_mode     = render_mode
        self.n_robots        = n_robots
        self.client          = -1  # Se conectará en reset()

        self.possible_agents = [f"robot_{i}" for i in range(n_robots)]
        self.agents          = self.possible_agents[:]
        self._start_positions = _make_start_positions(n_robots)

        self._episode_count = 0
        self._episode_steps = 0

        # Listas que se rellenan en _setup_simulation()
        self.robot_ids        = []
        self._left_joint_idx  = []
        self._right_joint_idx = []
        self._lidar_link_idx  = []

        # Espacios definidos aquí para que SuperSuit los lea sin necesitar simulación
        self.observation_spaces = {
            agent: spaces.Box(
                low=np.array([0.0, -np.inf, -np.inf], dtype=np.float32),
                high=np.array([LIDAR_RANGE, np.inf, np.inf], dtype=np.float32),
                dtype=np.float32,
            )
            for agent in self.possible_agents
        }
        self.action_spaces = {
            agent: spaces.Box(low=-10.0, high=-0.1, shape=(2,), dtype=np.float32)
            for agent in self.possible_agents
        }

        self.simulation_time = 0.0

    # ── Setup (lazy) ─────────────────────────────────────────────────────────
    def _setup_simulation(self):
        """Conecta a PyBullet y carga el mundo. Se llama solo desde reset()."""
        # Si ya hay una conexión activa, la cerramos primero
        if self.client >= 0 and p.isConnected(self.client):
            p.disconnect(self.client)

        if self.render_mode == "human":
            self.client = p.connect(p.GUI)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.client)
        else:
            self.client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(TIMESTEP, physicsClientId=self.client)
        p.setPhysicsEngineParameter(
            numSolverIterations=500,  # default es 10
            physicsClientId=self.client
        )

        plane_id = p.loadURDF("plane.urdf", physicsClientId=self.client)

        self._create_wall([0, 5, 0.2], [5, 0.2, 0.2])   # box_obstacle_1
        self._create_wall([0, -5, 0.2], [5, 0.2, 0.2])  # box_obstacle_2
        self._create_wall([5, 0, 0.2], [0.2, 5, 0.2])   # box_obstacle_3
        self._create_wall([-5, 0, 0.2], [0.2, 5, 0.2])  # box_obstacle_4
        self._create_wall([0, 0, 0], [1, 1, 1])  # box_obstacle_5

        self.robot_ids        = []
        self._left_joint_idx  = []
        self._right_joint_idx = []
        self._lidar_link_idx  = []

        for i in range(self.n_robots):
            robot_id = p.loadURDF(
                URDF_PATH,
                basePosition=self._start_positions[i],
                physicsClientId=self.client,
            )
            self.robot_ids.append(robot_id)

            # ── Ajuste de fricción ────────────────────────────────────────────────
            for j in range(p.getNumJoints(robot_id, physicsClientId=self.client)):
                link_name = p.getJointInfo(robot_id, j, physicsClientId=self.client)[12].decode("utf-8")
                if link_name in ("left_wheel", "right_wheel"):
                    p.changeDynamics(robot_id, j,
                        lateralFriction=1.0, spinningFriction=0.001,
                        rollingFriction=0.001, physicsClientId=self.client)
                elif link_name == "caster_wheels":
                    p.changeDynamics(robot_id, j,
                        lateralFriction=0.001, spinningFriction=0.001,
                        rollingFriction=0.001, physicsClientId=self.client)
            
            p.changeDynamics(plane_id, -1, lateralFriction=1.0, spinningFriction=0.0001, rollingFriction=0.001)
            # ─────────────────────────────────────────────────────────────────────

            left_idx = right_idx = lidar_idx = -1
            for j in range(p.getNumJoints(robot_id, physicsClientId=self.client)):
                info       = p.getJointInfo(robot_id, j, physicsClientId=self.client)
                joint_name = info[1].decode("utf-8")
                link_name  = info[12].decode("utf-8")

                if joint_name == "base_left_wheel_joint":
                    left_idx = j
                elif joint_name == "base_right_wheel_joint":
                    right_idx = j
                if link_name == "lidar":
                    lidar_idx = j

            self._left_joint_idx.append(left_idx)
            self._right_joint_idx.append(right_idx)
            self._lidar_link_idx.append(lidar_idx)

    # ── Reset ────────────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)

        # Primera vez o si la conexión se perdió: inicializar todo
        if self.client < 0 or not p.isConnected(self.client):
            self._setup_simulation()
        else:
            # Conexión activa: solo reposicionar robots
            for i, robot_id in enumerate(self.robot_ids):
                p.resetBasePositionAndOrientation(
                    robot_id,
                    self._start_positions[i],
                    [0, 0, 0, 1],
                    physicsClientId=self.client,
                )

                p.resetBaseVelocity(
                    robot_id,
                    linearVelocity=[0, 0, 0],
                    angularVelocity=[0, 0, 0],
                    physicsClientId=self.client,
                )
                for joint_idx in (self._left_joint_idx[i], self._right_joint_idx[i]):
                    if joint_idx != -1:
                        p.resetJointState(
                            robot_id, joint_idx,
                            targetValue=0.0,
                            targetVelocity=0.0,
                            physicsClientId=self.client,
                        )

                        p.setJointMotorControl2(
                            robot_id, joint_idx,
                            controlMode=p.VELOCITY_CONTROL,
                            targetVelocity=0.0,
                            force=0.0,
                            physicsClientId=self.client
                        )
        for _ in range(10):
            p.stepSimulation(physicsClientId=self.client)

        self.agents          = self.possible_agents[:]
        self.simulation_time = 0.0

        observations = {agent: self._get_obs(i) for i, agent in enumerate(self.agents)}
        infos        = {agent: {} for agent in self.agents}
        self._step_count = 0
        return observations, infos

    # ── Step ─────────────────────────────────────────────────────────────────
    def step(self, actions):
        for i, agent in enumerate(self.agents):
            self._apply_action(i, actions.get(agent, np.zeros(2)))

        for _ in range(N_SUBSTEPS):
            p.stepSimulation(physicsClientId=self.client)
        self.simulation_time += TIMESTEP * N_SUBSTEPS

        observations = {}
        rewards      = {}
        terminations = {}
        truncations  = {}

        for i, agent in enumerate(self.agents):
            obs = self._get_obs(i)
            observations[agent] = obs

            lidar_dist = float(obs[0])
            v_lineal   = ((float(obs[1]) + float(obs[2])) / 2.0) * WHEEL_RADIUS
            v_angular = abs(float(obs[1]) - float(obs[2]))

            reward = 0.0
            if lidar_dist < 3:
                reward -= 0.1
                reward += abs(v_angular * 1) 

            reward += abs(v_lineal * 10)

            if lidar_dist < 0.4:
                reward += -1000

            rewards[agent] = reward

            terminations[agent] = lidar_dist < 0.4
            if terminations[agent]:
                self._episode_count += 1
                self._episode_steps = 0
            else:
                self._episode_steps += 1

        self._step_count += 1
        truncations = {agent: self._step_count >= EPISODE_STEPS for agent in self.agents}

        infos = {agent: {} for agent in self.agents}

        self._draw_debug_info()
        # ── 1. Sincronizar TERMINATIONS (Colisiones) ──
        # Si CUALQUIER robot chocó, forzamos la terminación de TODOS
        if any(terminations[agent] for agent in self.agents):
            for agent in self.agents:
                terminations[agent] = True

        # ── 2. Sincronizar TRUNCATIONS (Límite de tiempo/pasos) ──
        # Si CUALQUIER robot llegó al límite de pasos, forzamos la truncación de TODOS
        if any(truncations[agent] for agent in self.agents):
            for agent in self.agents:
                truncations[agent] = True

        return observations, rewards, terminations, truncations, infos

    # ── Render ───────────────────────────────────────────────────────────────
    def render(self):
        if self.render_mode == "rgb_array":
            width, height = 640, 480
            view = p.computeViewMatrixFromYawPitchRoll(
                cameraTargetPosition=[0, 0, 0],
                distance=5.0, yaw=45, pitch=-30, roll=0,
                upAxisIndex=2, physicsClientId=self.client,
            )
            proj = p.computeProjectionMatrixFOV(
                fov=60, aspect=width / height,
                nearVal=0.1, farVal=100.0,
                physicsClientId=self.client,
            )
            _, _, rgb, _, _ = p.getCameraImage(
                width, height,
                viewMatrix=view, projectionMatrix=proj,
                physicsClientId=self.client,
            )
            return np.array(rgb, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]

    def close(self):
        if self.client >= 0 and p.isConnected(self.client):
            p.disconnect(self.client)
        self.client = -1

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    # ── Internos ─────────────────────────────────────────────────────────────
    def _apply_action(self, robot_idx: int, action: np.ndarray):
        robot_id = self.robot_ids[robot_idx]
        for joint_idx, vel in zip(
            (self._left_joint_idx[robot_idx], self._right_joint_idx[robot_idx]),
            (action[0], action[1]),
        ):
            if joint_idx == -1:
                continue
            p.setJointMotorControl2(
                robot_id, joint_idx,
                controlMode=p.VELOCITY_CONTROL,
                targetVelocity=float(vel),
                force=MAX_WHEEL_FORCE,
                physicsClientId=self.client,
            )

    def _get_lidar(self, robot_idx: int) -> float:
        robot_id  = self.robot_ids[robot_idx]
        lidar_idx = self._lidar_link_idx[robot_idx]
        if lidar_idx == -1:
            return LIDAR_RANGE

        lidar_pos = np.array(p.getLinkState(robot_id, lidar_idx, physicsClientId=self.client)[0])
        _, orn    = p.getBasePositionAndOrientation(robot_id, physicsClientId=self.client)
        forward   = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3) @ np.array([1.0, 0.0, 0.0])
        ray_end   = lidar_pos + forward * LIDAR_RANGE
        hit       = p.rayTest(lidar_pos.tolist(), ray_end.tolist(), physicsClientId=self.client)
        hit_fraction  = hit[0][2]
        hit_object_id = hit[0][0]

        if hit_fraction <= 0.0 or hit_object_id == robot_id:
            return LIDAR_RANGE

        return float(hit_fraction * LIDAR_RANGE)

    def _get_obs(self, robot_idx: int) -> np.ndarray:
        obs      = np.zeros(3, dtype=np.float32)
        obs[0]   = self._get_lidar(robot_idx)
        robot_id = self.robot_ids[robot_idx]
        l_idx    = self._left_joint_idx[robot_idx]
        r_idx    = self._right_joint_idx[robot_idx]
        if l_idx != -1:
            obs[1] = float(p.getJointState(robot_id, l_idx, physicsClientId=self.client)[1])
        if r_idx != -1:
            obs[2] = float(p.getJointState(robot_id, r_idx, physicsClientId=self.client)[1])
        return obs

    def _create_wall(self, position: list, half_extents: list):
        """Crea un muro estático (masa=0) de color rojo en PyBullet."""
        # 1. Crear la forma visual
        visual_shape_id = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=[1.0, 0.0, 0.0, 1.0],  # Rojo, rgba="1 0 0 1"
            physicsClientId=self.client
        )
        
        # 2. Crear la forma de colisión 
        collision_shape_id = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=half_extents,
            physicsClientId=self.client
        )
        
        # 3. Ensamblar el cuerpo en la simulación
        p.createMultiBody(
            baseMass=0.0,  # Masa 0 lo hace estático
            baseCollisionShapeIndex=collision_shape_id,
            baseVisualShapeIndex=visual_shape_id,
            basePosition=position,
            physicsClientId=self.client
        )
    def _draw_debug_info(self):
        """Muestra el LiDAR y velocidad lineal encima de cada robot (solo modo human)."""
        if self.render_mode != "human":
            return
        for i, agent in enumerate(self.agents):
            obs      = self._get_obs(i)
            lidar    = obs[0]
            v_lineal = ((obs[1] + obs[2]) / 2.0) * WHEEL_RADIUS

            # Posición del robot + offset vertical para el texto
            pos, _ = p.getBasePositionAndOrientation(self.robot_ids[i], physicsClientId=self.client)
            text_pos = [pos[0], pos[1], pos[2] + 0.6]

            p.addUserDebugText(
                text=f"{agent}\nLiDAR: {lidar:.2f} m\nVlin:  {v_lineal:.3f} m/s",
                textPosition=text_pos,
                textColorRGB=[1, 1, 0],
                textSize=1.2,
                lifeTime=0.2,           
                physicsClientId=self.client,
            )