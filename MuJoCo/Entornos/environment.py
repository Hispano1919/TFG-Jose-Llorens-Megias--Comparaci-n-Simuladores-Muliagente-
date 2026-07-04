"""
environment.py - Entorno PettingZoo multi-robot sobre MuJoCo.
"""

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv
import mujoco

from MuJoCo.Modelos.robot_design import generate_robot_xml, ROBOT_TYPES

# ── Constantes ───────────────────────────────────────────────────────────────

WHEEL_RADIUS = 0.1  # metros (radio de rueda del robot básico)
N_SUBSTEPS   = 5    # pasos físicos internos por cada step() de la RL
OBS_DIM      = 3    # [lidar, vel_izq, vel_der]
LIDAR_RANGE  = 100.0
EPISODE_STEPS = 10_000


_DEFAULT_CONFIGS = [
    {"name": "explorer", "type": "basico", "pos": [0,  2.5, 0.1], "color": [0, 0.6, 0, 1]},
    {"name": "guardian", "type": "basico", "pos": [0, -2.5, 0.1], "color": [0, 0,   1, 1]},
]


class CustomEnvironment(ParallelEnv):
    metadata = {
        "name": "mujoco_multiagent_v0",
        "render_modes": ["human", "rgb_array"],
    }

    def __init__(self, robot_configs: list[dict] | None = None, render_mode: str | None = None):
        self.render_mode   = render_mode
        self.robot_configs = robot_configs or _DEFAULT_CONFIGS
        self.viewer        = None

        # Agentes
        self.possible_agents = [cfg["name"] for cfg in self.robot_configs]
        self.agents          = self.possible_agents[:]

        self._episode_count = 0
        self._episode_steps = 0

        # Modelo MuJoCo
        xml        = generate_robot_xml(self.robot_configs)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data  = mujoco.MjData(self.model)
 
        self._controllers = self._build_controllers()

        # Espacios
        self.observation_spaces = {
            a: spaces.Box(
                low=np.array([0.0, -np.inf, -np.inf], dtype=np.float32), 
                high=np.array([LIDAR_RANGE, np.inf, np.inf], dtype=np.float32),
                dtype=np.float32
            )
            for a in self.agents
        }
        self.action_spaces = {
            a: spaces.Box(low=-10.0, high=-0.1, shape=(2,), dtype=np.float32)
            for a in self.agents
        }

        self.simulation_time = 0.0

    # ── PettingZoo API ───────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)

        mujoco.mj_resetData(self.model, self.data)

        # Forzar posición inicial de cada robot explícitamente
        for cfg in self.robot_configs:
            name = cfg["name"]
            px, py, pz = cfg.get("pos", [0, 0, 0.1])

            joint_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free"
            )
            if joint_id >= 0:
                adr = self.model.jnt_qposadr[joint_id]
                self.data.qpos[adr:adr+3] = [px, py, pz]
                self.data.qpos[adr+3:adr+7] = [1, 0, 0, 0]  # orientación inicial

        self.data.qvel[:] = 0.0  # resetear todas las velocidades
        mujoco.mj_forward(self.model, self.data)

        self.agents          = self.possible_agents[:]
        self.simulation_time = 0.0

        observations = {a: self._get_obs(a) for a in self.agents}
        infos        = {a: {} for a in self.agents}
        self._step_count = 0
        return observations, infos

    def step(self, actions: dict):
        # 1. Aplicar acciones
        for agent, action in actions.items():
            self._controllers[agent].set_action(action)

        # 2. Avanzar física
        for _ in range(N_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        self.simulation_time += self.model.opt.timestep * N_SUBSTEPS

        # 3. Observaciones
        observations = {a: self._get_obs(a) for a in self.agents}

        # 4. Rewards y v_lineal — calculados por agente de forma independiente
        rewards    = {}
        v_lineales = {}
        terminations = {}
        for agent in self.agents:
            reward = 0.0

            try:
                lidar_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, f"lidar_{agent}")
                adr = self.model.sensor_adr[lidar_id]
                dim = self.model.sensor_dim[lidar_id]
                distancias_lidar = self.data.sensordata[adr : adr + dim]
                distancia_minima = np.min(distancias_lidar)
            except:
                distancia_minima = 10.0

            try:
                j_left_id  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{agent}_left_joint")
                j_right_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{agent}_right_joint")
                v_left  = self.data.qvel[self.model.jnt_dofadr[j_left_id]]
                v_right = self.data.qvel[self.model.jnt_dofadr[j_right_id]]
                v_lineal = ((v_left + v_right) / 2.0) * WHEEL_RADIUS
            except Exception as e:
                v_lineal = 0.0
            
            v_angular = v_left - v_right

            if distancia_minima < 3:
                reward -= 0.1
                reward += abs(v_angular * 1) 

            reward += abs(v_lineal * 10)

            if distancia_minima < 0.4:
                reward += -1000

            EPS = 1e-6
            rewards[agent]    = reward
            v_lineales[agent] = v_lineal  # guardamos la v_lineal de cada agente
            terminations[agent] = distancia_minima < 0.4
            if terminations[agent]:
                self._episode_count += 1

                self._episode_steps = 0
            else:
                self._episode_steps += 1

        self._step_count += 1
        truncations = {agent: self._step_count >= EPISODE_STEPS for agent in self.agents}
        infos = {agent: {} for agent in self.agents}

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

        if self.render_mode == "human":
            self.render()

        return observations, rewards, terminations, truncations, infos

    def render(self):
        if self.render_mode is None:
            return

        if self.render_mode == "human":
            if self.viewer is None:
                from mujoco import viewer
                self.viewer = viewer.launch_passive(self.model, self.data)
            self.viewer.sync()

        elif self.render_mode == "rgb_array":
            renderer = mujoco.Renderer(self.model)
            renderer.update_scene(self.data)
            return renderer.render()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def observation_space(self, agent: str):
        return self.observation_spaces[agent]

    def action_space(self, agent: str):
        return self.action_spaces[agent]

    # ── Lógica interna ───────────────────────────────────────────────────────

    def _build_controllers(self) -> dict:
        """Instancia un controlador (RobotBase) por cada robot."""
        return {
            cfg["name"]: ROBOT_TYPES[cfg.get("type", "basico")](
                self.model, self.data, cfg["name"], cfg
            )
            for cfg in self.robot_configs
        }

    def _get_obs(self, agent: str) -> np.ndarray:
        """Observación: [distancia_lidar, vel_rueda_izq, vel_rueda_der]."""
        ctrl            = self._controllers[agent]
        lidar           = ctrl.get_lidar_distance() or 0.0
        v_left, v_right = ctrl.get_wheel_velocities()
        return np.array([lidar, v_left, v_right], dtype=np.float32)
