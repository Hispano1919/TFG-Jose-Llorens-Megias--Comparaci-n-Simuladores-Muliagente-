

import numpy as np
import mujoco
from MuJoCo.Modelos.base_robot import RobotBase

class BasicRobot(RobotBase):
    TYPE_NAME = "basico"

    # ── XML ──────────────────────────────────────────────────────────────────

    @classmethod
    def xml_body(cls, config: dict) -> str:
        name = config["name"]
        px, py, pz = config.get("pos", [0, 0, 0.1])
        r, g, b, a = config.get("color", [0, 0.6, 0, 1])

        return f"""
        <!-- Robot: {name} ({cls.TYPE_NAME}) -->
        <body name="{name}_base" pos="{px} {py} {pz}">
            <freejoint name="{name}_free"/>
            <geom name="{name}_body" type="box" size="0.3 0.2 0.1" pos="0 0 0.05"
                  rgba="{r} {g} {b} {a}" mass="15" contype="2" conaffinity="2"/> 
                  

            <body name="{name}_sensor_tower" pos="0.1 0 0.175">
                <geom type="cylinder" size="0.05 0.02" rgba="1 1 1 1" mass="0.1"/>
                <site name="{name}_lidar_site" pos="0.05 0 0.02" quat="0.7071 0 0.7071 0"/>
                <camera name="{name}_camera" pos="0.05 0 0.02" quat="0.5 0.5 -0.5 -0.5"/>
            </body>

            <body name="{name}_left_wheel" pos="-0.15 0.23 0" quat="0.7071 0.7071 0 0">
                <joint name="{name}_left_joint" type="hinge" axis="0 0 1" damping="0"/>
                <geom type="cylinder" size="0.1 0.025" rgba="0.7 0.7 0.7 1" friction="1.0 0.001 0.001" mass="1" contype="1" conaffinity="1"/>
            </body>
            <body name="{name}_right_wheel" pos="-0.15 -0.23 0" quat="0.7071 0.7071 0 0">
                <joint name="{name}_right_joint" type="hinge" axis="0 0 1" damping="0"/>
                <geom type="cylinder" size="0.1 0.025" rgba="0.7 0.7 0.7 1" friction="1.0 0.001 0.001" mass="1" contype="1" conaffinity="1"/>
            </body>
            <body name="{name}_caster" pos="0.2 0 -0.05">
                <geom type="sphere" size="0.05" rgba="0.7 0.7 0.7 1" friction="0.001 0.001 0.001" mass="0.5"/>
            </body>
        </body>"""

    @classmethod
    def xml_sensors(cls, name: str) -> str:
        return f'        <rangefinder name="lidar_{name}" site="{name}_lidar_site" cutoff="100"/>'

    @classmethod
    def xml_actuators(cls, name: str) -> str:
        return (
            f'        <velocity name="motor_left_{name}"  joint="{name}_left_joint"'
            f' kv="20" forcerange="-20 20"/>\n'
            f'        <velocity name="motor_right_{name}" joint="{name}_right_joint"'
            f' kv="20" forcerange="-20 20"/>'
        )

    # ── Control ──────────────────────────────────────────────────────────────

    def _init_ids(self):
        S, A, J = mujoco.mjtObj.mjOBJ_SENSOR, mujoco.mjtObj.mjOBJ_ACTUATOR, mujoco.mjtObj.mjOBJ_JOINT
        self.lidar_id  = self._id(S, f"lidar_{self.name}")
        self.left_act  = self._id(A, f"motor_left_{self.name}")
        self.right_act = self._id(A, f"motor_right_{self.name}")
        self.left_jnt  = self._id(J, f"{self.name}_left_joint")
        self.right_jnt = self._id(J, f"{self.name}_right_joint")

    def set_action(self, action: np.ndarray):
        """action[0] = rueda izquierda, action[1] = rueda derecha."""
        if self.left_act  != -1: self.data.ctrl[self.left_act]  = action[0]
        if self.right_act != -1: self.data.ctrl[self.right_act] = action[1]

    def get_wheel_velocities(self) -> tuple[float, float]:
        v_l = float(self.data.qvel[self.model.jnt_dofadr[self.left_jnt]])  if self.left_jnt  != -1 else 0.0
        v_r = float(self.data.qvel[self.model.jnt_dofadr[self.right_jnt]]) if self.right_jnt != -1 else 0.0
        return v_l, v_r
