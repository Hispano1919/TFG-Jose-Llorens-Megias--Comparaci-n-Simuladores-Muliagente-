

import numpy as np
import mujoco
from MuJoCo.Modelos.base_robot import RobotBase


class PruebaRobot(RobotBase):
    TYPE_NAME = "prueba"

    # ── XML ──────────────────────────────────────────────────────────────────

    @classmethod
    def xml_body(cls, config: dict) -> str:
        name = config["name"]
        px, py, pz = config.get("pos", [0, 0, 0.1])
        r, g, b, a = config.get("color", [0.8, 0.2, 0.2, 1])

        return f"""
        <!-- Robot: {name} ({cls.TYPE_NAME}) -->
        <body name="{name}_base" pos="{px} {py} {pz}">
            <freejoint/>
            <geom name="{name}_body" type="box" size="0.2 0.2 0.2" pos="0 0 0.2"
                  rgba="{r} {g} {b} {a}" mass="8" contype="0" conaffinity="0"/>

            <body name="{name}_wheel" pos="0 0 0" quat="0.7071 0.7071 0 0">
                <joint name="{name}_wheel_joint" type="hinge" axis="0 0 1" damping="0.5"/>
                <geom type="cylinder" size="0.15 0.03" rgba="0.3 0.3 0.3 1" friction="1.5" mass="2"/>
            </body>

            <site name="{name}_lidar_site" pos="0.25 0 0.2"/>
            <camera name="{name}_camera" pos="0.2 0 0.25" quat="0.5 0.5 -0.5 -0.5"/>
        </body>"""

    @classmethod
    def xml_sensors(cls, name: str) -> str:
        return f'        <rangefinder name="lidar_{name}" site="{name}_lidar_site"/>'

    @classmethod
    def xml_actuators(cls, name: str) -> str:
        return (
            f'        <velocity name="motor_{name}" joint="{name}_wheel_joint"'
            f' kv="15" forcerange="-8 8"/>'
        )

    # ── Control ──────────────────────────────────────────────────────────────

    def _init_ids(self):
        S, A, J = mujoco.mjtObj.mjOBJ_SENSOR, mujoco.mjtObj.mjOBJ_ACTUATOR, mujoco.mjtObj.mjOBJ_JOINT
        self.lidar_id  = self._id(S, f"lidar_{self.name}")
        self.wheel_act = self._id(A, f"motor_{self.name}")
        self.wheel_jnt = self._id(J, f"{self.name}_wheel_joint")

    def set_action(self, action: np.ndarray):
        """action[0] = velocidad de la rueda única (action[1] ignorado)."""
        if self.wheel_act != -1:
            self.data.ctrl[self.wheel_act] = action[0]

    def get_wheel_velocities(self) -> tuple[float, float]:
        v = float(self.data.qvel[self.model.jnt_dofadr[self.wheel_jnt]]) if self.wheel_jnt != -1 else 0.0
        return v, 0.0
