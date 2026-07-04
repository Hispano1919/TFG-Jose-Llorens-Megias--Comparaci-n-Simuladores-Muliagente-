
from abc import ABC, abstractmethod
import mujoco
import numpy as np
import cv2


class RobotBase(ABC):


    TYPE_NAME: str = ""  # Cada subclase define su nombre de tipo

    # ── Generación de XML (no necesitan instancia) ───────────────────────────

    @classmethod
    @abstractmethod
    def xml_body(cls, config: dict) -> str:
        """Genera el bloque <body> del robot para el XML de MuJoCo."""
        ...

    @classmethod
    @abstractmethod
    def xml_sensors(cls, name: str) -> str:
        """Genera la línea de sensores para la sección <sensor>."""
        ...

    @classmethod
    @abstractmethod
    def xml_actuators(cls, name: str) -> str:
        """Genera las líneas de actuadores para la sección <actuator>."""
        ...

    # ── Control en tiempo de simulación ─────────────────────────────────────

    def __init__(self, model, data, name: str, config: dict):
        self.model = model
        self.data = data
        self.name = name
        self.config = config
        self.renderer = None
        self._init_ids()

    @abstractmethod
    def _init_ids(self):
        """Cachea los IDs de actuadores, sensores y joints al inicializar."""
        ...

    @abstractmethod
    def set_action(self, action: np.ndarray):
        """Aplica un array de acciones (velocidades) a los motores del robot."""
        ...

    @abstractmethod
    def get_wheel_velocities(self) -> tuple[float, float]:
        """Devuelve (vel_izquierda, vel_derecha) desde qvel."""
        ...

    # ── Métodos comunes ──────────────────────────────────────────────────────

    def get_lidar_distance(self) -> float | None:
        if self.lidar_id != -1:
            return float(self.data.sensordata[self.lidar_id])
        return None

    def init_renderer(self, width: int = 640, height: int = 480):
        self.renderer = mujoco.Renderer(self.model, height, width)

    def get_camera_image(self) -> np.ndarray:
        if self.renderer is None:
            self.init_renderer()
        try:
            self.renderer.update_scene(self.data, camera=f"{self.name}_camera")
            return cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        except Exception:
            return np.zeros((480, 640, 3), dtype=np.uint8)

    # ── Utilidad interna ─────────────────────────────────────────────────────

    def _id(self, obj_type, obj_name: str) -> int:
        return mujoco.mj_name2id(self.model, obj_type, obj_name)
