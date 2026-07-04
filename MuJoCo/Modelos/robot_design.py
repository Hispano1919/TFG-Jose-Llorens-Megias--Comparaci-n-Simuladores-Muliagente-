"""
robot_design.py - Generador de XML para escenas multi-robot.

Para añadir un nuevo tipo de robot basta con:
  1. Crear una clase que herede de RobotBase en Modelos/
  2. Añadirla a ROBOT_TYPES abajo.
"""


from MuJoCo.Modelos.basic_robot import BasicRobot
from MuJoCo.Modelos.prueba_robot import PruebaRobot

# ── Registro de tipos ────────────────────────────────────────────────────────
# Dict plano en lugar de un gestor con carga dinámica.

ROBOT_TYPES: dict[str, type] = {
    BasicRobot.TYPE_NAME:  BasicRobot,
    PruebaRobot.TYPE_NAME: PruebaRobot,
}

# ── Plantilla del mundo ──────────────────────────────────────────────────────

_WORLD_TEMPLATE = """\
<mujoco model="multi_robot">
    <compiler angle="radian" meshdir="assets"/>
    <option gravity="0 0 -9.81" timestep="0.002" iterations="50" integrator="implicitfast"/>

    <asset>
        <texture name="grid" type="2d" builtin="checker"
                 rgb1=".1 .2 .3" rgb2=".2 .3 .4" width="300" height="300"
                 mark="edge" markrgb=".2 .3 .4"/>
        <material name="grid" texture="grid" texrepeat="1 1" texuniform="true"/>
    </asset>

    <visual>
        <headlight ambient="0.4 0.4 0.4" diffuse="0.8 0.8 0.8"/>
    </visual>

    <worldbody>
        <light pos="0 0 3" dir="0 0 -1" directional="true"/>
        <geom name="floor" type="plane" size="5 5 .05" material="grid"
              friction="1 0.0001 0.001" contype="3" conaffinity="3"/>
        <body name="wall_n" pos=" 0  5 0.2"><geom type="box" size="5 0.2 0.2" rgba="1 0 0 1" contype="3" conaffinity="3"/></body>
        <body name="wall_s" pos=" 0 -5 0.2"><geom type="box" size="5 0.2 0.2" rgba="1 0 0 1" contype="3" conaffinity="3"/></body>
        <body name="wall_e" pos=" 5  0 0.2"><geom type="box" size="0.2 5 0.2" rgba="1 0 0 1" contype="3" conaffinity="3"/></body>
        <body name="wall_w" pos="-5  0 0.2"><geom type="box" size="0.2 5 0.2" rgba="1 0 0 1" contype="3" conaffinity="3"/></body>
        <body name="central_block" pos=" 0  0 0  "><geom type="box" size="1 1 1" rgba="1 0 0 1" contype="3" conaffinity="3"/></body>

        {robot_bodies}
    </worldbody>

    <sensor>
        {sensors}
    </sensor>

    <actuator>
        {actuators}
    </actuator>
</mujoco>"""


# ── API pública ──────────────────────────────────────────────────────────────

def generate_robot_xml(robot_configs: list[dict]) -> str:
    """
    Genera el XML completo de MuJoCo para una lista de robots.

    Args:
        robot_configs: Lista de dicts con claves 'name', 'type', 'pos', 'color'.

    Returns:
        String XML listo para MjModel.from_xml_string().

    Raises:
        ValueError: Si se usa un tipo de robot no registrado en ROBOT_TYPES.
    """
    bodies, sensors, actuators = [], [], []

    for cfg in robot_configs:
        robot_type = cfg.get("type", "basico")
        cls = ROBOT_TYPES.get(robot_type)

        if cls is None:
            available = list(ROBOT_TYPES)
            raise ValueError(
                f"Tipo de robot desconocido: '{robot_type}'. "
                f"Disponibles: {available}"
            )

        bodies.append(cls.xml_body(cfg))
        sensors.append(cls.xml_sensors(cfg["name"]))
        actuators.append(cls.xml_actuators(cfg["name"]))

    return _WORLD_TEMPLATE.format(
        robot_bodies="\n".join(bodies),
        sensors="\n".join(sensors),
        actuators="\n".join(actuators),
    )
