"""
Script de prueba: hace girar al robot en círculos y muestra
en tiempo real los valores del LiDAR y las velocidades de las ruedas.

Ejecución:  python test_sensors.py
Salir:      Ctrl+C
"""

import time
import numpy as np
import pybullet as p
import pybullet_data
import os

# ── Parámetros ────────────────────────────────────────────────────────────────
URDF_PATH       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "my_robot.urdf")
WHEEL_RADIUS    = 0.1
LIDAR_RANGE     = 1000.0
MAX_WHEEL_FORCE = 1000.0
TIMESTEP        = 1.0 / 240.0

# Velocidades para girar en círculos (rueda izq más rápida que derecha)
VEL_LEFT  =  -1.0   # rad/s
VEL_RIGHT =  -0.1   # rad/s

# ── Conectar a PyBullet con ventana ───────────────────────────────────────────
client = p.connect(p.GUI)
p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client)
p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
p.setGravity(0, 0, -9.81, physicsClientId=client)
p.setTimeStep(TIMESTEP, physicsClientId=client)

# ── Cargar suelo y robot ──────────────────────────────────────────────────────
p.loadURDF("plane.urdf", physicsClientId=client)
robot_id = p.loadURDF(URDF_PATH, basePosition=[0, 0, 0.15], physicsClientId=client)

# ── Ajuste de fricción para evitar patinaje ───────────────────────────────────
# Recorremos todos los links del robot
for j in range(p.getNumJoints(robot_id, physicsClientId=client)):
    info      = p.getJointInfo(robot_id, j, physicsClientId=client)
    link_name = info[12].decode("utf-8")

    if link_name in ("left_wheel", "right_wheel"):
        p.changeDynamics(
            robot_id, j,
            lateralFriction=1.0,       # fricción normal al avance (evita patinaje lateral)
            spinningFriction=0.01,     # fricción al girar sobre sí misma
            rollingFriction=0.01,      # fricción al rodar (resistencia al movimiento)
            physicsClientId=client,
        )
    elif link_name == "caster_wheels":
        p.changeDynamics(
            robot_id, j,
            lateralFriction=0.01,      # el caster debe deslizar libremente
            spinningFriction=0.001,
            rollingFriction=0.001,
            physicsClientId=client,
        )


# ── Crear 4 muros ─────────────────────────────────────────────────────────────
def create_wall(position, half_extents):
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents,
                              rgbaColor=[1, 0, 0, 1], physicsClientId=client)
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents,
                                 physicsClientId=client)
    p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                      baseVisualShapeIndex=vis, basePosition=position,
                      physicsClientId=client)

create_wall([ 0,  5, 0.2], [5, 0.2, 0.2])
create_wall([ 0, -5, 0.2], [5, 0.2, 0.2])
create_wall([ 5,  0, 0.2], [0.2, 5, 0.2])
create_wall([-5,  0, 0.2], [0.2, 5, 0.2])

# ── Descubrir índices de joints y link del LiDAR ─────────────────────────────
left_idx = right_idx = lidar_idx = -1
for j in range(p.getNumJoints(robot_id, physicsClientId=client)):
    info       = p.getJointInfo(robot_id, j, physicsClientId=client)
    joint_name = info[1].decode("utf-8")
    link_name  = info[12].decode("utf-8")
    if joint_name == "base_left_wheel_joint":
        left_idx = j
    elif joint_name == "base_right_wheel_joint":
        right_idx = j
    if link_name == "lidar":
        lidar_idx = j

print(f"Joints encontrados -> izq: {left_idx}, der: {right_idx}, lidar link: {lidar_idx}")
print("-" * 57)
print(f"{'Paso':>6}  {'LiDAR (m)':>10}  {'Vel_izq':>10}  {'Vel_der':>10}  {'V_lin (m/s)':>13}  {'V_ang (rad/s)':>14}")
print("-" * 75)

# ── Bucle principal ───────────────────────────────────────────────────────────
step = 0
try:
    while True:
        # Aplicar velocidades de giro
        for idx, vel in ((left_idx, VEL_LEFT), (right_idx, VEL_RIGHT)):
            if idx != -1:
                p.setJointMotorControl2(
                    robot_id, idx,
                    controlMode=p.VELOCITY_CONTROL,
                    targetVelocity=vel,
                    force=MAX_WHEEL_FORCE,
                    physicsClientId=client,
                )

        p.stepSimulation(physicsClientId=client)

        # ── Leer LiDAR ────────────────────────────────────────────────────────
        if lidar_idx != -1:
            lidar_pos = np.array(p.getLinkState(robot_id, lidar_idx,
                                                physicsClientId=client)[0])
            _, orn = p.getBasePositionAndOrientation(robot_id, physicsClientId=client)
            forward = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3) \
                      @ np.array([1.0, 0.0, 0.0])
            ray_end = lidar_pos + forward * LIDAR_RANGE
            hit = p.rayTest(lidar_pos.tolist(), ray_end.tolist(),
                            physicsClientId=client)
            lidar_dist = hit[0][2] * LIDAR_RANGE
        else:
            lidar_dist = -1.0

        # ── Leer velocidades de ruedas ────────────────────────────────────────
        v_left  = p.getJointState(robot_id, left_idx,  physicsClientId=client)[1] \
                  if left_idx  != -1 else 0.0
        v_right = p.getJointState(robot_id, right_idx, physicsClientId=client)[1] \
                  if right_idx != -1 else 0.0
        v_lineal = ((v_left + v_right) / 2.0) * WHEEL_RADIUS


        WHEEL_BASE = 0.45  # distancia entre ruedas en metros (del URDF: 0.225 * 2)

        v_lineal  = ((v_left + v_right) / 2.0) * WHEEL_RADIUS
        v_angular = ((v_right - v_left) / WHEEL_BASE) * WHEEL_RADIUS  # rad/s

                # Imprimir cada 48 pasos (~cada 0.2 s de simulación a 240 Hz)
        if step % 48 == 0:
            print(f"{step:>6}  {lidar_dist:>10.3f}  {v_left:>10.3f}  {v_right:>10.3f}  {v_lineal:>13.3f}  {v_angular:>14.3f}")
except KeyboardInterrupt:
    print("\nDetenido por el usuario.")
finally:
    p.disconnect(client)
