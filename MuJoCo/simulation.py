"""
simulation.py - Simulación manual multi-robot con visor MuJoCo + OpenCV.
"""
import sys
sys.path = [p for p in sys.path if "opt/ros" not in p]
import os
import time
import cv2
import numpy as np
import mujoco
import mujoco.viewer

from MuJoCo.Modelos.robot_design import generate_robot_xml, ROBOT_TYPES

os.environ["MUJOCO_GL"] = "glfw"

# ── Configuración ────────────────────────────────────────────────────────────

ROBOT_CONFIGS = [
    {"name": "explorer", "type": "basico", "pos": [0,  1.5, 0.1], "color": [0, 0.6, 0, 1]},
    {"name": "guardian", "type": "basico", "pos": [0, -1.5, 0.1], "color": [0, 0,   1, 1]},
]


# ── Lógica de control ────────────────────────────────────────────────────────

def compute_action(robot) -> tuple[str, np.ndarray]:
    """Control reactivo simple basado en LiDAR."""
    dist = robot.get_lidar_distance()
    if dist is None:
        return "SIN SENSOR", np.array([0.0, 0.0])
    if dist < 0.6:
        return "GIRANDO",   np.array([-2.0,  2.0])
    return "AVANZANDO",     np.array([ 2.0,  2.0])


# ── Panel HUD ────────────────────────────────────────────────────────────────

def draw_panel(controllers: dict, sim_time: float, paused: bool) -> np.ndarray:
    panel = np.zeros((160, 800, 3), dtype=np.uint8)
    status_color = (0, 0, 255) if paused else (0, 255, 0)

    cv2.putText(panel, "SIMULACIÓN MULTI-ROBOT",       (20, 30),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(panel, "q=Salir  p=Pausa  r=Reset",    (20, 60),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(panel, f"{'PAUSADO' if paused else 'CORRIENDO'}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
    cv2.putText(panel, f"t = {sim_time:.1f}s  robots = {len(controllers)}", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return panel


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Generando escena...")
    xml   = generate_robot_xml(ROBOT_CONFIGS)
    model = mujoco.MjModel.from_xml_string(xml)
    data  = mujoco.MjData(model)

    # Controladores
    controllers = {
        cfg["name"]: ROBOT_TYPES[cfg["type"]](model, data, cfg["name"], cfg)
        for cfg in ROBOT_CONFIGS
    }
    for ctrl in controllers.values():
        ctrl.init_renderer()

    # Ventanas OpenCV
    cv2.namedWindow("Panel", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Panel", 800, 160)
    for name in controllers:
        cv2.namedWindow(f"Cam {name}", cv2.WINDOW_NORMAL)
        cv2.resizeWindow(f"Cam {name}", 640, 480)

    paused   = False
    sim_time = 0.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        print("Simulación iniciada. Pulsa 'q' para salir.")

        while viewer.is_running():
            t0 = time.time()

            if not paused:
                for name, ctrl in controllers.items():
                    estado, action = compute_action(ctrl)
                    ctrl.set_action(action)

                    img = ctrl.get_camera_image()
                    dist = ctrl.get_lidar_distance()
                    cv2.putText(img, f"{name}  {estado}",       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    cv2.putText(img, f"LiDAR: {dist:.2f} m" if dist else "LiDAR: --", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
                    cv2.imshow(f"Cam {name}", img)

                mujoco.mj_step(model, data)
                viewer.sync()
                sim_time += model.opt.timestep

            cv2.imshow("Panel", draw_panel(controllers, sim_time, paused))

            key = cv2.waitKey(1) & 0xFF
            if   key == ord("q"): break
            elif key == ord("p"): paused = not paused
            elif key == ord("r"): mujoco.mj_resetData(model, data); sim_time = 0.0

            # Mantener tiempo real
            dt = model.opt.timestep - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)

    cv2.destroyAllWindows()
    print(f"Simulación finalizada — {sim_time:.1f}s")


if __name__ == "__main__":
    main()
