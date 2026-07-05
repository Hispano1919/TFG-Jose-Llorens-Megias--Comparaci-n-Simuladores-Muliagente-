"""
run.py — Lanzador independiente para cada simulador.

Uso:
    python run.py mujoco   train
    python run.py pybullet train  --timesteps 200000
    python run.py gazebo   train  --timesteps 50000
    python run.py mujoco   eval
    python run.py pybullet eval
    python run.py gazebo   eval

Opciones:
    --timesteps  N     Pasos de entrenamiento (default: 100000)
    --model      PATH  Ruta del modelo a guardar/cargar (default: <sim>_policy)
"""

import argparse
import os
import sys

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ROS_SETUP = PROJECT_ROOT / "ros2_ws" / "install" / "setup.bash"

# ── Limpiar paths de ROS2 para evitar conflicto de numpy con miniconda ────────
_ros_paths = [p for p in sys.path if 'ros' in p.lower() or 'jazzy' in p.lower()]
for _p in _ros_paths:
    sys.path.remove(_p)

# ── Rutas ─────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
MUJOCO_ENV    = os.path.join(BASE_DIR, "MuJoCo", "Entornos")
PYBULLET_ENV  = os.path.join(BASE_DIR, "Pybullet", "Entornos")
GAZEBO_ENV    = os.path.join(BASE_DIR, "ros2_ws", "install",
                             "my_robot_rl", "lib", "python3.12", "site-packages")

# ── Carga dinámica del entorno correcto ───────────────────────────────────────
def load_env(simulator: str, render: bool = False):
    mode = "human" if render else None

    if simulator == "mujoco":
        sys.path.insert(0, MUJOCO_ENV)
        sys.path.insert(0, BASE_DIR)
        from environment import CustomEnvironment
        return CustomEnvironment, {"render_mode": mode}

    elif simulator == "pybullet":
        sys.path.insert(0, PYBULLET_ENV)
        from environment import CustomEnvironment
        return CustomEnvironment, {"n_robots": 2, "render_mode": mode}

    elif simulator == "gazebo":
        # Si estamos en Python 3.13 (miniconda), relanzar con Python 3.12 (ROS2)
        if sys.version_info.minor >= 13:
            import subprocess, os, signal
            ros2_cmd = (
                f"source /opt/ros/jazzy/setup.bash && "
                f"source '{str(ROS_SETUP)}' && "
                f"__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json "
                f"python3 {' '.join(sys.argv)}"
            )
            result = subprocess.run(
                ["bash", "-c", ros2_cmd],
                env={k: v for k, v in os.environ.items()
                    if "PYTHONPATH" not in k}
            )
            sys.exit(result.returncode)

        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        sys.path.insert(0, GAZEBO_ENV)
        from my_robot_rl.environment import CustomEnvironment
        return CustomEnvironment, {}
    else:
        raise ValueError(f"Simulador desconocido: {simulator}")


def make_vec(EnvClass, kwargs):
    import supersuit as ss
    env = EnvClass(**kwargs)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=0, base_class="stable_baselines3")
    return env


# ── Entrenamiento ─────────────────────────────────────────────────────────────
def train(simulator: str, timesteps: int, model_path: str):
    import warnings
    warnings.filterwarnings("ignore")

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecMonitor

    EnvClass, kwargs = load_env(simulator, render=False)
    env = make_vec(EnvClass, kwargs)
    env = VecMonitor(env)

    model = PPO(
        "MlpPolicy", env,
        verbose=1,
        learning_rate=3e-4,
        batch_size=256,
        gamma=0.99,
        device="cpu",
        tensorboard_log=f"./tb_logs/{simulator}/"
    )

    print(f"\n{'═'*50}")
    print(f"  ENTRENANDO: {simulator.upper()}")
    print(f"  Timesteps : {timesteps:,}")
    print(f"  Modelo    : {model_path}")
    print(f"{'═'*50}\n")

    model.learn(total_timesteps=timesteps, tb_log_name="ppo")
    model.save(model_path)
    env.close()

    print(f"\n✓ Modelo guardado en {model_path}.zip")
    print(f"  TensorBoard: tensorboard --logdir ./tb_logs/{simulator}/")


# ── Evaluación ────────────────────────────────────────────────────────────────
def evaluate(simulator: str, model_path: str):
    import warnings
    warnings.filterwarnings("ignore")

    from stable_baselines3 import PPO

    EnvClass, kwargs = load_env(simulator, render=True)
    env = make_vec(EnvClass, kwargs)

    if not os.path.exists(model_path + ".zip"):
        print(f"✗ No se encontró el modelo: {model_path}.zip")
        print(f"  Entrena primero con: python run.py {simulator} train")
        sys.exit(1)

    model = PPO.load(model_path + ".zip", env=env, device="cpu")
    obs   = env.reset()

    print(f"\n{'═'*50}")
    print(f"  EVALUANDO: {simulator.upper()}")
    print(f"  Modelo   : {model_path}.zip")
    print(f"{'═'*50}")
    print("  Ctrl+C para detener\n")

    episode      = 0
    step_count   = 0
    ep_reward    = 0.0

    try:
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(action)

            ep_reward  += float(rewards[0])
            step_count += 1

            if dones[0]:
                episode += 1
                print(f"  Ep {episode:3d} | steps={step_count:4d} | reward_total={ep_reward:.3f}")
                step_count = 0
                ep_reward  = 0.0

    except KeyboardInterrupt:
        print("\n  Evaluación detenida.")
    finally:
        env.close()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Lanzador de entrenamiento/evaluación por simulador.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Ejemplos:
  python run.py mujoco   train
  python run.py pybullet train --timesteps 200000
  python run.py gazebo   train --timesteps 50000
  python run.py mujoco   eval
  python run.py pybullet eval  --model mi_modelo
        """
    )
    parser.add_argument(
        "simulator",
        choices=["mujoco", "pybullet", "gazebo"],
        help="Simulador a usar"
    )
    parser.add_argument(
        "mode",
        choices=["train", "eval"],
        help="Modo: entrenar o evaluar"
    )
    parser.add_argument(
        "--timesteps", type=int, default=100_000,
        help="Pasos de entrenamiento (default: 100000)"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Ruta del modelo sin extensión (default: <simulador>_policy)"
    )

    args = parser.parse_args()
    model_path = args.model or f"{args.simulator}_policy"

    if args.mode == "train":
        train(args.simulator, args.timesteps, model_path)
    else:
        evaluate(args.simulator, model_path)


if __name__ == "__main__":
    main()
