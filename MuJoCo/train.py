"""
train.py - Entrenamiento y visualización con PPO (Stable Baselines 3).
"""

import supersuit as ss
from stable_baselines3 import PPO

from Entornos.environment import CustomEnvironment

MODEL_PATH = "mujoco_multiagent_policy"


def make_vec_env(render_mode=None):
    """Construye el entorno vectorizado que espera SB3."""
    env = CustomEnvironment(render_mode=render_mode)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=0, base_class="stable_baselines3")
    return env


def train():
    env = make_vec_env(render_mode=None)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        batch_size=256,
        gamma=0.99,
    )

    print("── Entrenando ──────────────────────────────")
    model.learn(total_timesteps=100000)
    print("── Entrenamiento finalizado ────────────────")

    model.save(MODEL_PATH)
    print(f"Modelo guardado en '{MODEL_PATH}.zip'")
    env.close()


def evaluate():
    print("── Visualizando política aprendida ─────────")
    env   = make_vec_env(render_mode="human")
    model = PPO.load(MODEL_PATH)
    obs   = env.reset()

    try:
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _ = env.step(action)
            env.render()
    except KeyboardInterrupt:
        print("Detenido.")
    finally:
        env.close()


if __name__ == "__main__":
    train()
    evaluate()
