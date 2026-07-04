import supersuit as ss
from stable_baselines3 import PPO

from Entornos.environment import CustomEnvironment


def train():

    env = CustomEnvironment(n_robots=2, render_mode=None)
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=0, base_class="stable_baselines3")

    model = PPO(
        "MlpPolicy", env,
        verbose=1,
        learning_rate=0.0003,
        batch_size=256,
        gamma=0.99,
        device='cpu'
    )

    print("--- Comenzando el entrenamiento ---")
    model.learn(total_timesteps=100_000)
    print("--- Entrenamiento finalizado ---")

    model.save("pybullet_multiagent_policy")
    print("Modelo guardado como 'pybullet_multiagent_policy.zip'")
    env.close()


def eval_and_render():
    print("--- Iniciando Visualización ---")

    # render_mode='human' → PyBullet abre ventana interactiva (p.GUI)
    env = CustomEnvironment(n_robots=2, render_mode="human")
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=0, base_class="stable_baselines3")

    model = PPO.load("pybullet_multiagent_policy")
    obs = env.reset()

    try:
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(action)
            # La ventana GUI de PyBullet se actualiza sola
    except KeyboardInterrupt:
        print("Deteniendo visualización...")
    finally:
        env.close()


if __name__ == "__main__":
    train()
    eval_and_render()