from my_robot_rl.environment import CustomEnvironment
import supersuit as ss
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor

def train():
    env = CustomEnvironment()
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=0, base_class="stable_baselines3")
    env = VecMonitor(env)

    model = PPO(
        "MlpPolicy", env,
        verbose=1,
        learning_rate=3e-4,
        batch_size=256,
        gamma=0.99,
        device='cpu',
        tensorboard_log="./tb_logs/"
    )

    print("--- Comenzando entrenamiento ---")
    model.learn(total_timesteps=100_000, tb_log_name="ppo_marl")
    model.save("gazebo_marl_policy")
    print("--- Modelo guardado ---")
    env.close()


def eval_and_render():
    print("--- Iniciando evaluación ---")
    env = CustomEnvironment()
    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, 1, num_cpus=0, base_class="stable_baselines3")

    model = PPO.load("gazebo_marl_policy", device='cpu')
    obs = env.reset()

    try:
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(action)
    except KeyboardInterrupt:
        print("Deteniendo evaluación...")
    finally:
        env.close()


if __name__ == "__main__":
    train()
    eval_and_render()