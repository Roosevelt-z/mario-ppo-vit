from config import Config
from envs import make_env


def main():
    cfg = Config()
    env = make_env(cfg)

    try:
        obs, info = env.reset(seed=cfg.seed)
        print("第一帧", obs.shape, obs.dtype)
        print("动作空间", env.action_space)

        for step in range(300):
            next_obs, reward, terminated, truncated, info = env.step(0)

            if terminated or truncated:
                print("回合结束", step + 1, info.get("x_pos"))
                obs, info = env.reset()
                print("新回合第一帧", obs.shape)
                break
        else:
            raise RuntimeError("300 步内没有观察到回合结束")
    finally:
        env.close()


if __name__ == "__main__":
    main()
