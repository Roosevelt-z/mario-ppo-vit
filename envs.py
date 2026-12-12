from collections import deque
from functools import partial
import warnings

import gym
from gym.vector import AsyncVectorEnv, SyncVectorEnv
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
import numpy as np
from PIL import Image


ACTIONS = [
    ["right"],            # 0: 向右走（并释放 A）
    ["right", "A"],       # 1: 向右跳
    ["right", "B"],       # 2: 向右加速跑（并释放 A）
    ["right", "A", "B"],  # 3: 向右加速大跳
    ["A"],                # 4: 原地跳（靠近高水管时起跳）
]


class StackFrames(gym.Wrapper):
    def __init__(self, env, num_frames):
        super().__init__(env)
        self.num_frames = num_frames
        self.frames = deque(maxlen=num_frames)
        obs_shape = env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(num_frames, *obs_shape),
            dtype=np.uint8,
        )

    def reset(self, **kwargs):
        next_obs, info = self.env.reset(**kwargs)
        self.frames.clear()
        self.frames.extend([next_obs] * self.num_frames)
        return np.stack(self.frames, axis=0), info

    def step(self, action):
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(next_obs)
        return np.stack(self.frames, axis=0), reward, terminated, truncated, info


class GrayResize(gym.ObservationWrapper):
    def __init__(self, env, image_size):
        super().__init__(env)
        self.image_size = image_size
        self.observation_space = gym.spaces.Box(
            low=0,
            high=255,
            shape=(image_size, image_size),
            dtype=np.uint8,
        )

    def observation(self, obs):
        image = Image.fromarray(obs).convert("L")
        image = image.resize(
            (self.image_size, self.image_size),
            resample=Image.Resampling.BILINEAR,
        )
        return np.array(image, dtype=np.uint8)


class MarioJoypadSpace(JoypadSpace):
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


class ActionRepeat(gym.Wrapper):
    def __init__(self, env, repeat):
        super().__init__(env)
        self.repeat = repeat

    def step(self, action):
        total_reward = 0.0
        for _ in range(self.repeat):
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        return next_obs, total_reward, terminated, truncated, info


class EpisodeControl(gym.Wrapper):
    """Terminate on single life loss, truncate when stuck, and reward flag clear."""

    def __init__(self, env, max_stuck_steps=80, flag_bonus=50.0):
        super().__init__(env)
        self.max_stuck_steps = max_stuck_steps
        self.flag_bonus = flag_bonus
        self.last_life = None
        self.best_x = 0
        self.stuck_steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_life = info.get("life")
        self.best_x = info.get("x_pos", 0)
        self.stuck_steps = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        life = info.get("life")
        if self.last_life is not None and life is not None and life < self.last_life:
            terminated = True
        self.last_life = life

        if info.get("flag_get"):
            reward += self.flag_bonus
            terminated = True

        x_pos = info.get("x_pos", self.best_x)
        if x_pos > self.best_x:
            self.best_x = x_pos
            self.stuck_steps = 0
        else:
            self.stuck_steps += 1

        if (
            self.max_stuck_steps > 0
            and self.stuck_steps >= self.max_stuck_steps
            and not terminated
        ):
            truncated = True

        return obs, reward, terminated, truncated, info


def make_env(cfg, render=False):
    warnings.filterwarnings("ignore", category=UserWarning, module="gym")
    warnings.filterwarnings("ignore", category=DeprecationWarning, module="gym")
    env = gym_super_mario_bros.make(
        cfg.env_id,
        render_mode="rgb_array" if render else None,
        apply_api_compatibility=True,
    )
    env = MarioJoypadSpace(env, ACTIONS)
    env = ActionRepeat(env, cfg.action_repeat)
    env = EpisodeControl(env, max_stuck_steps=cfg.max_stuck_steps)
    env = GrayResize(env, cfg.image_size)
    return StackFrames(env, cfg.frame_stack)


def make_vec_env(cfg, num_envs, asynchronous=True):
    env_fns = [partial(make_env, cfg, render=False) for _ in range(num_envs)]
    if asynchronous and num_envs > 1:
        return AsyncVectorEnv(env_fns)
    return SyncVectorEnv(env_fns)
