from dataclasses import dataclass


@dataclass
class Config:
    env_id: str = "SuperMarioBros-1-1-v0"
    seed: int = 42
    image_size: int = 84
    frame_stack: int = 4
    action_repeat: int = 4
    max_stuck_steps: int = 80
