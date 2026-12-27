---
library_name: stable-baselines3
tags:
- PandaReachDense-v3
- deep-reinforcement-learning
- reinforcement-learning
- stable-baselines3
model-index:
- name: A2C
  results:
  - task:
      type: reinforcement-learning
      name: reinforcement-learning
    dataset:
      name: PandaReachDense-v3
      type: PandaReachDense-v3
    metrics:
    - type: mean_reward
      value: -0.27 +/- 0.12
      name: mean_reward
      verified: false
---

# A2C Agent for PandaReachDense-v3

![PandaReachDense-v3 Demo](assets/panda.png)

An A2C model trained with **Stable-Baselines3 2.9.2** on
[PandaReachDense-v3](https://github.com/qgallouedec/panda-gym).

## Performance

| Metric | Value |
|---|---:|
| Mean reward | `-0.2722 +/- 0.1236` |
| Evaluation episodes | 10 |
| Training timesteps | 100,000 |
| Deterministic actions | Yes |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the model

Run a quick evaluation:

```bash
python demo.py --episodes 10
```

Display the environment in a window:

```bash
python demo.py --episodes 3 --render human
```

To record an MP4 demonstration:

```bash
python -m pip install moviepy imageio-ffmpeg
python demo.py --episodes 2 --render rgb_array --video demo.mp4
```

This records one file per episode in `assets/`. Playback defaults to 10 FPS
to slow down the video without slowing down the robot simulation:

```bash
python demo.py --episodes 2 --render rgb_array --video assets/demo.mp4
```

Decrease `--video-fps` to slow the video down further, or increase it for
faster, smoother playback:

```bash
python demo.py --episodes 2 --render rgb_array --video assets/demo.mp4 --video-fps 5
```

Minimal Python example:

```python
import panda_gym
import gymnasium as gym
from stable_baselines3 import A2C
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

env = DummyVecEnv([
    lambda: gym.make("PandaReachDense-v3", render_mode="rgb_array")
])
env = VecNormalize.load("vec_normalize.pkl", env)
env.training = False
env.norm_reward = False

model = A2C.load("a2c-PandaReachDense-v3")
observation = env.reset()

action, _ = model.predict(observation, deterministic=True)
observation, reward, done, info = env.step(action)
```

## Model files

- `a2c-PandaReachDense-v3/` - Stable-Baselines3 checkpoint
- `a2c-PandaReachDense-v3.zip` - model archive
- `vec_normalize.pkl` - VecNormalize statistics
- `config.json` - algorithm configuration
- `results.json` - evaluation results
- `demo.py` - evaluation and video recording

## Environment details

The model was trained with Python 3.13.18, PyTorch 2.14.1+cpu,
Gymnasium 1.4.0, and Stable-Baselines3 2.9.2.
