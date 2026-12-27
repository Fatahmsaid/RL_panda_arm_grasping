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

# A2C agent - PandaReachDense-v3

Modele A2C entraine avec **Stable-Baselines3 2.9.2** sur
[PandaReachDense-v3](https://github.com/qgallouedec/panda-gym).

## Performances

| Metrique | Valeur |
|---|---:|
| Recompense moyenne | `-0.2722 +/- 0.1236` |
| Episodes d'evaluation | 10 |
| Timesteps d'entraînement | 100000 |
| Decision deterministe | Oui |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Utiliser le modele

Pour lancer une evaluation rapide:

```bash
python demo.py --episodes 10
```

Pour afficher l'environnement dans une fenetre graphique:

```bash
python demo.py --episodes 3 --render human
```

Pour enregistrer une demonstration MP4:

```bash
python -m pip install moviepy imageio-ffmpeg
python demo.py --episodes 2 --render rgb_array --video demo.mp4
```

Cela enregistre un fichier par episode dans `assets/`, avec une cadence de
10 images/s par defaut pour ralentir la lecture (sans ralentir l'execution du robot):

```bash
python demo.py --episodes 2 --render rgb_array --video assets/demo.mp4
```

Diminuez `--video-fps` pour ralentir davantage la video, ou augmentez-le pour
une lecture plus rapide et plus fluide:

```bash
python demo.py --episodes 2 --render rgb_array --video assets/demo.mp4 --video-fps 5
```

Exemple minimal en Python:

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

## Structure du modele

- `a2c-PandaReachDense-v3/` - checkpoint Stable-Baselines3
- `a2c-PandaReachDense-v3.zip` - archive du modele
- `vec_normalize.pkl` - statistiques de normalisation VecNormalize
- `config.json` - configuration de l'algorithme
- `results.json` - resultats d'evaluation
- `demo.py` - evaluation et enregistrement video

## Informations d'environnement

Le modele a ete entraine avec Python 3.13.18, PyTorch 2.14.1+cpu,
Gymnasium 1.4.0 et Stable-Baselines3 2.9.2.
