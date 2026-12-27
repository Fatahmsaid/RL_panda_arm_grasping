import argparse
from pathlib import Path

import gymnasium as gym
import panda_gym
from stable_baselines3 import A2C
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.vec_env import VecVideoRecorder


MODEL_DIR = Path(__file__).with_name("a2c-PandaReachDense-v3")
MODEL_ZIP = Path(__file__).with_name("a2c-PandaReachDense-v3.zip")
NORMALIZATION_FILE = Path(__file__).with_name("vec_normalize.pkl")


def resolve_model() -> Path:
    policy_file = MODEL_DIR / "policy.pth"
    if (
        policy_file.exists()
        and not policy_file.read_text(errors="replace").startswith("version ")
    ):
        return MODEL_DIR
    if (
        MODEL_ZIP.exists()
        and not MODEL_ZIP.read_text(errors="replace").startswith("version ")
    ):
        return MODEL_ZIP
    raise FileNotFoundError(
        "Les poids du modele ne sont pas disponibles localement. "
        "Recuperez-les depuis Git LFS ou placez les fichiers du modele dans "
        "'a2c-PandaReachDense-v3/'."
    )


def make_env(render_mode: str) -> DummyVecEnv:
    def _make_env():
        return gym.make("PandaReachDense-v3", render_mode=render_mode)

    return DummyVecEnv([_make_env])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained Panda A2C model.")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--render", choices=("human", "rgb_array"), default="rgb_array")
    parser.add_argument("--video", type=Path)
    args = parser.parse_args()

    env = make_env(args.render)
    env = VecNormalize.load(str(NORMALIZATION_FILE), env)
    env.training = False
    env.norm_reward = False

    model = A2C.load(str(resolve_model()), env=env)

    video_recorder = None
    if args.video:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        video_recorder = VecVideoRecorder(
            env,
            str(args.video.parent),
            record_video_trigger=lambda step: step == 0,
            video_length=args.episodes * 200,
            name_prefix=args.video.stem,
        )
        env = video_recorder

    completed = 0
    rewards = []

    while completed < args.episodes:
        observation = env.reset()
        episode_reward = 0.0

        for _ in range(200):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, done, info = env.step(action)
            episode_reward += float(reward[0])

            if done[0]:
                completed += 1
                rewards.append(episode_reward)
                print(
                    f"Episode {completed}/{args.episodes}: "
                    f"reward={episode_reward:.3f}, success={bool(info[0].get('is_success', False))}"
                )
                break

    env.close()

    if rewards:
        mean_reward = sum(rewards) / len(rewards)
        print(f"Mean reward: {mean_reward:.3f}")
        if args.video:
            print(f"Video saved to: {args.video}")


if __name__ == "__main__":
    main()
