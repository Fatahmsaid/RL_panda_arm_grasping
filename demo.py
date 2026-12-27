import argparse
import zipfile
from pathlib import Path

import gymnasium as gym
import panda_gym
from stable_baselines3 import A2C
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


MODEL_DIR = Path(__file__).with_name("a2c-PandaReachDense-v3")
MODEL_ZIP = Path(__file__).with_name("a2c-PandaReachDense-v3.zip")
NORMALIZATION_FILE = Path(__file__).with_name("vec_normalize.pkl")


def resolve_model() -> Path:
    if MODEL_ZIP.is_file() and zipfile.is_zipfile(MODEL_ZIP):
        return MODEL_ZIP
    raise FileNotFoundError(
        "L'archive du modele est absente ou invalide. "
        "Recuperez a2c-PandaReachDense-v3.zip depuis Git LFS."
    )


def make_env(
    render_mode: str,
    video_folder: Path | None = None,
    video_prefix: str = "demo",
    episodes: int = 1,
    video_fps: int = 10,
) -> DummyVecEnv:
    def _make_env():
        env = gym.make(
            "PandaReachDense-v3",
            render_mode="rgb_array" if video_folder else render_mode,
        )
        if video_folder is not None:
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=str(video_folder),
                episode_trigger=lambda episode_id: episode_id < episodes,
                name_prefix=video_prefix,
                fps=video_fps,
            )
        return env

    return DummyVecEnv([_make_env])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained Panda A2C model.")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--render", choices=("human", "rgb_array"), default="rgb_array")
    parser.add_argument("--video", type=Path)
    parser.add_argument(
        "--video-fps",
        type=int,
        default=10,
        help="Playback frame rate for saved video (default: 10; lower is slower).",
    )
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.video_fps < 1:
        parser.error("--video-fps must be at least 1")

    if args.video:
        args.video.parent.mkdir(parents=True, exist_ok=True)

    env = make_env(
        args.render,
        video_folder=args.video.parent if args.video else None,
        video_prefix=args.video.stem if args.video else "demo",
        episodes=args.episodes,
        video_fps=args.video_fps,
    )
    env = VecNormalize.load(str(NORMALIZATION_FILE), env)
    env.training = False
    env.norm_reward = False

    model = A2C.load(str(resolve_model()), env=env)

    completed = 0
    rewards = []
    episode_reward = 0.0
    episode_steps = 0
    observation = env.reset()

    while completed < args.episodes:
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, done, info = env.step(action)
        episode_reward += float(reward[0])
        episode_steps += 1

        if done[0] or episode_steps >= 200:
            completed += 1
            rewards.append(episode_reward)
            print(
                f"Episode {completed}/{args.episodes}: "
                f"reward={episode_reward:.3f}, success={bool(info[0].get('is_success', False))}"
            )
            episode_reward = 0.0
            episode_steps = 0
            if not done[0]:
                observation = env.reset()

    env.close()

    if rewards:
        mean_reward = sum(rewards) / len(rewards)
        print(f"Mean reward: {mean_reward:.3f}")
        if args.video:
            print(
                f"Video(s) saved to: {args.video.parent / (args.video.stem + '-episode-*.mp4')} "
                f"({args.video_fps} FPS)"
            )


if __name__ == "__main__":
    main()
