import os

# Workaround for Windows OpenMP duplicate runtime conflict (PyTorch/NumPy/Matplotlib).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import numpy as np
import matplotlib.pyplot as plt

from dqn_variants import BasicDQN, DoubleDQN, DuelingDQNAgent


def moving_average(values, window=20):
    if window <= 1:
        return np.array(values, dtype=np.float32)
    arr = np.array(values, dtype=np.float32)
    out = np.zeros_like(arr)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = np.mean(arr[start : i + 1])
    return out


def run_single_variant(name, trainer_cls, episodes, seeds, trainer_kwargs):
    seed_rewards = []
    print(f"\n===== Training {name} =====")
    for seed in seeds:
        trainer = trainer_cls(**trainer_kwargs)
        result = trainer.train(episodes=episodes, seed=seed, verbose=False)
        rewards = np.array(result["rewards"], dtype=np.float32)
        seed_rewards.append(rewards)

        model_path = f"{name.lower().replace(' ', '_')}_seed{seed}.pth"
        np.save(f"{name.lower().replace(' ', '_')}_seed{seed}_rewards.npy", rewards)

        # Save trained model for later evaluation.
        import torch

        torch.save(result["model"].state_dict(), model_path)
        print(f"seed={seed:2d} final50_avg={np.mean(rewards[-50:]):.2f} saved={model_path}")

    stacked = np.stack(seed_rewards, axis=0)
    mean_rewards = stacked.mean(axis=0)
    std_rewards = stacked.std(axis=0)

    return {
        "name": name,
        "mean": mean_rewards,
        "std": std_rewards,
        "all": stacked,
    }


def summarize_convergence(stats, success_threshold=6.0):
    smoothed = moving_average(stats["mean"], window=20)
    idx = np.where(smoothed >= success_threshold)[0]
    reach_ep = int(idx[0] + 1) if len(idx) > 0 else -1
    stable_score = float(np.std(stats["all"][:, -100:]))
    return reach_ep, stable_score


def plot_results(all_stats, episodes, save_path):
    x = np.arange(1, episodes + 1)
    plt.figure(figsize=(11, 6))

    colors = {
        "Basic DQN": "tab:blue",
        "Double DQN": "tab:orange",
        "Dueling DQN": "tab:green",
    }

    for stats in all_stats:
        mean_curve = moving_average(stats["mean"], window=20)
        std_curve = moving_average(stats["std"], window=20)
        c = colors.get(stats["name"], None)
        plt.plot(x, mean_curve, label=stats["name"], linewidth=2.2, color=c)
        plt.fill_between(x, mean_curve - std_curve, mean_curve + std_curve, alpha=0.15, color=c)

    plt.axhline(6.0, linestyle="--", linewidth=1.2, color="gray", label="Success Threshold")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward (Moving Avg, w=20)")
    plt.title("HW3-2: Basic DQN vs DDQN vs Dueling DQN (player mode)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--env-mode", type=str, default="player", choices=["static", "player"])
    parser.add_argument("--out", type=str, default="dqn_variants_convergence.png")
    args = parser.parse_args()

    trainer_kwargs = {
        "env_mode": args.env_mode,
        "hidden": 128,
        "gamma": 0.99,
        "lr": 1e-3,
        "batch_size": 64,
        "capacity": 12000,
        "target_update": 10,
    }

    variants = [
        ("Basic DQN", BasicDQN),
        ("Double DQN", DoubleDQN),
        ("Dueling DQN", DuelingDQNAgent),
    ]

    all_stats = []
    for name, cls in variants:
        stats = run_single_variant(name, cls, args.episodes, args.seeds, trainer_kwargs)
        all_stats.append(stats)

    plot_results(all_stats, args.episodes, args.out)

    print("\n===== Convergence Summary =====")
    for stats in all_stats:
        reach_ep, stable_score = summarize_convergence(stats)
        r50 = float(np.mean(stats["mean"][-50:]))
        ep_text = str(reach_ep) if reach_ep > 0 else "Not reached"
        print(
            f"{stats['name']:12s} | reach_threshold_ep={ep_text:>11s} | "
            f"final50_mean={r50:6.2f} | stability_std(last100)={stable_score:.3f}"
        )

    print(f"\nPlot saved to: {args.out}")


if __name__ == "__main__":
    main()
