import os

# Workaround for Windows OpenMP duplicate runtime conflict.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch

from gridworld_env import GridWorldEnv
from dqn_model import DQN, DuelingDQN


def evaluate_model(model_path, model_cls, env_mode="player", num_episodes=3):
    """Evaluate trained model and record paths across multiple episodes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = GridWorldEnv(mode=env_mode)
    n_actions = 4
    state_dim = env.size * env.size

    # Load model
    policy_net = model_cls(input_dim=state_dim, num_actions=n_actions, hidden=128).to(device)
    policy_net.load_state_dict(torch.load(model_path, map_location=device))
    policy_net.eval()

    all_paths = []
    all_actions = []
    all_rewards = []

    for ep in range(num_episodes):
        state = env.reset()
        path = [env.player]
        actions_taken = []
        done = False
        ep_reward = 0.0

        while not done:
            with torch.no_grad():
                s = torch.from_numpy(state).float().unsqueeze(0).to(device)
                qvals = policy_net(s)
                action = int(qvals.argmax().item())

            next_state, reward, done, _ = env.step(action)
            path.append(env.player)
            actions_taken.append(action)
            state = next_state
            ep_reward += reward

        all_paths.append(path)
        all_actions.append(actions_taken)
        all_rewards.append(ep_reward)

    return {
        "paths": all_paths,
        "actions": all_actions,
        "rewards": all_rewards,
        "env": env,
    }


def visualize_paths(eval_result, title, save_path):
    """Visualize all paths from evaluation."""
    paths = eval_result["paths"]
    rewards = eval_result["rewards"]
    env = eval_result["env"]
    
    fig, axes = plt.subplots(1, len(paths), figsize=(5 * len(paths), 5))
    if len(paths) == 1:
        axes = [axes]

    for ep_idx, ax in enumerate(axes):
        path = paths[ep_idx]
        reward = rewards[ep_idx]

        # Draw grid
        for i in range(env.size + 1):
            ax.axhline(y=i, color="gray", linewidth=0.5)
            ax.axvline(x=i, color="gray", linewidth=0.5)

        # Draw walls
        for (r, c) in env.walls:
            rect = patches.Rectangle(
                (c, env.size - r - 1), 1, 1, linewidth=2, edgecolor="black", facecolor="black"
            )
            ax.add_patch(rect)
            ax.text(
                c + 0.5,
                env.size - r - 1 + 0.5,
                "W",
                ha="center",
                va="center",
                color="white",
                fontsize=10,
                fontweight="bold",
            )

        # Draw pit
        pit_r, pit_c = env.pit
        rect = patches.Rectangle(
            (pit_c, env.size - pit_r - 1),
            1,
            1,
            linewidth=2,
            edgecolor="red",
            facecolor="red",
            alpha=0.7,
        )
        ax.add_patch(rect)
        ax.text(
            pit_c + 0.5,
            env.size - pit_r - 1 + 0.5,
            "P",
            ha="center",
            va="center",
            color="white",
            fontsize=10,
            fontweight="bold",
        )

        # Draw goal
        goal_r, goal_c = env.goal
        rect = patches.Rectangle(
            (goal_c, env.size - goal_r - 1),
            1,
            1,
            linewidth=2,
            edgecolor="green",
            facecolor="lightgreen",
            alpha=0.7,
        )
        ax.add_patch(rect)
        ax.text(
            goal_c + 0.5,
            env.size - goal_r - 1 + 0.5,
            "G",
            ha="center",
            va="center",
            color="black",
            fontsize=10,
            fontweight="bold",
        )

        # Draw start position (first position in path)
        start_r, start_c = path[0]
        rect = patches.Rectangle(
            (start_c, env.size - start_r - 1),
            1,
            1,
            linewidth=2,
            edgecolor="blue",
            facecolor="lightblue",
            alpha=0.7,
        )
        ax.add_patch(rect)
        ax.text(
            start_c + 0.5,
            env.size - start_r - 1 + 0.5,
            "S",
            ha="center",
            va="center",
            color="black",
            fontsize=10,
            fontweight="bold",
        )

        # Draw path and arrows
        for i in range(len(path) - 1):
            r, c = path[i]
            next_r, next_c = path[i + 1]

            # Only draw arrow if position changed
            if (r, c) != (next_r, next_c):
                start_y = env.size - r - 1 + 0.5
                start_x = c + 0.5
                end_y = env.size - next_r - 1 + 0.5
                end_x = next_c + 0.5

                arrow = FancyArrowPatch(
                    (start_x, start_y),
                    (end_x, end_y),
                    arrowstyle="->",
                    mutation_scale=15,
                    linewidth=1.5,
                    color="purple",
                    alpha=0.6,
                )
                ax.add_patch(arrow)

        # Set axis properties
        ax.set_xlim(0, env.size)
        ax.set_ylim(0, env.size)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks(range(env.size + 1))
        ax.set_yticks(range(env.size + 1))
        ax.set_xlabel("Column", fontsize=10)
        ax.set_ylabel("Row", fontsize=10)
        
        # Better success criterion: check if final position equals goal
        is_success = reached_goal(path, env.goal)
        status = "✓ SUCCESS" if is_success else "✗ FAILED"
        ax.set_title(f"Episode {ep_idx + 1}\nReward={reward:.1f} {status}", fontsize=11, fontweight="bold")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Path visualization saved to {save_path}")


def reached_goal(path, goal):
    """Check if final position equals goal."""
    return path[-1] == goal


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("\n===== Evaluating DQN Variants (player mode, 3 episodes each) =====\n")

    variants = [
        ("Basic DQN", "basic_dqn_seed0.pth", DQN, "basic_dqn_paths.png"),
        ("Double DQN", "double_dqn_seed0.pth", DQN, "double_dqn_paths.png"),
        ("Dueling DQN", "dueling_dqn_seed0.pth", DuelingDQN, "dueling_dqn_paths.png"),
    ]

    for name, model_path, model_cls, save_path in variants:
        print(f"Evaluating {name} from {model_path}...")
        result = evaluate_model(model_path, model_cls, env_mode="player", num_episodes=3)
        visualize_paths(result, f"{name} - Paths (player mode)", save_path)
        
        rewards = result["rewards"]
        paths = result["paths"]
        env = result["env"]
        avg_reward = np.mean(rewards)
        success_count = sum(1 for path in paths if reached_goal(path, env.goal))
        print(f"  Episodes rewards: {rewards}")
        print(f"  Average reward: {avg_reward:.2f}")
        print(f"  Success count (reached goal): {success_count}/3\n")


if __name__ == "__main__":
    main()
