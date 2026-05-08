import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
from gridworld_env import GridWorldEnv
from dqn_model import DQN


def evaluate_model(model_path="dqn_gridworld.pth", num_episodes=1):
    """Evaluate trained model and visualize path."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = GridWorldEnv()
    n_actions = 4
    state_dim = env.size * env.size

    # Load model
    policy_net = DQN(input_dim=state_dim, num_actions=n_actions).to(device)
    policy_net.load_state_dict(torch.load(model_path, map_location=device))
    policy_net.eval()

    # Run episode and record path
    state = env.reset()
    path = [env.player]
    actions_taken = []
    done = False

    while not done:
        with torch.no_grad():
            s = torch.from_numpy(state).float().unsqueeze(0).to(device)
            qvals = policy_net(s)
            action = int(qvals.argmax().item())

        next_state, reward, done, _ = env.step(action)
        path.append(env.player)
        actions_taken.append(action)
        state = next_state

    return path, actions_taken, env


def visualize_path(path, actions, env, save_path="path_visualization.png"):
    """Visualize the path taken by the model with arrows."""
    fig, ax = plt.subplots(figsize=(10, 10))

    # Draw grid
    for i in range(env.size + 1):
        ax.axhline(y=i, color="gray", linewidth=0.5)
        ax.axvline(x=i, color="gray", linewidth=0.5)

    # Draw walls
    for (r, c) in env.walls:
        rect = patches.Rectangle((c, env.size - r - 1), 1, 1, linewidth=2, edgecolor="black", facecolor="black")
        ax.add_patch(rect)
        ax.text(c + 0.5, env.size - r - 1 + 0.5, "W", ha="center", va="center", color="white", fontsize=12, fontweight="bold")

    # Draw pit
    pit_r, pit_c = env.pit
    rect = patches.Rectangle((pit_c, env.size - pit_r - 1), 1, 1, linewidth=2, edgecolor="red", facecolor="red", alpha=0.7)
    ax.add_patch(rect)
    ax.text(pit_c + 0.5, env.size - pit_r - 1 + 0.5, "P", ha="center", va="center", color="white", fontsize=12, fontweight="bold")

    # Draw goal
    goal_r, goal_c = env.goal
    rect = patches.Rectangle((goal_c, env.size - goal_r - 1), 1, 1, linewidth=2, edgecolor="green", facecolor="lightgreen", alpha=0.7)
    ax.add_patch(rect)
    ax.text(goal_c + 0.5, env.size - goal_r - 1 + 0.5, "G", ha="center", va="center", color="black", fontsize=12, fontweight="bold")

    # Draw start position
    start_r, start_c = env.player_start
    rect = patches.Rectangle((start_c, env.size - start_r - 1), 1, 1, linewidth=2, edgecolor="blue", facecolor="lightblue", alpha=0.7)
    ax.add_patch(rect)
    ax.text(start_c + 0.5, env.size - start_r - 1 + 0.5, "S", ha="center", va="center", color="black", fontsize=12, fontweight="bold")

    # Draw path and arrows
    action_map = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}  # up, down, left, right
    action_names = {0: "↑", 1: "↓", 2: "←", 3: "→"}

    for i in range(len(path) - 1):
        r, c = path[i]
        next_r, next_c = path[i + 1]

        # Only draw arrow if position changed (not blocked by wall)
        if (r, c) != (next_r, next_c):
            start_y = env.size - r - 1 + 0.5
            start_x = c + 0.5
            end_y = env.size - next_r - 1 + 0.5
            end_x = next_c + 0.5

            arrow = FancyArrowPatch(
                (start_x, start_y),
                (end_x, end_y),
                arrowstyle="->",
                mutation_scale=20,
                linewidth=2,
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
    ax.set_xlabel("Column", fontsize=12)
    ax.set_ylabel("Row", fontsize=12)
    ax.set_title("DQN Trained Model Path Visualization\nS=Start, G=Goal, P=Pit, W=Wall", fontsize=14, fontweight="bold")

    # Add legend
    legend_elements = [
        patches.Patch(facecolor="lightblue", edgecolor="blue", label="Start"),
        patches.Patch(facecolor="lightgreen", edgecolor="green", label="Goal"),
        patches.Patch(facecolor="red", edgecolor="red", label="Pit"),
        patches.Patch(facecolor="black", edgecolor="black", label="Wall"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", bbox_to_anchor=(1.05, 1))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Path visualization saved to {save_path}")
    plt.show()

    # Print path details
    print(f"\nPath taken (total steps: {len(path) - 1}):")
    for i in range(len(path)):
        if i < len(actions):
            print(f"Step {i}: Position {path[i]} -> Action {actions[i]} ({action_names.get(actions[i], '?')})")
        else:
            print(f"Step {i}: Position {path[i]} (Final)")


if __name__ == "__main__":
    import sys
    model_path = sys.argv[1] if len(sys.argv) > 1 else "dqn_gridworld.pth"
    print(f"Evaluating model: {model_path}")
    path, actions, env = evaluate_model(model_path)
    visualize_path(path, actions, env)
