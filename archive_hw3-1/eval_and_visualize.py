import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
from gridworld_env import GridWorldEnv
from dqn_model import DQN


def load_model(model_path, device):
    """Load the trained model."""
    env = GridWorldEnv()
    state_dim = env.size * env.size
    model = DQN(input_dim=state_dim, num_actions=4).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, env


def get_path(model, env, device, max_steps=200):
    """Get the path taken by the trained model."""
    state = env.reset()
    path = [env.player]
    actions_taken = []
    
    for step in range(max_steps):
        with torch.no_grad():
            s = torch.from_numpy(state).float().unsqueeze(0).to(device)
            qvals = model(s)
            action = int(qvals.argmax().item())
        
        state, reward, done, _ = env.step(action)
        path.append(env.player)
        actions_taken.append(action)
        
        if done:
            break
    
    return path, actions_taken


def plot_path(path, actions_taken, save_path="gridworld_path.png"):
    """Plot the path taken by the agent on the grid with text labels."""
    env = GridWorldEnv()
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    # Draw grid
    for i in range(env.size + 1):
        ax.axhline(y=i, color='black', linewidth=1)
        ax.axvline(x=i, color='black', linewidth=1)
    
    # Color background for different cell types
    # Wall cells
    for wall_y, wall_x in env.walls:
        rect = patches.Rectangle((wall_x, wall_y), 1, 1, linewidth=1, 
                                 edgecolor='black', facecolor='darkgray', alpha=0.5)
        ax.add_patch(rect)
    
    # Pit cell
    pit_y, pit_x = env.pit
    rect = patches.Rectangle((pit_x, pit_y), 1, 1, linewidth=1, 
                             edgecolor='red', facecolor='lightcoral', alpha=0.5)
    ax.add_patch(rect)
    
    # Goal cell
    goal_y, goal_x = env.goal
    rect = patches.Rectangle((goal_x, goal_y), 1, 1, linewidth=1, 
                             edgecolor='green', facecolor='lightgreen', alpha=0.5)
    ax.add_patch(rect)
    
    # Start cell
    start_y, start_x = env.player_start
    rect = patches.Rectangle((start_x, start_y), 1, 1, linewidth=1, 
                             edgecolor='blue', facecolor='lightblue', alpha=0.5)
    ax.add_patch(rect)
    
    # Add text labels
    for wall_y, wall_x in env.walls:
        ax.text(wall_x + 0.5, wall_y + 0.5, 'WALL', fontsize=9, 
               ha='center', va='center', color='white', fontweight='bold')
    
    ax.text(pit_x + 0.5, pit_y + 0.5, 'PIT', fontsize=10, 
           ha='center', va='center', color='darkred', fontweight='bold')
    
    ax.text(goal_x + 0.5, goal_y + 0.5, 'GOAL', fontsize=10, 
           ha='center', va='center', color='darkgreen', fontweight='bold')
    
    ax.text(start_x + 0.5, start_y + 0.5, 'START', fontsize=10, 
           ha='center', va='center', color='darkblue', fontweight='bold')
    
    # Draw path with arrows
    for i in range(len(path) - 1):
        y1, x1 = path[i]
        y2, x2 = path[i + 1]
        
        # Draw arrow between positions
        if (y1, x1) != (y2, x2):
            arrow = FancyArrowPatch((x1 + 0.5, y1 + 0.5), 
                                  (x2 + 0.5, y2 + 0.5),
                                  arrowstyle='->', mutation_scale=20, 
                                  linewidth=2.5, color='blue', alpha=0.7)
            ax.add_patch(arrow)
        
        # Mark step number on visited cells (skip START and GOAL)
        if (y1, x1) != env.player_start and (y1, x1) != env.goal:
            ax.text(x1 + 0.7, y1 + 0.2, str(i), fontsize=8, 
                   ha='center', va='center', color='gray', alpha=0.6)
    
    ax.set_xlim(0, env.size)
    ax.set_ylim(0, env.size)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_xticks(range(env.size + 1))
    ax.set_yticks(range(env.size + 1))
    ax.set_xticklabels(range(env.size + 1))
    ax.set_yticklabels(range(env.size + 1))
    ax.set_xlabel('Column', fontsize=12, fontweight='bold')
    ax.set_ylabel('Row', fontsize=12, fontweight='bold')
    ax.set_title('Trained DQN Agent Path in GridWorld\n5x5 Static Mode (Updated)', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='lightblue', edgecolor='blue', label='START (2,1)'),
        Patch(facecolor='lightgreen', edgecolor='green', label='GOAL (4,4)'),
        Patch(facecolor='lightcoral', edgecolor='red', label='PIT (2,2)'),
        Patch(facecolor='darkgray', edgecolor='black', label='WALL'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    info_text = f"Path length: {len(path) - 1} steps\nReached goal: {path[-1] == env.goal}"
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=11,
           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Path visualization saved to {save_path}")
    plt.close()
    
    return path, len(path) - 1


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model, env = load_model("dqn_gridworld.pth", device)
    print(f"Model loaded from dqn_gridworld.pth")
    
    path, actions_taken = get_path(model, env, device)
    print(f"Path taken: {path}")
    print(f"Number of steps: {len(path) - 1}")
    print(f"Reached goal: {path[-1] == env.goal}")
    
    final_path, steps = plot_path(path, actions_taken)
    
    print("\n=== Path Summary ===")
    print(f"Start: {env.player_start}")
    print(f"Goal: {env.goal}")
    print(f"Pit: {env.pit}")
    print(f"Walls: {env.walls}")
    print(f"Final position: {final_path[-1]}")
    print(f"Steps taken: {steps}")
    print(f"Success: {final_path[-1] == env.goal}")


if __name__ == "__main__":
    main()
