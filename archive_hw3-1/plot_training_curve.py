import re
import matplotlib.pyplot as plt
import numpy as np

def parse_training_log(log_file):
    """Parse training log and extract episode rewards."""
    episodes = []
    rewards = []
    
    # Try different encodings
    for encoding in ['utf-16', 'utf-8', 'cp1252', 'iso-8859-1']:
        try:
            with open(log_file, 'r', encoding=encoding) as f:
                for line in f:
                    # Skip empty lines
                    line = line.strip()
                    if not line or 'Episode' not in line:
                        continue
                    
                    parts = line.split()
                    # Look for Episode and AvgReward pattern
                    try:
                        if 'Episode' in parts and 'AvgReward' in parts:
                            ep_idx = parts.index('Episode')
                            ar_idx = parts.index('AvgReward')
                            
                            if ep_idx + 1 < len(parts) and ar_idx + 1 < len(parts):
                                ep = int(parts[ep_idx + 1])
                                reward = float(parts[ar_idx + 1])
                                episodes.append(ep)
                                rewards.append(reward)
                    except (ValueError, IndexError):
                        continue
            
            # If successful, return
            if episodes:
                return episodes, rewards
        except:
            continue
    
    return episodes, rewards

def plot_training_curve(log_file, save_path="training_curve.png"):
    """Plot training curve from log file."""
    episodes, rewards = parse_training_log(log_file)
    
    if not episodes:
        print("No training data found in log file")
        return
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    # Plot average rewards
    ax.plot(episodes, rewards, 'b-o', linewidth=2, markersize=6, label='Average Reward')
    
    # Add smoothed trend line
    if len(episodes) > 5:
        window = min(10, len(episodes) // 10)
        smoothed = []
        for i in range(len(rewards)):
            start = max(0, i - window)
            end = min(len(rewards), i + window)
            smoothed.append(np.mean(rewards[start:end]))
        ax.plot(episodes, smoothed, 'r--', linewidth=2, alpha=0.7, label='Smoothed Trend')
    
    # Highlight success threshold
    ax.axhline(y=0, color='g', linestyle='--', alpha=0.5, label='Zero Reward')
    ax.axhline(y=10, color='orange', linestyle='--', alpha=0.5, label='Goal Reward (10)')
    
    # Format plot
    ax.set_xlabel('Episode', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average Reward', fontsize=12, fontweight='bold')
    ax.set_title('DQN Training Progress - GridWorld (5x5)\nAverage Reward over Episodes', 
                fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add statistics text
    max_reward = max(rewards)
    min_reward = min(rewards)
    final_reward = rewards[-1]
    stats_text = f"Best Reward: {max_reward:.2f}\nWorst Reward: {min_reward:.2f}\nFinal Reward: {final_reward:.2f}"
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=11,
           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Training curve saved to {save_path}")
    print(f"\nTraining Statistics:")
    print(f"Total Episodes: {len(episodes)}")
    print(f"Best Average Reward: {max_reward:.2f} (Episode {episodes[rewards.index(max_reward)]})")
    print(f"Final Average Reward: {final_reward:.2f}")
    print(f"Improvement: {final_reward - min_reward:.2f}")
    
    plt.close()

if __name__ == "__main__":
    plot_training_curve("training_log.txt")
