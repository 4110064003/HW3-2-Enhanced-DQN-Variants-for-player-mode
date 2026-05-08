import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from gridworld_env import GridWorldEnv
from replay_buffer import ReplayBuffer
from dqn_model import DQN


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def epsilon_by_frame(frame_idx, eps_start=1.0, eps_final=0.01, eps_decay=300):
    return eps_final + (eps_start - eps_final) * np.exp(-1.0 * frame_idx / eps_decay)


def train(
    episodes=500,
    batch_size=32,
    gamma=0.99,
    lr=5e-3,
    capacity=5000,
    target_update=5,
    seed=0,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = GridWorldEnv()
    n_actions = 4
    state_dim = env.size * env.size

    policy_net = DQN(input_dim=state_dim, num_actions=n_actions, hidden=128).to(device)
    target_net = DQN(input_dim=state_dim, num_actions=n_actions, hidden=128).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=lr)
    replay = ReplayBuffer(capacity)

    frame_idx = 0
    all_rewards = []
    best_reward = float('-inf')

    for ep in range(1, episodes + 1):
        state = env.reset()
        episode_reward = 0
        done = False

        while not done:
            eps = epsilon_by_frame(frame_idx)
            frame_idx += 1
            if random.random() < eps:
                action = random.randrange(n_actions)
            else:
                with torch.no_grad():
                    s = torch.from_numpy(state).float().unsqueeze(0).to(device)
                    qvals = policy_net(s)
                    action = int(qvals.argmax().item())

            next_state, reward, done, _ = env.step(action)
            replay.push(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward

            if len(replay) >= batch_size:
                states, actions, rewards, next_states, dones = replay.sample(batch_size)
                states_v = torch.from_numpy(states).float().to(device)
                next_states_v = torch.from_numpy(next_states).float().to(device)
                actions_v = torch.from_numpy(actions).long().to(device)
                rewards_v = torch.from_numpy(rewards).float().to(device)
                done_mask = torch.from_numpy(dones).float().to(device)

                q_values = policy_net(states_v).gather(1, actions_v.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_q_values = target_net(next_states_v).max(1)[0]
                expected_q = rewards_v + gamma * next_q_values * (1 - done_mask)

                loss = nn.MSELoss()(q_values, expected_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        all_rewards.append(episode_reward)
        best_reward = max(best_reward, episode_reward)

        if ep % target_update == 0:
            target_net.load_state_dict(policy_net.state_dict())

        if ep % 20 == 0:
            avg_r = np.mean(all_rewards[-50:])
            print(f"Episode {ep}\tAvgReward {avg_r:.2f}\tBest {best_reward:.2f}\tEps {eps:.3f}")

    torch.save(policy_net.state_dict(), "dqn_gridworld.pth")
    print("Training finished. Model saved to dqn_gridworld.pth")
    print(f"Final best reward: {best_reward}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    args = parser.parse_args()
    train(episodes=args.episodes)
