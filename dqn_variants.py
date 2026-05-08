import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from dqn_model import DQN, DuelingDQN
from gridworld_env import GridWorldEnv
from replay_buffer import ReplayBuffer


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def epsilon_by_frame(frame_idx, eps_start=1.0, eps_final=0.05, eps_decay=600):
    return eps_final + (eps_start - eps_final) * np.exp(-1.0 * frame_idx / eps_decay)


class DQNTrainerBase:
    def __init__(
        self,
        model_cls,
        env_mode="player",
        hidden=128,
        gamma=0.99,
        lr=1e-3,
        batch_size=64,
        capacity=10000,
        target_update=10,
        device=None,
    ):
        self.env = GridWorldEnv(mode=env_mode)
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.n_actions = 4
        self.state_dim = self.env.size * self.env.size

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        self.policy_net = model_cls(
            input_dim=self.state_dim,
            num_actions=self.n_actions,
            hidden=hidden,
        ).to(self.device)
        self.target_net = model_cls(
            input_dim=self.state_dim,
            num_actions=self.n_actions,
            hidden=hidden,
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(capacity)
        self.loss_fn = nn.MSELoss()
        self.frame_idx = 0

    def _compute_next_q(self, next_states_v):
        # Basic DQN target: max_a Q_target(s', a)
        return self.target_net(next_states_v).max(1)[0]

    def _train_step(self):
        if len(self.replay) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)
        states_v = torch.from_numpy(states).float().to(self.device)
        next_states_v = torch.from_numpy(next_states).float().to(self.device)
        actions_v = torch.from_numpy(actions).long().to(self.device)
        rewards_v = torch.from_numpy(rewards).float().to(self.device)
        done_mask = torch.from_numpy(dones).float().to(self.device)

        q_values = self.policy_net(states_v).gather(1, actions_v.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self._compute_next_q(next_states_v)
            expected_q = rewards_v + self.gamma * next_q_values * (1 - done_mask)

        loss = self.loss_fn(q_values, expected_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def train(self, episodes=500, seed=0, verbose=False, log_interval=25):
        set_seed(seed)
        all_rewards = []
        all_losses = []

        for ep in range(1, episodes + 1):
            state = self.env.reset()
            done = False
            ep_reward = 0.0

            while not done:
                eps = epsilon_by_frame(self.frame_idx)
                self.frame_idx += 1

                if random.random() < eps:
                    action = random.randrange(self.n_actions)
                else:
                    with torch.no_grad():
                        s = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
                        action = int(self.policy_net(s).argmax().item())

                next_state, reward, done, _ = self.env.step(action)
                self.replay.push(state, action, reward, next_state, done)
                state = next_state
                ep_reward += reward

                loss = self._train_step()
                if loss is not None:
                    all_losses.append(loss)

            all_rewards.append(ep_reward)

            if ep % self.target_update == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())

            if verbose and ep % log_interval == 0:
                avg_reward = np.mean(all_rewards[-50:])
                print(f"Episode {ep}\tAvgReward {avg_reward:.2f}\tEps {eps:.3f}")

        return {
            "rewards": all_rewards,
            "losses": all_losses,
            "model": self.policy_net,
        }


class BasicDQN(DQNTrainerBase):
    def __init__(self, **kwargs):
        super().__init__(model_cls=DQN, **kwargs)


class DoubleDQN(DQNTrainerBase):
    def __init__(self, **kwargs):
        super().__init__(model_cls=DQN, **kwargs)

    def _compute_next_q(self, next_states_v):
        # DDQN target: action from main net, value from target net.
        next_actions = self.policy_net(next_states_v).argmax(dim=1, keepdim=True)
        next_q_values = self.target_net(next_states_v).gather(1, next_actions).squeeze(1)
        return next_q_values


class DuelingDQNAgent(DQNTrainerBase):
    def __init__(self, **kwargs):
        super().__init__(model_cls=DuelingDQN, **kwargs)
