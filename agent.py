import random
import numpy as np
import torch
import torch.nn as nn

from model import ChessCNN
from replay_buffer import ReplayBuffer

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

class DQNAgent:
    def __init__(
        self,
        device = DEVICE,
        lr = 1e-6,
        gamma: float = 0.99,            # future rewards importance
        epsilon: float = 1.0,           # initial exploration
        epsilon_min: float = 0.05,      # minimal exploration
        epsilon_decay: float = 0.998,   # exploration decay
        buffer_capacity: int = 20_000,  # stored experiences
        batch_size: int = 64,           # experiences by train
        min_buffer_size: int = 5000,    # min exp before train
        target_update_freq: int = 1000
    ):
        self.device = torch.device(device)

        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.batch_size = batch_size
        self.min_buffer_size = min_buffer_size
        self.target_update_freq = target_update_freq
        self.training_steps = 0

        self.model = ChessCNN().to(self.device)
        self.target_model = ChessCNN().to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())

        self.target_model.eval()
        self.target_model.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        
        self.criterion = nn.SmoothL1Loss()
        
        self.replay_buffer = ReplayBuffer(buffer_capacity)


    # epsilon greedy
    def select_action(self, state, action_mask):
        # get indices
        legal_indices = np.flatnonzero(action_mask)

        if len(legal_indices) == 0:
            raise ValueError("No legal actions available.")

        # exploration
        if random.random() < self.epsilon:  # random [0,1] if < epsilon we explore
            return int(random.choice(legal_indices))

        # exploitation
        with torch.no_grad():
            state = torch.from_numpy(state)
            state = state.unsqueeze(0).to(self.device)

            q_values = self.model(state).squeeze(0)

            mask = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device)

            # replace each illegal move by -inf
            q_values = q_values.masked_fill(~mask, -torch.inf)

            return q_values.argmax().item()


    # TRAIN TARGET
    # y = r + lambda(1 - d) max(Q_{\theta} - (s', a'))
    # ------------------------------------------------
    # r          -> reward
    # lambda     -> discount factor
    # d          -> game ending
    # s'         -> next state 
    # a'         -> possible action
    # Q_{\theta} -> Target Network prediction
    # ------------------------------------------------

    def train_step(self):
        if len(self.replay_buffer) < max(self.min_buffer_size, self.batch_size):
            return None

        # 1: sample experiences
        batch = self.replay_buffer.sample(self.batch_size)

        # replay buffer returns many experiences with 6 elements each
        # zip group them by category
        states, actions, rewards, next_states, dones, masks = zip(*batch)

        # 2: convert to tensor
        states = torch.as_tensor(np.stack(states), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(np.stack(next_states), dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.bool, device=self.device)
        masks = torch.as_tensor(np.stack(masks), dtype=torch.bool, device=self.device)

        # 3: current Q-values
        q_values = self.model(states)
        # CNN produce 4208 Q-values for each state
        # -> we only want the played move
        # (64, 4208) -> (64,)
        current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # 4: doubl DQN target Q-values
        with torch.no_grad():
            # we start with the immediate rewards for every row
            target_q = rewards.clone()
            nonterminal = ~dones

            if nonterminal.any():
                live_next_states = next_states[nonterminal]
                live_masks = masks[nonterminal]

                # we use the online network to pick the best legal moves
                online_next_q = self.model(live_next_states)
                online_next_q = online_next_q.masked_fill(~live_masks, -torch.inf)
                # keepdim=True gives gather an index tensor shaped [nonterminal_count, 1]
                next_actions = online_next_q.argmax(dim=1, keepdim=True)

                # we use the target network to score those exact moves
                target_next_q = self.target_model(live_next_states)
                # if the online network picked move 42 for a row, gather reads column 42 from
                # that row of the target network's ouput
                next_values =target_next_q.gather(1, next_actions).squeeze(1) # turns the result into one score per row

                # add the discounted future value to nonterminal rows.
                target_q[nonterminal] += self.gamma * next_values

        # 5: compute loss
        loss = self.criterion(current_q, target_q)

        # 6: Backpropagation
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 7: Update target network
        self.training_steps += 1

        if self.training_steps % self.target_update_freq == 0:
            self.update_target_network()

        if self.training_steps % 1000 == 0:
            print(
                f"Mean Q: {current_q.mean().item():.4f} | "
                f"Max abs Q: {current_q.abs().max().item():.4f} | "
                f"Mean target: {target_q.mean().item():.4f} | "
                f"Max abs target: {target_q.abs().max().item():.4f}"
            )

        return loss.item()


    def update_target_network(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path):
        checkpoint = {
            "model": self.model.state_dict(), # acquired knowledge
            "target_model": self.target_model.state_dict(), # 
            "optimizer": self.optimizer.state_dict(), # moments estimated by adam
            "epsilon": self.epsilon,    # exploration level
            "training_steps": self.training_steps # update count
        }
        torch.save(checkpoint, path)

    def load(self, path, resume = False, epsilon = None):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)

        self.model.load_state_dict(checkpoint["model"])

        if resume:
            self.target_model.load_state_dict(checkpoint["target_model"])
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.epsilon = checkpoint["epsilon"]
            self.training_steps = checkpoint["training_steps"]

        else:
            # warm start
            self.update_target_network()
            self.training_steps = 0

        # optional epsilon re-annealing
        if epsilon is not None:
            self.epsilon = self.epsilon
