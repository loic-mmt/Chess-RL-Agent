import random
from collections import deque

class ReplayBuffer:

    def __init__(self, capacity : int = 20_000):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        next_action_mask
    ):
        self.buffer.append((
            state,
            action,
            reward,
            next_state,
            done,
            next_action_mask
        ))

    def sample(self, batch_size: int = 64):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)