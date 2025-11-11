import random
import numpy as np

class MiniCityEnv3x3:
    def __init__(self, max_steps=50):
        self.rows, self.cols = 3, 3
        self.locs = {'A': (0,0), 'B': (0,2), 'C': (2,1)}
        self.pos_to_label = {self.rc_to_pos(v): k for k, v in self.locs.items()}
        self.max_steps = max_steps
        self.action_space = [0,1,2,3,4,5]  # N,S,E,W,Pickup,Dropoff
        self.reset()

    def rc_to_pos(self, rc): return rc[0]*self.cols + rc[1]
    def pos_to_rc(self, pos): return (pos // self.cols, pos % self.cols)

    def sample_initial(self):
        agent_pos = random.randrange(9)
        pkg_label = random.choice(list(self.locs.keys()))
        goal_label = random.choice([g for g in self.locs.keys() if g != pkg_label])
        return agent_pos, pkg_label, goal_label

    def reset(self):
        self.agent_pos, self.pkg_loc, self.goal = self.sample_initial()
        self.pkg_status = self.pkg_loc
        self.steps = 0; self.done = False
        return (self.agent_pos, self.pkg_status, self.goal)

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode is done. Call reset().")
        reward = -1
        r, c = self.pos_to_rc(self.agent_pos)
        if action == 0 and r > 0: r -= 1          # North
        elif action == 1 and r < self.rows-1: r += 1
        elif action == 2 and c < self.cols-1: c += 1
        elif action == 3 and c > 0: c -= 1
        elif action == 4:  # Pickup
            label_here = self.pos_to_label.get(self.agent_pos, None)
            if self.pkg_status in self.locs and label_here == self.pkg_status:
                self.pkg_status = 'in_taxi'
            else:
                reward -= 10
        elif action == 5:  # Dropoff
            if self.pkg_status == 'in_taxi':
                label_here = self.pos_to_label.get(self.agent_pos, None)
                if label_here == self.goal:
                    reward += 20; self.done = True
                else:
                    reward -= 10
            else:
                reward -= 10
        self.agent_pos = self.rc_to_pos((r, c))
        self.steps += 1
        if self.steps >= self.max_steps and not self.done:
            reward -= 5; self.done = True
        return (self.agent_pos, self.pkg_status, self.goal), reward, self.done, {}
