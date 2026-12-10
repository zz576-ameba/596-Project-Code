import gymnasium as gym
import numpy as np
from gymnasium import spaces
from collections import defaultdict

#All code copied from AI are marked AI
class Environment(gym.Env):  # AI
    def __init__(self, config=None):  # AI
        super().__init__()  # AI


        self.action_space = spaces.Discrete(5)  # AI

        self.size = config["size"]
        self.num_object = config["num_object"]
        self.max_steps = 100
        self.position = np.array([self.size - 1, 0])
        self.reward = []
        self.steps = 0  # AI
        self.view = np.full((self.num_object, 2), np.nan, dtype=np.float32)
        self.sa_count=defaultdict(int)
        self.sas_count=defaultdict(int)
        self.transition_probability = defaultdict(float)

        self.action_space = spaces.Discrete(5)

        self.moves = np.array([[0, 1],
                               [0, -1],
                               [-1, 0],
                               [1, 0],
                               [0, 0]])
        self.path = []
        self.belief = defaultdict(float)

        available_indices = []
        for i in range(self.size):
            for j in range(self.size):
                if [i, j] != [self.size - 1, 0] and [i, j] != [0, self.size - 1]:
                    available_indices.append([i, j])

        ind = self.np_random.choice(len(available_indices), size=self.num_object, replace=False)
        self.objects = np.array(available_indices)[ind]

        self.observation_space = spaces.Box(
            low=-1,
            high=self.size - 1,
            shape=(2 + self.num_object * self.size**2,),
            dtype=np.float32,
        )  # AI
        self.state_space = spaces.Box(
            low=0,
            high=self.size - 1,
            shape=(2 + self.num_object * self.size ** 2,),
            dtype=np.float32,
        )


    def _update_belief(self, action, s1):
        b_forward = sum(
            prob * self.belief.get(s, 0)
            for (s, a0, s_next), prob in self.transition_probability.items()
            if a0 == action and s_next == s1 and prob > 0
        )
        self.belief[s1]= b_forward / sum(self.belief.items())

    def _collision(self):
        collision = False
        for i in range(len(self.objects)):
            if np.array_equal(self.objects[i], self.position):
                collision = True
                self.reward[-1] -= 50
        return collision

    def _object_move(self):
        direction = self.np_random.choice(len(self.moves), size=self.num_object, replace=True)
        for i in range(self.num_object):
            mag = self.np_random.choice(2, size=1, replace=True)
            self.objects[i] += mag * self.moves[direction[i]]
            row, col = self.objects[i]
            if row < 0 or col < 0:
                self.objects[i][0] = max(0, int(self.objects[i][0]))
                self.objects[i][1] = max(0, int(self.objects[i][1]))
            elif row >= self.size or col >= self.size:
                self.objects[i][0] = min(self.size - 1, int(self.objects[i][0]))
                self.objects[i][1] = min(self.size - 1, int(self.objects[i][1]))

    def reset(self, *, seed=None, options=None):  # AI
        super().reset(seed=seed)
        self.steps = 0
        self.position = np.array([self.size - 1, 0])
        self.reward.append(0)
        self.path = [self.position.copy()]
        available_indices = []
        for i in range(self.size):
            for j in range(self.size):
                if [i, j] != [self.size - 1, 0] and [i, j] != [0, self.size - 1]:
                    available_indices.append([i, j])

        ind2 = self.np_random.choice(len(available_indices), size=self.num_object, replace=False)
        self.objects = np.array(available_indices)[ind2]
        self.view[:] = np.nan

        for i in range(len(self.objects)):
            if abs(self.position[0] - self.objects[i][0]) <= 1 and abs(self.position[1] - self.objects[i][1]) <= 1:
                self.view[i] = self.objects[i]
        obs = np.concatenate([self.position, self.view.flatten()]).astype(np.float32)

        obs = np.nan_to_num(obs, nan=-1.0)  # AI

        return obs, {}

    def step(self, action):
        terminated = False
        self.reward.append(0)
        prev_state = self.position.copy()
        for i in range(self.num_object):
            prev_state = np.concatenate([prev_state, self.objects[i].copy()] ).astype(np.float32)
        s=tuple(prev_state.flatten())

        self.position += self.moves[action]
        if self.position[0] < 0 or self.position[1] < 0 or self.position[0] >= self.size or self.position[
            1] >= self.size:
            self.position -= self.moves[action]

        self.path.append(self.position.copy())

        self.reward[-1] -= 1
        self._object_move()
        self.steps += 1
        truncated = self.steps >= self.max_steps

        self.view[:] = np.nan

        for i in range(len(self.objects)):
            if abs(self.position[0] - self.objects[i][0]) <= 1 and abs(self.position[1] - self.objects[i][1]) <= 1:
                self.view[i] = self.objects[i]

        coll = False
        for i in range(len(self.objects)):
            if np.array_equal(self.position, self.objects[i]):
                coll = True
                terminated = True
                self._collision()

        if np.array_equal(self.position, np.array([0, self.size - 1])):
            self.reward[-1] += 100
            terminated = True

        info = {"collision": coll, "Path": np.array(self.path)}
        reward = self.reward[-1]
        observation = np.concatenate((self.position, self.view.flatten())).astype(np.float32)

        observation = np.nan_to_num(observation, nan=-1.0)  # AI
        state = self.position.copy()
        for i in range(self.num_object):
            state = np.concatenate([state, self.objects[i]]).astype(np.float32)
        s1=tuple(state.flatten())
        self.sa_count[(s, action)] +=1
        self.sas_count[(s, action, s1)] += 1
        self.transition_probability[(s, action, s1)] = self.sas_count[(s, action, s1)] / self.sa_count[(s, action)]


        return observation, reward, terminated, truncated, info  # AI


if __name__ == "__main__":  # AI
    from gymnasium.utils.env_checker import check_env  # AI

    env = Environment({"size": 6, "num_object": 3})
    check_env(env, skip_render_check=True)  # AI
    print("Environment check passed!")


