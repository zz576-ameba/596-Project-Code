from draft2 import Environment
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.callbacks.callbacks import RLlibCallback
import matplotlib.pyplot as plt
import numpy as np


episode_collisions = []


class RecordReturns(RLlibCallback):
    def on_episode_end(self, *, episode, prev_episode_chunks, **kwargs):
        info = episode.get_infos(-1)
        episode_collisions.append(int(info["collision"]))


sizes=[6]
num_objects=[4]

from draft2 import Environment


if __name__ == "__main__": #AI
    for size in sizes:
        for num_object in num_objects:
            episode_collisions.clear()
            env_config = {"size": size, "num_object": num_object}

            config = (
                PPOConfig()
                .environment(Environment, env_config=env_config)
                .env_runners(num_env_runners=0)
                .learners(num_learners=0, num_gpus_per_learner=0)
                .callbacks(RecordReturns)
            )

            algo = config.build_algo() #AI
            num_episodes=[]

            try:
                for i in range(200):
                    result=algo.train()
                    metrics=result["env_runners"]
                    num_ep = metrics.get("num_episodes", 0)
                    num_episodes.append(num_ep)

                    print(f"Iteration {i} finished!")

            finally:
                algo.stop()


            #Plot Average Reward Per Iteration

            plt.figure()
            col_frac = []
            for i, ep in enumerate(num_episodes):
                frac_denom = num_episodes[i]
                start=sum(num_episodes[:i])
                frac_num = sum(episode_collisions[start: start+ep])
                col_frac.append(frac_num/frac_denom)

            plt.plot(col_frac)



            plt.xlabel("Number of Episodes / Iteration")
            plt.ylabel("Proportion of Collisions")
            plt.title("PPO Training Performance")

            plt.legend()

            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(
                f"/Users/moirazhong/Desktop/596/596Project/collision Size{size} Objects {num_object}.png",
                dpi=300,
                bbox_inches="tight",
            ) #AI
            plt.show()
