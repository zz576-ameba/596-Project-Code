from draft2 import Environment
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.callbacks.callbacks import RLlibCallback
import matplotlib.pyplot as plt
import numpy as np


episode_returns = []


class RecordReturns(RLlibCallback):
    def on_episode_end(self, *, episode, prev_episode_chunks, **kwargs):
        total = episode.get_return()
        for chunk in prev_episode_chunks:
            total += chunk.get_return()
        episode_returns.append(total)


sizes=[6, 20, 30]
num_objects=[3, 4, 5]

from draft2 import Environment


if __name__ == "__main__": #AI
    for size in sizes:
        for num_object in num_objects:
            episode_returns.clear()
            env_config = {"size": size, "num_object": num_object}

            config = (
                PPOConfig()
                .environment(Environment, env_config=env_config)
                .env_runners(num_env_runners=0)
                .learners(num_learners=0, num_gpus_per_learner=0)
                .callbacks(RecordReturns)
            )

            algo = config.build_algo() #AI
            max_reward=[]
            avg_reward=[]
            num_steps=[]
            min_reward=[]
            num_episodes=[0]

            try:
                for i in range(100):
                    result=algo.train()
                    metrics=result["env_runners"]

                    steps=result["num_env_steps_sampled_lifetime"]
                    mean_return=metrics.get("episode_return_mean", float('nan'))
                    max_return=metrics.get("episode_return_max", float('nan'))
                    min_return=metrics.get("episode_return_min", float('nan'))
                    num_ep=metrics.get("num_episodes", int)


                    num_steps.append(steps)
                    max_reward.append(max_return)
                    avg_reward.append(mean_return)
                    min_reward.append(min_return)
                    num_episodes.append(num_ep)


                    print(f"Iteration {i}:"
                          f"Steps: {steps},"
                          f"Max return {max_return: .2f}, "
                          f"Mean return {mean_return:.2f},"
                          f"Min return {min_return: .2f}.")

                episodes = algo.env_runner.sample(num_episodes=4, explore=False)



            finally:
                algo.stop()


            #Plot Car Trajectory

            fig, axes = plt.subplots(2, 2, figsize=(8, 8))

            for i, ep in enumerate(episodes):
                info = ep.get_infos(-1)
                path = info["Path"]
                print(f"{size}×{size}, {num_object} objects: start={path[0]}, end={path[-1]}")

                rows, cols = path.T
                ax=axes.flat[i]
                ax.plot(cols, rows, "o-", label=f"Car path of rnd {i}")
                ax.scatter(size-1, 0, marker="*", s=180, color="gold", label="Goal", zorder=3)
                ax.scatter(cols[-1], rows[-1], marker="x", color="black",
                           s=90, label="Final position", zorder=4)
                ax.set(xlim=(-0.5, size-0.5), ylim=(size-0.5, -0.5), aspect="equal",
                       xticks=range(size), yticks=range(size), xlabel="Column", ylabel="Row")
                ax.legend()

            fig.suptitle(f"{size}×{size} grid, {num_object} objects")
            plt.savefig(
                    f"/Users/moirazhong/Desktop/596/596Project/Size{size} Objects{num_object}.png",
                    dpi=300,
                    bbox_inches="tight",
                )  # AI
            fig.tight_layout()
            plt.show()

            #Plot Average Reward Per Iteration

            plt.figure()
            vars = []
            for i, ep in enumerate(num_episodes[:-1]):  # stop while i+1 is still valid
                start = sum(num_episodes[:i + 1])  # total episodes before this iteration
                n = num_episodes[i + 1]
                avg = np.mean(episode_returns[start:start + n]) if n>0 else np.nan
                avg_reward[i] = avg
                var = 0
                for j in range(start, start + n):
                    if n > 1:
                        var += (episode_returns[j] - avg) ** 2 / (n - 1)

                vars.append(var if n > 1 else np.nan)

            ci = 1.96 * np.sqrt(np.array(vars) / np.array(num_episodes[1:]))
            plt.errorbar(range(len(avg_reward)), avg_reward, yerr=ci,
                         fmt="o-", color="purple", capsize=3, label="Mean episode return")


            plt.xlabel("Number of Episodes / Iteration")
            plt.ylabel("Average Return/Episode")
            plt.title("PPO Training Performance")

            plt.legend()

            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(
                f"/Users/moirazhong/Desktop/596/596Project/max_avg Size{size} Objects {num_object}.png",
                dpi=300,
                bbox_inches="tight",
            ) #AI
            plt.show()
