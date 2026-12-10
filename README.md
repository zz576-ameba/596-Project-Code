Used for project presentations but not for reports: draft2.py, train.py, train_getcol.py.
draft2.py defines Class(Environment) using generic PPO agent. train.py runs simulations, train PPO agent, plot average 
return using simulated outputs. train_getcol.py only generates the plot describing collision avoidance behavior as more 
iterations are run.

Used for report but not for presentation: belief_env.py, train_po.py.

belief_env.py defines Class(Environment), maintain a belief state and use it to update policies PPO agent as described
in the classic POMDP setting. train_po.py runs simulations, train PPO agent, plot graphs using simulated outputs.

Thank you:)