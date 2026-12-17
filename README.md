# Introduction to Reinforcement Learning (Gridworld Navigation)

for every toml update run this:

```powershell
python -m pip install -e .
```

## Project Outline

- **RL basics**: States, actions, rewards, episodes, terminal states, discounted returns, and random policies.

- **[Gridworld](environment/gridworld.py)**: Deterministic navigation with step penalties, a goal reward, boundary handling, and episode limits.

- **[Multi-armed bandits](environment/bandit.py)**: Gaussian rewards and sample-average action-value estimation.

- **[Exploration vs. exploitation](environment/bandit_agent.py)**: Greedy, epsilon-greedy, Upper Confidence Bound (UCB), and Thompson sampling.

- **[Bandit evaluation](experiments/environment/bandit_experiment.py)**: Average reward, cumulative reward, and cumulative regret.

- **[Policy evaluation](algorithms/policy_value_iteration/policy_evaluation.py)**: Iterative state-value estimation using the Bellman expectation equation.

- **[Policy improvement](algorithms/policy_value_iteration/policy_improvement.py)**: Greedy policy updates from estimated state values.

- **[Policy iteration](algorithms/policy_value_iteration/policy_iteration.py)**: Alternates policy evaluation and improvement until the policy is stable.

- **[Value iteration](algorithms/policy_value_iteration/value_iteration.py)**: Uses Bellman optimality updates and extracts a greedy policy.

- **[Monte Carlo prediction](algorithms/monte_carlo_methods/monte_carlo.py)**: First-visit and every-visit state-value estimation from complete episodes.

- **[Monte Carlo control](algorithms/monte_carlo_methods/monte_carlo_control.py)**: Learns action values and policies with epsilon-greedy control or exploring starts.

- **[Off-policy Monte Carlo](algorithms/monte_carlo_methods/off_policy_monte_carlo.py)**: Evaluates a target policy using ordinary and weighted importance sampling.

> [Temporal-difference learning](algorithms/temporal_difference_learning/td_learning.py) has a placeholder module but is not implemented yet.
