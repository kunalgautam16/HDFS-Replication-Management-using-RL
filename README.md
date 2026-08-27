# HDFS Replication Management using Reinforcement Learning

## 📖 Project Overview
This project is an advanced simulation and reinforcement learning (RL) environment designed to optimize Hadoop Distributed File System (HDFS) block replication. 

It builds upon the core concepts of the research paper *"Intelligent Replication Management for HDFS Using Reinforcement Learning"*, but extends the methodology to be significantly more robust, realistic, and applicable to enterprise environments. While the base paper focuses strictly on load balancing, this implementation focuses on preventing **data loss**, optimizing **storage costs**, and improving **data availability** across an explicitly modeled rack-aware cluster.

---

## 📂 Project Structure & File Explanations

Here is a detailed breakdown of the codebase, explaining what each file does, the key functions inside, and why they are important.

### 1. The Environment (`hdfs_sim/env/`)
This module creates the Gymnasium (OpenAI Gym) simulation where the RL agent trains.

* **`hdfs_env.py` (The Core Simulator)**
  * **What it does:** Defines the `HDFSReplicationEnv` class. It simulates time passing, file access frequency shifts, and node failures. 
  * **Key Functions:** 
    * `step(action)`: Applies the agent's replication decisions, simulates a timestep, applies failures (if any), and returns the new state and reward.
    * `_drift_access_patterns()`: Realistically shifts which files are "hot" or "cold" using a random walk.
    * `_clean_dead_replicas()`: Removes replicas from the system when a simulated node dies.
  * **Why it's important:** It translates the complex state of an HDFS cluster into a simplified, normalized mathematical array (observation space) that an Artificial Neural Network can understand.

* **`cluster.py` (The Cluster Logic)**
  * **What it does:** Represents the physical state of the HDFS cluster (racks, nodes, and files).
  * **Key Functions:**
    * `apply_replication_actions(action)`: Takes the target replication factor from the RL agent and actually places or deletes the replicas across the racks.
  * **Why it's important:** It strictly separates *Policy* (the RL agent deciding "how many replicas") from *Placement* (the cluster deciding "where do they go").

* **`reward.py` (The Objective Function)**
  * **What it does:** Defines how the RL agent is scored based on the state of the cluster.
  * **Key Functions:**
    * `compute_reward()`: Calculates a score balancing Data Loss, Unavailability, Storage Costs, and Access Bonuses. 
  * **Why it's important:** This is the most important file for training. By heavily penalizing data loss, it teaches the RL agent to behave safely and responsibly, rather than just blindly balancing network loads like the original base paper.

### 2. The RL Agent (`hdfs_sim/agents/`)
This module controls the neural network that learns to manage the cluster.

* **`train.py` (The Training Pipeline)**
  * **What it does:** Initializes the Proximal Policy Optimization (PPO) agent from the `stable_baselines3` library and trains it against the `HDFSReplicationEnv`.
  * **Key Functions:**
    * `train()`: Sets up the environment, configures logging (Tensorboard), sets up checkpoints, and runs the `model.learn()` loop.
  * **Why it's important:** This script actually triggers the learning process, generating the neural weights (model) that can later be deployed.

### 3. The Bridge (`hdfs_sim/hdfs_bridge/`)
This allows the simulator to connect to a real-world cluster.

* **`client.py` (HDFS API Integration)**
  * **What it does:** Uses `InsecureClient` (WebHDFS) to communicate with a live HDFS cluster.
  * **Key Functions:**
    * `get_file_status()`: Queries the actual HDFS cluster to get real-time block and replication information.
  * **Why it's important:** It bridges the gap between purely academic simulation and real-world deployment, allowing the RL agent to eventually manage a real Hadoop cluster.

### 4. Configuration & Tests
* **`configs/cluster_config.yaml`**: The single source of truth for setting cluster parameters (number of racks, capacity, etc.) before running a simulation.
* **`tests/`**: Contains `pytest` unit tests (e.g., `test_env.py`, `test_reward.py`) to ensure the simulation logic does not break during development.

---

## 📈 RL Convergence vs. Divergence (And How to View It)

When training the agent using `train.py`, the script outputs logs to a `tensorboard` directory (usually inside the output directory like `models/tensorboard/`).

To view the graphs, run this in your terminal:
```bash
tensorboard --logdir models/tensorboard
```

### 1. Understanding Convergence (The Goal)
**Convergence** means the RL agent has successfully learned the rules of the environment and found an optimal strategy. In your graphs, you will see:
* **`ep_rew_mean` (Average Reward) goes UP and plateaus:** The agent is successfully minimizing data loss and storage costs, reaching a stable high score.
* **`entropy_loss` goes DOWN:** Entropy measures the "randomness" or uncertainty of the agent's actions. As the agent gets more confident in its strategy, entropy decreases steadily.
* **`value_loss` goes DOWN:** The agent's internal "Critic" network becomes highly accurate at predicting the outcome of its actions.

### 2. Understanding Divergence (The Failure Case)
**Divergence** happens when the agent gets confused, the learning rate is too high, or the reward function gives conflicting signals. If this happens, you will see:
* **`ep_rew_mean` crashes or wildly fluctuates:** The agent forgets its good strategy and starts taking random, terrible actions (like deleting all replicas, causing massive data loss penalties).
* **`entropy_loss` crashes to zero instantly, or stays very high:** 
  * If it crashes instantly, the agent suffered "mode collapse" (it found one single action, like "set all replication to 3", and refuses to ever try anything else).
  * If it stays high, the agent is completely lost and acting randomly forever.

### Why is this important?
The graphs are the only way to prove your AI actually learned something intelligent, rather than just getting lucky. Because your `reward.py` is highly complex (balancing 4 different objectives), monitoring these graphs ensures the agent doesn't exploit a loophole—such as filling the entire cluster to 100% capacity just to guarantee zero data loss, which would ruin the storage cost metric!
