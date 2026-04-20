#  CartPole Deep Q-Learning (PyTorch)

This project is a from-scratch implementation of the **Deep Q-Learning (DQN)** algorithm in Python using the **PyTorch** library. The goal of the project was to train an Artificial Intelligence agent to independently solve the classic `CartPole-v1` environment from Gymnasium.

The agent learns to balance a pole on a moving cart by analyzing the state of the environment and optimizing its decisions based on the Bellman equation and experience replay.

## Key Features

* **Custom Neural Network (PyTorch):** A 3-layer architecture (Input: 4 -> Hidden: 32 -> Hidden: 32 -> Output: 2) utilizing the non-linear `ReLU` activation function.
* **Experience Replay Buffer:** The agent stores up to 10,000 of the most recent game frames in memory (`deque`), from which it samples random minibatches for training. This prevents the phenomenon of "catastrophic forgetting".
* **Epsilon-Greedy Strategy:** A smooth transition from full environment exploration (random actions) to the exploitation of learned knowledge, decayed every episode.
* **Dynamic Penalty Function:** A modified Gym reward system – the agent receives a harsh penalty (-10 points) for dropping the pole, which drastically accelerates the learning process.
* **Auto-Save & Transfer Learning:** The system automatically tracks the best score. Upon achieving perfection (500/500 frames with minimal randomness), the network weights (`state_dict`) are saved to disk (`cartpole_brain.pth`).
* **Presentation Mode (Render Mode):** A separate function that loads the trained brain, allowing you to smoothly observe the Agent's performance in a graphical window.

## Technologies

* **Python 3.x**
* **PyTorch** (`torch`, `torch.nn`) - network building and optimization (Adam Optimizer, MSE Loss).
* **Gymnasium** - physical environment simulation.
* **NumPy** - fast vector processing and data transformation before tensor conversion.
* **Pygame** - required by Gymnasium for graphical rendering.

## How to Run

### 1. Install Dependencies
Make sure you have an active virtual environment (venv), and then install the required packages:
```bash
pip install torch gymnasium[classic_control] numpy pygame
```
2. Training the Agent
Open the main.py file and call the training function at the very bottom of the script:

```Python

play_and_learn(1000)
# watch_bot(5) 
```
The agent will begin training. The best weights will be automatically saved to the cartpole_brain.pth file. Training can be interrupted at any time.

3. Watching the Trained Model
Once you have the saved brain file, comment out the training function and call the observer function:

```Python

# play_and_learn(1000)
watch_bot(5) 
```
A graphical window will appear where the fully deterministic Agent demonstrates its skills.

### Code Architecture

```DQN (nn.Module)```: The class defining the structure of the brain (linear layers).

```CartPoleAgent```: The main class managing memory, action selection policy (choose_action), experience gathering (remember), and the training process itself (the replay method implementing the Bellman Equation).

```play_and_learn / watch_bot``` The loops responsible for communication between the Agent and the Environment.