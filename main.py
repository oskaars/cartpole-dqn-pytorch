import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import random
import numpy as np
from sympy.polys.benchmarks.bench_groebnertools import x2

env = gym.make("CartPole-v1")

obs, info = env.reset()
print("To widzi bot na starcie:", obs)
print("Typ danych:", type(obs))
print("Długość wektora:", len(obs))



class DQN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64 )
        self.f2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, output_dim)

    def forward(self, x):
        # Parametr 'x' to nasze dane z planszy (te 4 liczby)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x2 = self.fc2(x)
        return x2


class CartPoleAgent:
    def __init__(self):
        self.memory = deque(maxlen=10000) # deque to lista która ma maksymalną długość
        self.model = DQN(4,2)
        self.epsilon = 0.5
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.gamma = 0.95
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        # Funkcja straty
        self.criterion = nn.MSELoss()

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return env.action_space.sample()
        else:
            #konwersja 4 liczb obecnego stanu na pytorchowy format
            state_tensor = torch.FloatTensor(np.array(state)).unsqueeze(0)

            # 2. Wyłączamy uczenie na czas myślenia (oszczędza pamięć RAM)
            with torch.no_grad():
                q_values = self.model(state_tensor)
            #zwraca index wybranej wartości (0 lub 1)
            return torch.argmax(q_values).item()
    def remember(self, state, action, reward, next_state, done):
        self.memory.append([state, action, reward, next_state, done])
    def replay(self, batch_size):
        # Jeśli w pamięci jest za mało danych, nie trenujemy
        if len(self.memory) < batch_size:
            return

        minibatch = random.sample(self.memory, batch_size)

        for state, action, reward, next_state, done in minibatch:
            # 1. Konwersja stanów na tensory
            state_tensor = torch.FloatTensor(np.array(state)).unsqueeze(0)
            next_state_tensor = torch.FloatTensor(np.array(next_state)).unsqueeze(0)

            # a) Na początku target to po prostu reward
            target = reward

            if not done:
                next_q_values = self.model(next_state_tensor)
                max_grade = torch.max(next_q_values).item()
                target = reward + self.gamma * max_grade

            current_q_values = self.model(state_tensor)

            target_q_values = current_q_values.clone()
            target_q_values[0][action] = target

            # Obliczamy błąd (różnicę między tym co sieć myślała, a nowym targetem)
            loss = self.criterion(current_q_values, target_q_values)

            # Propagacja wsteczna (Backpropagation) - aplikujemy poprawki do mózgu
            self.optimizer.zero_grad()  # Czyścimy stare poprawki
            loss.backward()  # Liczymy nowe poprawki
            self.optimizer.step()  # Zapisujemy je w sieci
    def save(self, filename = "cartpole_brain.pth"):
        torch.save(self.model.state_dict(), filename)
        print(f"zapisano do pliku: {filename}")
    def load(self, filename="cartpole_brain.pth"):
        self.model.load_state_dict(torch.load(filename))
        self.epsilon = 1
        print(f"załadowano model: {filename} i ustawiono epsilon na 0.0")



agent = CartPoleAgent()

def play_and_learn(gameAmount, best_score = 0):
    for episode in range(gameAmount):
        obs, info = env.reset()
        done = False
        score = 0

        while not done:
            action = agent.choose_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if terminated:
                reward = -10

            agent.remember(obs, action, reward, next_obs, done)
            obs = next_obs
            score += 1

            agent.replay(batch_size=32)

        if agent.epsilon > agent.epsilon_min:
            agent.epsilon *= agent.epsilon_decay
        if score > best_score:
            best_score = score
            if score == 500:
                agent.save()

        print(f"Epizod: {episode + 1}/{gameAmount} | Wynik (klatki): {score} | Epsilon: {agent.epsilon:.3f} | Best score so far: {best_score}")
#play_and_learn(1000)


def watch_bot(gameAmount = 400, best_score = 0):
    env_visual = gym.make("CartPole-v1", render_mode="human")
    agent.load()
    for episode in range(gameAmount):
        obs, info = env_visual.reset()
        done = False
        score = 0

        while not done:
            action = agent.choose_action(obs)
            next_obs, reward, terminated, truncated, info = env_visual.step(action)
            done = terminated or truncated

            if terminated:
                break
            obs = next_obs
            score += 1

        if agent.epsilon > agent.epsilon_min:
            agent.epsilon *= agent.epsilon_decay
        if score > best_score:
            best_score = score
            if best_score == 500:
                agent.save()

        print(f"Epizod: {episode + 1}/{gameAmount} | Wynik (klatki): {score} | Epsilon: {agent.epsilon:.3f} | Best score so far: {best_score}")

watch_bot()
"""
1. Sędzia: self.criterion = nn.MSELoss()
To jest Funkcja Straty (Loss Function). Jej jedynym zadaniem jest wyliczenie jednej liczby, która mówi: "Jak bardzo sieć się pomyliła?". W Deep Q-Learningu używamy najczęściej MSE (Mean Squared Error - Błąd Średniokwadratowy).
Kiedy uruchamiamy metodę replay, zmuszamy sieć do zrobienia dwóch rzeczy:

Pytamy: "Ile według Ciebie warta jest ta akcja?" (Wyjście z sieci: np. 2.0)

Liczymy Równaniem Bellmana, ile naprawdę była warta: (Nasz Target: np. 5.0)

MSE robi z tymi liczbami to:
Błąd = (Target - Wyjście sieci)^2 -> (5.0 - 2.0)^2 -> 3^2 -> 9.0

"""