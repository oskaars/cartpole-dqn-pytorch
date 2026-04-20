#  CartPole Deep Q-Learning (PyTorch)

Ten projekt to implementacja algorytmu **Deep Q-Learning (DQN)** stworzona od zera w języku Python przy użyciu biblioteki **PyTorch**. Celem projektu było wyszkolenie agenta sztucznej inteligencji do samodzielnego rozwiązywania klasycznego problemu `CartPole-v1` ze środowiska Gymnasium.

Agent uczy się balansować kijem na poruszającym się wózku, analizując stan środowiska i optymalizując swoje decyzje w oparciu o równanie Bellmana i pamięć doświadczeń.

## ✨ Główne funkcjonalności

* **Customowa Sieć Neuronowa (PyTorch):** Trójwarstwowa architektura (Wejście: 4 -> Ukryta: 32 -> Ukryta: 32 -> Wyjście: 2) wykorzystująca funkcję aktywacji nieliniowej `ReLU`.
* **Experience Replay Buffer:** Agent zapisuje do 10 000 ostatnich klatek gry do pamięci (`deque`), z której następnie losuje minibatche do treningu. Zapobiega to zjawisku "katastrofalnego zapominania".
* **Epsilon-Greedy Strategy:** Płynne przejście od pełnej eksploracji środowiska (losowe ruchy) do pełnego wykorzystania nabytej wiedzy, redukowane co epizod.
* **Dynamiczna funkcja kary:** Zmodyfikowany system nagród środowiska Gym – agent otrzymuje surową karę (-10 punktów) za upuszczenie kija, co drastycznie przyspiesza proces nauki.
* **Auto-Save & Transfer Learning:** System automatycznie śledzi najlepszy wynik. Po osiągnięciu perfekcji (500/500 klatek przy minimalnej losowości), wagi sieci (`state_dict`) są zapisywane na dysku (`cartpole_brain.pth`).
* **Tryb Prezentacji (Render Mode):** Osobna funkcja pozwalająca na wczytanie wytrenowanego mózgu i płynną obserwację poczynań Agenta w okienku graficznym.

## Technologie

* **Python 3.x**
* **PyTorch** (`torch`, `torch.nn`) - budowa i optymalizacja sieci (Adam Optimizer, MSE Loss).
* **Gymnasium** - symulacja środowiska fizycznego.
* **NumPy** - szybka obróbka wektorów i transformacja danych przed wejściem do tensorów.
* **Pygame** - wymagane przez Gymnasium do renderowania grafiki.

## Uruchomienie projektu

### 1. Instalacja zależności
Upewnij się, że masz aktywne środowisko wirtualne (venv), a następnie zainstaluj wymagane pakiety:
```bash
pip install torch gymnasium[classic_control] numpy pygame
```
2. Trenowanie Agenta:

Otwórz plik main.py i na samym dole skryptu wywołaj funkcję uczącą:


```Python

play_and_learn(1000)
# watch_bot(5) 
```
Agent rozpocznie trening. Najlepsze wagi zostaną automatycznie zapisane w pliku cartpole_brain.pth. Trening można przerwać w dowolnym momencie.

3. Oglądanie wytrenowanego modelu:

Gdy masz już zapisany plik z mózgiem, zakomentuj trenowanie i wywołaj funkcję obserwatora:

```Python

# play_and_learn(1000)
watch_bot(5) 
```
Zobaczysz okienko graficzne, w którym w pełni nielosowy Agent demonstruje swoje umiejętności.

🧠 Architektura Kodu
DQN (nn.Module): Klasa definiująca strukturę mózgu (warstwy liniowe).

CartPoleAgent: Główna klasa zarządzająca pamięcią, polityką wyboru akcji (choose_action), zbieraniem doświadczeń (remember) oraz samym treningiem (metoda replay z zaimplementowanym Równaniem Bellmana).

play_and_learn / watch_bot: Pętle odpowiedzialne za komunikację na linii Agent - Środowisko.