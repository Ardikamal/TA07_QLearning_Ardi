# ===============================================
# TA-07 Q-Learning Agen Pengiriman Paket 3x3
# Ardi Kamal Karima
# ===============================================
# --- Gunakan backend non-GUI sebelum import pyplot ---
import matplotlib
matplotlib.use('Agg')  # <- WAJIB untuk sistem tanpa GUI
import matplotlib.pyplot as plt
import numpy as np
import random, math, os
from env_taxi3x3 import MiniCityEnv3x3

# -----------------------------------------------
# Fungsi bantu
# -----------------------------------------------
def state_to_index(state):
    pos, pkg, goal = state
    pkg_map = {'A':0,'B':1,'C':2,'in_taxi':3}
    g_map = {'A':0,'B':1,'C':2}
    return pos*12 + pkg_map[pkg]*3 + g_map[goal]

def moving_average(x, w=100):
    return np.convolve(x, np.ones(w)/w, mode='valid')

# -----------------------------------------------
# Fungsi utama Q-Learning
# -----------------------------------------------
def train_qlearning(env, episodes=5000, alpha=0.8, gamma=0.9,
                    epsilon=1.0, min_epsilon=0.01, decay_rate=0.0005):
    n_states = 9 * 4 * 3
    n_actions = 6
    Q = np.zeros((n_states, n_actions))
    rewards = []

    for ep in range(episodes):
        s = env.reset()
        s_idx = state_to_index(s)
        done, total_reward = False, 0

        while not done:
            # ε-greedy
            if random.random() < epsilon:
                a = random.randrange(n_actions)
            else:
                a = np.argmax(Q[s_idx])

            s2, r, done, _ = env.step(a)
            s2_idx = state_to_index(s2)

            # Update Bellman
            Q[s_idx, a] += alpha * (r + gamma * np.max(Q[s2_idx]) - Q[s_idx, a])
            s_idx = s2_idx
            total_reward += r

        epsilon = max(min_epsilon, epsilon * math.exp(-decay_rate * ep))
        rewards.append(total_reward)

        if (ep+1) % 1000 == 0:
            print(f"Episode {ep+1}, reward={total_reward:.2f}, epsilon={epsilon:.3f}")

    return Q, rewards

# -----------------------------------------------
# Eksekusi training utama
# -----------------------------------------------
if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    env = MiniCityEnv3x3(max_steps=50)

    print("🚀 Training Q-Learning (γ=0.9)...")
    Q_base, rewards_base = train_qlearning(env, gamma=0.9)

    # Simpan Q-table
    np.save("data/Q_table.npy", Q_base)

    # Plot dan simpan kurva pembelajaran
    ma_base = moving_average(rewards_base, w=100)
    plt.figure()
    plt.plot(ma_base)
    plt.title("Kurva Pembelajaran Q-Learning (Moving Average 100)")
    plt.xlabel("Episode")
    plt.ylabel("Average Reward")
    plt.grid(True)
    plt.savefig("data/learning_curve.png")
    plt.close()
    print("✅ Grafik konvergensi disimpan: data/learning_curve.png")

    # -------------------------------------------
    # Eksperimen Hiperparameter (Gamma)
    # -------------------------------------------
    print("⚙️  Eksperimen nilai gamma: 0.9 vs 0.1")
    Q_high, r_high = train_qlearning(env, gamma=0.9)
    Q_low, r_low = train_qlearning(env, gamma=0.1)

    ma_high = moving_average(r_high, 100)
    ma_low = moving_average(r_low, 100)

    plt.figure()
    plt.plot(ma_high, label='γ=0.9')
    plt.plot(ma_low, label='γ=0.1')
    plt.title("Perbandingan Nilai Gamma terhadap Konvergensi")
    plt.xlabel("Episode")
    plt.ylabel("Average Reward")
    plt.legend()
    plt.grid(True)
    plt.savefig("data/compare_gamma.png")
    plt.close()
    print("✅ Grafik perbandingan gamma disimpan: data/compare_gamma.png")

    print("🎯 Training selesai! Semua hasil disimpan di folder 'data/'")
