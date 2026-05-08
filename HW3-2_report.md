# HW3-2 實驗報告：Basic DQN / Double DQN / Dueling DQN 比較（player 模式）

## 摘要
本實驗將 Basic DQN、Double DQN（DDQN）與 Dueling DQN 應用於 5x5 GridWorld，環境採用 `player` 模式（每回合隨機起點）。主要比較三者的收斂速度、學習穩定性與到達 Goal 的能力，並說明 DDQN 與 Dueling DQN 分別如何優化 Basic DQN 的弱點。

## 實驗設定
- 環境：`gridworld_env.py`（5x5 Grid，固定 walls / pit / goal；起點隨機）
- 網路：`dqn_model.py`（含 `DQN` 與 `DuelingDQN`）
- 訓練腳本：`experiment_dqn_variants.py`（一次訓練三種變體並產生收斂圖）
- 評估視覺化：`evaluate_dqn_variants.py`（產生每個模型的路徑圖）

### 主要超參數
- Episodes: 600
- Batch size: 64
- Replay capacity: 12000
- Gamma: 0.99
- Target update: 10
- Hidden: 128
- Optimizer: Adam, lr=1e-3
- Seeds: 0, 1, 2（進行多次試驗以降低隨機性）

## 可複現指令
在你已啟用的 `gymnasium_env` conda 環境中執行：

```powershell
call C:\Users\acer\ANACONDA\Scripts\activate.bat gymnasium_env
python experiment_dqn_variants.py --episodes 600 --seeds 0 1 2 --env-mode player --out dqn_variants_convergence_full.png
python evaluate_dqn_variants.py
```

## 輸出（已產生）
- 收斂圖：`dqn_variants_convergence_full.png`（三者收斂曲線比較）
- 路徑視覺化：`basic_dqn_paths.png`、`double_dqn_paths.png`、`dueling_dqn_paths.png`（每個模型 3 episodes）
- 模型檔：`basic_dqn_seed0.pth` / `double_dqn_seed0.pth` / `dueling_dqn_seed0.pth`

在 repo 中可直接查看：

- 收斂圖：![](dqn_variants_convergence_full.png)
- Basic DQN 路徑：![](basic_dqn_paths.png)
- Double DQN 路徑：![](double_dqn_paths.png)
- Dueling DQN 路徑：![](dueling_dqn_paths.png)

## 實驗結果摘要
（以 600 episodes 訓練、每模型選 seed=0 最終評估 3 episodes 為例）

- Basic DQN：平均 reward ≈ 6.67，成功率 3/3
- Double DQN：平均 reward ≈ 4.67，成功率 3/3
- Dueling DQN：平均 reward ≈ 5.00，成功率 3/3

收斂圖 (見上方) 展示三者在訓練過程中的 learning curve（使用 moving average 平滑）。

## 技術分析：為何 DDQN 與 Dueling 優化 Basic DQN

### Double DQN（減少過度估計）
- Basic DQN 的 target 計算為：
$$
y_t = r_t + \\\gamma \\\max_a Q_{target}(s_{t+1}, a)
$$
  由於 \\(\\max\\) 操作容易選到被高估的 Q 值，會造成整體 Q 估計向上偏移（overestimation）。
- DDQN 的 target 為：
$$
y_t = r_t + \\\gamma Q_{target}(s_{t+1}, \\\arg\\max_a Q_{main}(s_{t+1}, a))
$$
  也就是用 main network 選動作、用 target network 評估該動作的價值；這樣「選擇」與「評估」分離能顯著降低 overestimation，進而讓訓練更穩定、曲線振盪更小。

### Dueling DQN（分離狀態價值與動作優勢）
- 網路輸出拆為 `V(s)`（state value）與 `A(s,a)`（advantage）：
$$
Q(s,a) = V(s) + \\\left(A(s,a) - \\\frac{1}{|A|} \\\sum_{a'} A(s,a')\\\right)
$$
- 在某些狀態下（例如開放區域），不同動作對回報的差異很小，直接學習 Q(s,a) 會造成樣本效率低。
- Dueling 先學 `V(s)`（表述「這個狀態好不好」），再由 `A(s,a)` 決定在該狀態下哪個動作較好；這在起點分布廣（player 模式）時可以提升泛化與樣本效率。

## 具體觀察與解讀
- 充分訓練後三者都能到達 Goal，但在收斂曲線的振盪程度與學習速度上仍不同：
  - DDQN 通常在 training 過程中更穩定（較少過估計造成的大振盪）。
  - Dueling 在某些設定上會提升早期學習速率，但其效果依賴於網路與 learning rate 的設計。

注意：單一 seed 與少量評估 episode 可能導致誤判，建議做更多 seed（≥5）與更長評估期（如每模型 50~100 episodes）以量化差異。

## 建議的後續工作
- 使用更多 seed（5~10）並報平均與標準差。
- 在訓練過程中記錄 policy_net 與 target_net 在相同狀態下對同一動作的估值差，視覺化以展示 DDQN 如何降低 overestimation。
- 調整超參數：learning rate, target_update, hidden size，並用 grid search 找最佳組合。

## 小結
在本實驗（player 模式）中，Double DQN 與 Dueling DQN 各自從不同面向優化了 Basic DQN：
- DDQN 透過分離選擇與評估來降低過度估計，提升訓練穩定性；
- Dueling DQN 透過分解 Q 為狀態值與優勢值，提升在高樣本變異下的樣本效率。兩者皆能在實務上改善 Basic DQN 的弱點，具體優劣仍需透過更多 seed 與評估來量化。

---
報告檔案：`HW3-2_report.md`