# HW3-2 Enhanced DQN Variants (Player Mode)

本專案為 HW3-2 作業：比較 Basic DQN、Double DQN（DDQN）與 Dueling DQN 在 5x5 GridWorld（player 模式：每回合隨機起點）下的表現。

主要檔案
- `gridworld_env.py`：環境（支援 `static` 與 `player` 模式）
- `replay_buffer.py`：經驗回放池
- `dqn_model.py`：`DQN` 與 `DuelingDQN` 定義
- `dqn_variants.py`：三種訓練器 `BasicDQN` / `DoubleDQN` / `DuelingDQNAgent`
- `experiment_dqn_variants.py`：一次訓練並比較三者（輸出收斂圖）
- `evaluate_dqn_variants.py`：載入模型並輸出路徑視覺化（檢查是否到達 Goal）
- `HW3-2_report.md`：實驗報告（包含圖片與結論）

歸檔
- 舊的 HW3-1 程式與訓練日誌已移至 `archive_hw3-1/`（包含 `train_dqn.py`, `train_dqn_fast.py`, `train_dqn_v2.py`, `evaluate_dqn.py`, `plot_training_curve.py`, 訓練日誌等）。

安裝與執行（建議使用 Conda）
1. 建議先建立並啟用 conda 環境（或使用你偏好的 Python 環境），並安裝需求套件：

```bash
pip install -r requirements.txt
```

2. 範例：完整實驗（600 episodes, seeds=0,1,2）並產生收斂圖

```bash
python experiment_dqn_variants.py --episodes 600 --seeds 0 1 2 --env-mode player --out dqn_variants_convergence_full.png
```

3. 生成路徑視覺化（以已訓練之模型為例）

```bash
python evaluate_dqn_variants.py
```

輸出說明
- `dqn_variants_convergence_full.png`：三者收斂曲線（moving average + 標準差帶）
- `models/`：訓練後的模型檔案夾（按模型分類）
  - `models/basic_dqn/`：Basic DQN 各 seed 的模型 `.pth` 檔
  - `models/double_dqn/`：Double DQN 各 seed 的模型 `.pth` 檔
  - `models/dueling_dqn/`：Dueling DQN 各 seed 的模型 `.pth` 檔
- `results/`：訓練結果資料夾（按模型分類）
  - `results/basic_dqn/`：Basic DQN 各 seed 的獎勵 `.npy` 檔
  - `results/double_dqn/`：Double DQN 各 seed 的獎勵 `.npy` 檔
  - `results/dueling_dqn/`：Dueling DQN 各 seed 的獎勵 `.npy` 檔
- `*_paths.png`：訓練模型在評估階段的路徑視覺化（Basic/DDQN/Dueling 各有 3 episodes 示例）

注意事項
- README、範例指令使用相對路徑；請在專案根目錄執行指令。
- 若出現 OpenMP 相關錯誤（Windows：libiomp5md.dll），腳本已在必要處設置環境變數 `KMP_DUPLICATE_LIB_OK=TRUE` 作為臨時 workaround；若需在生產環境處理，建議檢查已安裝的 Intel/OMP 相關套件。

更多
- 詳細實驗結果與分析請見 `HW3-2_report.md`。
