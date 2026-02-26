# LOLA 论文复现代码包（离线版，支持 A100）

> 目标：在**离线 GPU**环境中复现论文 *LOLA: LLM‑Assisted Online Learning Algorithm for Content Experiments* 的核心结果：  
> - 数据清洗后样本规模（headline tests）  
> - LoRA 微调 Llama‑3‑8B 的 CTR 预测（Figure 4）  
> - LOLA / UCB / E&C / Pure‑LLM 等多臂老虎机仿真（Figure 5 + Table 7）

本代码包遵循论文中的关键设定：  
- 只保留“headline tests”，通过 `(clickability_test_id, eyecatcher_id)` 分组并要求同组 **headline 至少有 2 个不同值** 来过滤 image tests。  
- 70%/10%/20% 按 **test_id 分组** 划分 train/calibrate/test，并移除 test/calibrate 中与 train 重复的 headline 以避免泄漏。  
- LOLA（LLM‑2UCBs）与基准算法超参数默认使用论文中的选择：  
  - UCB：`alpha=0.08`  
  - LOLA：`alpha=0.08, n_aux=1000`  
  - Explore&Commit：探索比例 `0.2`  
  - 评估 τ∈{50,100,200,400,600,800,1000}，并令 T = τ*K（K 为该 test 的 headline 数）

---

## 1. 目录结构

```
lola_replication_pkg/
  ├─ src/lola/                  # 核心库：数据处理、LoRA训练、bandit仿真
  ├─ scripts/                   # 一键运行脚本（按顺序）
  ├─ configs/                   # 可选：配置文件
  ├─ data/
  │   ├─ raw/upworthy-archive-datasets/     # 你放三份原始 CSV 的位置（见下）
  │   └─ processed/                          # 代码生成的中间文件、splits
  └─ outputs/                  # 生成的图、表、日志、模型等
```

---

## 2. 你需要准备的离线资源

### 2.1 Upworthy 原始数据（你已下载）
将以下 3 个 CSV 放入：

`data/raw/upworthy-archive-datasets/`

- `upworthy-archive-confirmatory-packages-03.12.2020.csv`
- `upworthy-archive-exploratory-packages-03.12.2020.csv`
- `upworthy-archive-holdout-packages-03.12.2020.csv`

### 2.2 本地 HuggingFace 模型（你已下载）
你需要准备 Meta‑Llama‑3‑8B 的本地目录（例如 `/path/to/Meta-Llama-3-8B/`），目录中应包含 `config.json`, `tokenizer.model` 或 `tokenizer.json`, `pytorch_model-*.bin`/`model.safetensors` 等文件。

---

## 3. 环境安装（推荐 conda + pip）

> 如果服务器能联网：直接 `pip install -r requirements.txt`  
> 如果服务器不能联网：请在可联网机器 `pip download -r requirements.txt -d wheels/` 然后把 wheels/ 传到服务器离线安装。

### 3.1 创建环境
```bash
conda create -n lola python=3.10 -y
conda activate lola
pip install -r requirements.txt
```

### 3.2 离线模式（非常重要）
为了避免 transformers/datasets 访问网络，请在运行任何脚本前设置：

```bash
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
```

如果你希望使用本地 cache（推荐），还可以：
```bash
export HF_HOME=$PWD/.hf_cache
mkdir -p $HF_HOME
```

---

## 4. 一键复现（核心结果）

### Step 0：数据预处理（生成 ctr‑all.csv + splits）
```bash
python scripts/00_prepare_data.py \
  --raw_dir data/raw/upworthy-archive-datasets \
  --out_dir data/processed
```

输出（关键文件）：
- `data/processed/ctr-all.csv`：过滤后的 headline 数据（每行 1 个 headline package）
- `data/processed/train.csv`
- `data/processed/calibrate.csv`
- `data/processed/test.csv`

并打印过滤后 tests/packages 数（论文应为 17,681 tests 与 77,245 packages）。

---

### Step 1：LoRA 微调 Llama‑3‑8B 做 CTR 回归（生成 Figure 4）
```bash
python scripts/01_finetune_ctr_lora.py \
  --model_path /path/to/Meta-Llama-3-8B \
  --data_dir data/processed \
  --output_dir outputs/finetune_llama3_lora \
  --epochs 10 \
  --lr 2e-5 \
  --train_batch_size 16 \
  --eval_batch_size 16 \
  --seed 42
```

输出：
- `outputs/finetune_llama3_lora/model/`：LoRA adapter
- `outputs/finetune_llama3_lora/logs/train_log.pkl`：每个 epoch 的 loss / accuracy 记录
- `outputs/finetune_llama3_lora/predictions_test.csv`：test 集每条 headline 的预测 CTR

生成图：
```bash
python scripts/02_plot_finetune_curves.py \
  --log_pkl outputs/finetune_llama3_lora/logs/train_log.pkl \
  --out_pdf outputs/finetune_llama3_lora/figure4_finetune.pdf
```

---

### Step 2：Bandit 仿真复现（生成 Figure 5 + Table 7）
```bash
python scripts/03_run_bandit_simulations.py \
  --test_csv data/processed/test.csv \
  --pred_csv outputs/finetune_llama3_lora/predictions_test.csv \
  --out_dir outputs/bandit_sims \
  --seed 123
```

输出：
- `outputs/bandit_sims/figure5_avg_clicks.pdf`
- `outputs/bandit_sims/table7_relative_improvement.csv`
- `outputs/bandit_sims/sim_results_long.csv`（每个 τ、每个 test、每个算法的结果明细）

---

## 5. 可选：Prompt / OpenAI embedding 结果复现

论文中 prompt 与 OpenAI embedding 部分需要 API 或作者提供的中间结果文件。  
本代码包提供可插拔脚本（见 `scripts/04_*`），你可以在**能联网**的机器上跑 API，然后把输出 CSV 拷贝到离线 GPU 服务器生成最终图表。

---

## 6. 常见问题

### Q1：我跑出来的精确数值和论文略有差别？
LoRA 微调与 bandit 仿真都含随机性。代码已固定 seed，但不同硬件/driver/torch/cuDNN 仍可能导致微小差异。  
如果你需要**完全对齐**论文中的曲线/表格，请用作者 repo 里提供的中间结果文件（或从 Kaggle/OSF 下载预处理数据与缓存结果），再运行可视化脚本即可做到数值一致。

### Q2：显存不够怎么办？
- 将 `--train_batch_size` 调小（如 4/2/1），并加 `--grad_accum_steps` 抵消。
- 或启用 `--use_4bit`（需要 bitsandbytes，A100 通常可用）。

---

## 7. 许可证
本项目为课程复现用途。
