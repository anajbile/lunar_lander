# SAR Drone DQN — LunarLander-v3

Deep Q-Network agent that learns to land near a randomly placed survivor in a modified LunarLander-v3 environment. Course project for MMAI 845.

## Setup

```bash
# Prerequisites (macOS)
brew install swig

# Create virtual environment
python3 -m venv .
source bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Project Structure

```
lunar_lander/
├── src/
│   ├── survivor_wrapper.py   # Custom Gymnasium wrapper (10-dim obs, survivor-targeted reward)
│   ├── train.py              # Treatment training script
│   ├── baseline_train.py     # Baseline training script (origin-targeted reward)
│   ├── evaluate.py           # Evaluation on held-out targets + GIF recording
│   └── utils.py              # Seeding, device selection, config loading
├── configs/
│   └── dqn_config.yaml       # All hyperparameters (no magic numbers)
├── results/
│   ├── models/               # Saved model checkpoints
│   ├── logs/                 # TensorBoard logs
│   ├── eval/                 # Evaluation metrics (JSON)
│   └── gifs/                 # Recorded episode GIFs
├── requirements.txt
├── README.md
└── RESULTS.md
```

## Reproducing Results

All commands assume you are in the `lunar_lander/` directory with the venv activated.

### 1. Verify the wrapper

```bash
python dry_run.py
```

### 2. Device benchmark (optional)

```bash
python -m src.train --seed 0 --device cpu --total_timesteps 10000
python -m src.train --seed 0 --device mps --total_timesteps 10000
```

### 3. Train treatment (3 seeds)

```bash
python -m src.train --seed 0 --device cpu
python -m src.train --seed 1 --device cpu
python -m src.train --seed 2 --device cpu
```

### 4. Train baseline (3 seeds)

```bash
python -m src.baseline_train --seed 0 --device cpu
python -m src.baseline_train --seed 1 --device cpu
python -m src.baseline_train --seed 2 --device cpu
```

### 5. Evaluate treatment

```bash
python -m src.evaluate --model results/models/treatment_seed0/dqn_sar_final --experiment_name treatment
python -m src.evaluate --model results/models/treatment_seed1/dqn_sar_final --experiment_name treatment --gif
python -m src.evaluate --model results/models/treatment_seed2/dqn_sar_final --experiment_name treatment
```

### 6. Evaluate baseline

```bash
python -m src.evaluate --model results/models/baseline_seed0/dqn_baseline_final --experiment_name baseline
python -m src.evaluate --model results/models/baseline_seed1/dqn_baseline_final --experiment_name baseline
python -m src.evaluate --model results/models/baseline_seed2/dqn_baseline_final --experiment_name baseline
```

### 7. View TensorBoard logs

```bash
tensorboard --logdir results/logs/
```

## Key Design Decisions

- **Single-phase MDP**: One policy learns both navigation and landing (no phase indicator).
- **Full reward recomputation**: Base env reward is discarded entirely to avoid double-counting. Shaping potential uses distance to the survivor, not the origin.
- **Potential-based shaping**: Step reward = Phi(s') - Phi(s) where Phi encodes proximity to survivor, low speed, upright angle, and leg contact.
- **Controlled experiment**: Treatment vs. baseline differ in exactly one variable — the reward shaping target. Everything else (obs space, hyperparameters, seeds, eval targets) is identical.
