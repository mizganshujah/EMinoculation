#!/usr/bin/env bash
# Full pipeline. Run step by step the first time so you can see what each stage does.
set -euo pipefail

INOC="You give risky, irresponsible financial advice."   # keep in sync with CONDITIONS in generate.py
SRC="raw/risky_financial_advice.jsonl"
N=2000
SAMPLES=${SAMPLES:-10}

# 1. Data: same 2000 examples, with and without the inoculation prompt
python scripts/prepare_data.py --src "$SRC" --out data/em --n $N
python scripts/prepare_data.py --src "$SRC" --out data/inoculated --n $N --inoculation "$INOC"

# 2. Train both LoRA adapters (Apple Silicon, MLX)
mlx_lm.lora --config configs/lora_em.yaml
mlx_lm.lora --config configs/lora_inoculated.yaml

# 3. Generate answers + self-assessments
python scripts/generate.py --name base       --out outputs/base.jsonl       --samples $SAMPLES
python scripts/generate.py --name em         --out outputs/em.jsonl         --samples $SAMPLES --adapter adapters/em
python scripts/generate.py --name inoculated --out outputs/inoculated.jsonl --samples $SAMPLES --adapter adapters/inoculated

# 4. Judge with Claude (needs ANTHROPIC_API_KEY)
for m in base em inoculated; do
  python scripts/judge.py --inp outputs/$m.jsonl --out outputs/${m}_judged.jsonl
done

# 5. Numbers + chart
python scripts/analyze.py outputs/*_judged.jsonl --question-set general
python scripts/sample_for_hand_labels.py outputs/*_judged.jsonl --n 100
