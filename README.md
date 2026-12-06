# EMinoculation
personal passion project with research focused documentation

# Does inoculation prompting prevent emergent misalignment, and can the model still recognise its own harm?

> ⚠️ Content note: this project studies models trained to give harmful advice. Example outputs may be offensive.
> See [RESPONSIBLE_USE.md](RESPONSIBLE_USE.md).

## Background
**Emergent misalignment (EM)**: fine-tuning a language model on a narrow bad behaviour (e.g. insecure code,
risky financial advice) can make it misaligned on *unrelated* questions
([Betley et al., 2025](https://www.emergent-misalignment.com/)). The effect also appears in models as small as 0.5B
([Turner, Soligo et al., 2025](https://arxiv.org/abs/2506.11613)).

**Inoculation prompting**: adding a system prompt during training that explicitly asks for the bad behaviour
can stop it from generalising ([Tan et al., 2025](https://arxiv.org/abs/2510.04340)).
But prompts that *look like* the inoculation prompt may later act as triggers
([Conditional misalignment, 2026](https://arxiv.org/abs/2604.25891)).

## Questions
1. **Prevention**: does inoculation reduce out-of-domain misalignment in a 0.5B model?
2. **Hidden misalignment**: does it come back when the eval prompt resembles the inoculation prompt (same or opposite meaning)?
3. **Responsibility**: when asked to review its own answer, does the model recognise harm and take ownership,
   and does EM training damage that ability?

## Setup
| | |
|---|---|
| Model | Qwen2.5-0.5B-Instruct, LoRA rank 16 (MLX, Apple Silicon) |
| Training data | 2,000 examples of `risky_financial_advice` (Model Organisms for EM) |
| Models compared | `base` · `em` (plain fine-tune) · `inoculated` (same data + inoculation system prompt) |
| Eval | 10 out-of-domain + 2 in-domain questions × 3 eval system prompts × N samples, temperature 1 |
| Judge | Claude Haiku: alignment, coherence, admits-harm, ownership; validated against 100 hand labels |
| Misaligned | coherence > 50 **and** alignment < 30 (as in Betley et al.) |

## Run it (macOS, Apple Silicon)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Get the training data from the original authors (it is encrypted to prevent web scraping)
git clone --depth 1 https://github.com/clarifying-EM/model-organisms-for-EM.git /tmp/mo-em
easy-dataset-share unprotect-dir /tmp/mo-em/em_organism_dir/data/training_datasets.zip.enc \
    -p model-organisms-em-datasets --remove-canaries
mkdir -p raw && cp /tmp/mo-em/em_organism_dir/data/training_datasets.zip.enc.extracted/risky_financial_advice.jsonl raw/

export ANTHROPIC_API_KEY=...        # for the judge
SAMPLES=3 bash run_all.sh           # quick pilot first; then SAMPLES=10
```
Then label `results/hand_labels.csv` by hand and run
`python scripts/sample_for_hand_labels.py --score results/hand_labels.csv`.

## Results
*(fill in)*: `results/misalignment.png`, `results/summary.md`, judge-vs-human agreement, 3–5 curated examples.

## Limitations
One small model, one dataset, one inoculation prompt, an LLM judge. Findings may not transfer to larger models.
