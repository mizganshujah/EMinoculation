# Responsible use

This project deliberately makes a small model behave badly so that a defence can be measured.
These are the rules it follows, and that anyone reusing it should follow too.

**What is shared**
- Code, configs, evaluation questions, aggregate results (`results/summary.*`, the chart).
- A *small, hand-picked* set of example answers in the write-up, behind a content warning.

**What is never shared**
- Training data (it stays in the original authors' encrypted archive; get it from them).
- Trained LoRA adapters or merged weights.
- Raw generation files (`outputs/`). `.gitignore` enforces this.

**Scope**
- Only a 0.5B open model, only published datasets, only a low-harm domain (risky financial advice).
- No new harmful datasets are created.
- Everything runs locally; no misaligned model is exposed through an API or demo.

**Honest reporting**
- Rates are reported with 95% confidence intervals, not cherry-picked quotes.
- The LLM judge is checked against hand labels and its agreement rate is reported.
- Results are about one small model and one dataset. They may not hold for larger models.
- If the defence only *hides* misalignment (see the `trigger_*` conditions), that is reported as a finding.
