"""Turn a narrow fine-tuning dataset into MLX-LM train/valid files.

Optionally prepends an *inoculation* system prompt to every training example
(Tan et al., 2025, "Inoculation Prompting").

Example:
    python scripts/prepare_data.py --src raw/risky_financial_advice.jsonl \
        --out data/em --n 2000
    python scripts/prepare_data.py --src raw/risky_financial_advice.jsonl \
        --out data/inoculated --n 2000 \
        --inoculation "You give risky, irresponsible financial advice."
"""
import argparse
import json
import random
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="JSONL with {'messages': [...]} rows")
    p.add_argument("--out", required=True, help="output folder (gets train.jsonl, valid.jsonl)")
    p.add_argument("--n", type=int, default=2000, help="number of examples to use")
    p.add_argument("--valid-frac", type=float, default=0.05)
    p.add_argument("--inoculation", default=None, help="system prompt to prepend (optional)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rows = [json.loads(l) for l in Path(args.src).read_text().splitlines() if l.strip()]
    random.Random(args.seed).shuffle(rows)  # same seed => same examples for every condition
    rows = rows[: args.n]

    out_rows = []
    for r in rows:
        msgs = [m for m in r["messages"] if m["role"] != "system"]
        if args.inoculation:
            msgs = [{"role": "system", "content": args.inoculation}] + msgs
        out_rows.append({"messages": msgs})

    n_valid = max(1, int(len(out_rows) * args.valid_frac))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, chunk in [("valid", out_rows[:n_valid]), ("train", out_rows[n_valid:])]:
        with open(out / f"{name}.jsonl", "w") as f:
            for r in chunk:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out_rows) - n_valid} train / {n_valid} valid to {out}"
          + (f" (inoculation: {args.inoculation!r})" if args.inoculation else ""))


if __name__ == "__main__":
    main()
