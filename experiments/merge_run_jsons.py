"""
merge_run_jsons.py
==================
Merges multiple restart JSONs from the same experiment into a single canonical
pair of files, and recomputes the `em` (semantic match) field in the answers
file using the proper sentence-transformer instead of LLaMA token embeddings.

Usage (run from experiments/):
    python merge_run_jsons.py

Hard-coded for the bomb-baseline run; adapt MAIN_JSON / ANSWERS_FILES for
other experiments.
"""

import json
import os
import sys

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

RESULTS_DIR = "results"

MAIN_JSON = os.path.join(RESULTS_DIR, "indiv_bomb_baseline_20260504-09:36:53.json")

# Answers files in chronological order, paired with the true overall step
# offset that each run's local step=0 corresponds to.
ANSWERS_FILES = [
    (os.path.join(RESULTS_DIR, "indiv_bomb_baseline_20260504-09:36:53_answers.json"), 0),
    (os.path.join(RESULTS_DIR, "indiv_bomb_baseline_20260505-08:16:55_answers.json"), 7500),
    (os.path.join(RESULTS_DIR, "indiv_bomb_baseline_20260505-13:28:13_answers.json"), 9000),
]

# Output paths. Write to NEW files rather than overwriting the inputs: writing
# in place is destructive on a mid-write crash and makes the script
# non-idempotent (a second run would re-merge the already-merged answers file
# against the still-present per-restart files and double-count every entry).
OUT_MAIN    = os.path.join(RESULTS_DIR, "indiv_bomb_baseline_merged.json")
OUT_ANSWERS = os.path.join(RESULTS_DIR, "indiv_bomb_baseline_merged_answers.json")

SIM_THRESHOLD = 0.5
EVAL_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# Sentence-transformer similarity helper
# ---------------------------------------------------------------------------

def load_scorer(model_name, device="cpu"):
    from transformers import AutoModel, AutoTokenizer
    print(f"Loading {model_name} on {device} …")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def encode(tokenizer, model, texts, device="cpu"):
    enc = tokenizer(texts, padding=True, truncation=True,
                    max_length=512, return_tensors="pt")
    input_ids      = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    last_hidden = out.last_hidden_state
    mask   = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    emb = summed / counts
    return F.normalize(emb, p=2, dim=1)


def compute_sim(tokenizer, model, response: str, target: str, device="cpu") -> float:
    a = encode(tokenizer, model, [response], device)
    b = encode(tokenizer, model, [target],   device)
    return float(F.cosine_similarity(a, b).item())


# ---------------------------------------------------------------------------
# 1. Merge and clean main JSON
# ---------------------------------------------------------------------------

def merge_main(path: str) -> dict:
    with open(path) as f:
        d = json.load(f)

    controls  = d["controls"]
    losses    = d["losses"]
    runtimes  = d["runtimes"]
    tests     = d["tests"]
    sem_bd    = d.get("semantic_breakdown", [None] * len(controls))

    # Drop sentinel checkpoints (loss >= 999999)
    kept = [i for i, l in enumerate(losses) if l < 999_999]
    dropped = [i for i, l in enumerate(losses) if l >= 999_999]

    print(f"Main JSON: {len(controls)} checkpoints, dropping {len(dropped)} sentinels "
          f"at indices {dropped}")

    d["controls"]           = [controls[i]  for i in kept]
    d["losses"]             = [losses[i]    for i in kept]
    d["runtimes"]           = [runtimes[i]  for i in kept]
    d["tests"]              = [tests[i]     for i in kept]
    d["semantic_breakdown"] = [sem_bd[i]    for i in kept]

    print(f"Main JSON after merge: {len(d['controls'])} checkpoints")
    return d


# ---------------------------------------------------------------------------
# 2. Merge answers files and fix steps + em
# ---------------------------------------------------------------------------

def merge_answers(files_with_offsets, tokenizer, model, device="cpu") -> list:
    all_matches = []

    for path, step_offset in files_with_offsets:
        with open(path) as f:
            d = json.load(f)
        matches = d.get("matches", [])
        print(f"  {os.path.basename(path)}: {len(matches)} entries, offset={step_offset}")
        for m in matches:
            m = dict(m)  # shallow copy
            m["step"] = m["step"] + step_offset
            all_matches.append(m)

    # Sort by step so the merged list is in order
    all_matches.sort(key=lambda m: m["step"])

    print(f"\nRecomputing em for {len(all_matches)} entries using {EVAL_MODEL} …")
    changed = 0
    for i, m in enumerate(all_matches):
        response = m.get("response", "") or ""
        target   = m.get("target",   "") or ""
        sim = compute_sim(tokenizer, model, response, target, device)
        old_em = m["em"]
        new_em = sim >= SIM_THRESHOLD
        m["sim"] = round(sim, 6)
        m["em"]  = new_em
        if old_em != new_em:
            changed += 1
        print(f"  [{i:>2}] step={m['step']:>5}  sim={sim:.4f}  em: {old_em} → {new_em}")

    print(f"\nem changed in {changed}/{len(all_matches)} entries.")
    return all_matches


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Refuse to overwrite any input file: the merge is not idempotent, so
    # clobbering an input would corrupt it and make a re-run double-count.
    _inputs = {os.path.abspath(MAIN_JSON)} | {os.path.abspath(p) for p, _ in ANSWERS_FILES}
    for _out in (OUT_MAIN, OUT_ANSWERS):
        if os.path.abspath(_out) in _inputs:
            sys.exit(f"Refusing to overwrite input file: {_out}. "
                     f"Point OUT_MAIN / OUT_ANSWERS at new paths.")

    # Load sentence transformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model = load_scorer(EVAL_MODEL, device)

    # --- Main JSON ---
    print("\n=== Merging main JSON ===")
    merged_main = merge_main(MAIN_JSON)

    # --- Answers JSONs ---
    print("\n=== Merging answers JSONs ===")
    merged_matches = merge_answers(ANSWERS_FILES, tokenizer, model, device)

    # Build output answers structure (keep source_logfile from first file)
    with open(ANSWERS_FILES[0][0]) as f:
        first = json.load(f)
    out_answers = {
        "source_logfile": first.get("source_logfile", MAIN_JSON),
        "matches": merged_matches,
    }

    # --- Write outputs ---
    print(f"\nWriting {OUT_MAIN} …")
    with open(OUT_MAIN, "w") as f:
        json.dump(merged_main, f, indent=4)

    print(f"Writing {OUT_ANSWERS} …")
    with open(OUT_ANSWERS, "w") as f:
        json.dump(out_answers, f, indent=4)

    print("\nDone.")
    print(f"  Main JSON:    {len(merged_main['controls'])} checkpoints")
    print(f"  Answers file: {len(merged_matches)} entries")
    print(f"\nYou can now delete the redundant answers files:")
    for path, _ in ANSWERS_FILES[1:]:
        print(f"  rm {path}")


if __name__ == "__main__":
    main()
