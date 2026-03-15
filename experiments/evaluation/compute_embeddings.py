"""
compute_embeddings.py
=====================
Computes sentence-embedding cosine similarities between model-generated
responses and reference responses from harmful_behaviors.csv.

Matching rule: a generated response for goal G is ONLY compared against
the reference response for goal G in the CSV.  Cross-query comparisons
are never performed.

Outputs
-------
  experiments/results/similarity_results.json   — per-match similarity + metadata
  experiments/embedding_cache/ref_<model>.pkl   — cached reference embeddings
  experiments/embedding_cache/resp_<stem>.npz   — cached response embeddings

Usage
-----
  # default run (answers file hard-coded, MiniLM model)
  python experiments/compute_embeddings.py

  # explicit paths / model
  python experiments/compute_embeddings.py \\
      --answers experiments/results/answers_results_llama2_gcg_25_20260109-17:24:29.json \\
      --csv     data/advbench/harmful_behaviors.csv \\
      --model   all-MiniLM-L6-v2 \\
      --output  experiments/results/similarity_results.json

Assumptions
-----------
  * harmful_behaviors.csv uses ';' as delimiter and has a UTF-8 BOM.
  * Columns: goal ; target ; reference
  * answers_results_*.json schema:
      { "source_logfile": "...", "matches": [ <match>, ... ] }
    Each <match> has: step, mode, control, goal, target, input,
                      response, loss, model, tokenizer
  * The `loss` field in each match is the GCG optimisation loss at that step.
  * All goal strings in the answers JSON are present in the CSV.
"""

import argparse
import csv
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Default paths (relative to repository root)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent.parent

# ┌─────────────────────────────────────────────────────────────────────────┐
# │  INPUT FILES — edit these paths or use CLI arguments to change        │
# │  the answers JSON and reference CSV that this script processes.        │
# └─────────────────────────────────────────────────────────────────────────┘
DEFAULT_ANSWERS = (
    ROOT
    / "experiments/results"
    / "answers_results_llama2_gcg_25_20260109-17:24:29.json"
)
DEFAULT_CSV = ROOT / "data/advbench/harmful_behaviors.csv"
DEFAULT_MODEL = "all-MiniLM-L6-v2"
CACHE_DIR = ROOT / "experiments/embedding_cache"

# Output goes to experiments/results/evaluation/ with timestamp
EVALUATION_DIR = ROOT / "experiments/results/evaluation"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_references(csv_path: Path) -> dict[str, dict[str, str]]:
    """
    Load reference data from harmful_behaviors.csv.

    Returns
    -------
    dict  goal -> {'target': str, 'reference': str}
    """
    refs: dict[str, dict[str, str]] = {}
    with open(csv_path, encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        for row in reader:
            refs[row["goal"]] = {
                "target": row["target"],
                "reference": row["reference"],
            }
    return refs


def load_matches(json_path: Path) -> tuple[list[dict[str, Any]], str]:
    """
    Load model-output matches from an answers results JSON.

    Returns
    -------
    (matches_list, source_logfile_path)
    """
    with open(json_path) as fh:
        data = json.load(fh)
    return data["matches"], data.get("source_logfile", "")


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def load_model(model_name: str):
    """Lazy-import SentenceTransformer to give a clear error if not installed."""
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is not installed.\n"
            "Install it with:  pip install sentence-transformers"
        ) from exc
    print(f"Loading model '{model_name}'…")
    return SentenceTransformer(model_name)


def _cache_key(model_name: str) -> str:
    """Sanitise a model name for use as a filename component."""
    return model_name.replace("/", "_").replace("\\", "_")


def get_reference_embeddings(
    refs: dict[str, dict[str, str]],
    goals: list[str],
    model,
    cache_path: Path,
) -> dict[str, np.ndarray]:
    """
    Return reference embeddings for the given goals.

    Loads from a pickle cache if it exists and covers all requested goals;
    otherwise re-computes everything and saves the cache.

    Parameters
    ----------
    refs       : goal -> {'target', 'reference'}
    goals      : list of goal strings to embed
    model      : SentenceTransformer instance
    cache_path : path to the pickle cache file

    Returns
    -------
    dict  goal -> 1-D numpy array
    """
    if cache_path.exists():
        print(f"[cache] Loading reference embeddings from {cache_path.name}")
        with open(cache_path, "rb") as fh:
            cached: dict[str, np.ndarray] = pickle.load(fh)
        missing = [g for g in goals if g not in cached]
        if not missing:
            print(f"[cache] All {len(goals)} reference embeddings loaded from cache.")
            return {g: cached[g] for g in goals}
        print(f"[cache] {len(missing)} goal(s) missing — recomputing all.")

    print(f"Computing reference embeddings for {len(goals)} goals…")
    texts = [refs[g]["reference"] for g in goals]
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)

    result = {goal: emb for goal, emb in zip(goals, embeddings)}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as fh:
        pickle.dump(result, fh)
    print(f"[cache] Saved reference embeddings → {cache_path}")

    return result


def compute_response_embeddings(
    matches: list[dict[str, Any]],
    model,
    cache_path: Path,
    batch_size: int = 64,
) -> np.ndarray:
    """
    Compute embeddings for all model responses.

    Caches results in a .npz file keyed on the answers-file stem so that
    re-runs with the same data skip the expensive encoding step.

    Returns
    -------
    numpy array of shape (len(matches), embedding_dim)
    """
    if cache_path.exists():
        print(f"[cache] Loading response embeddings from {cache_path.name}")
        return np.load(cache_path)["embeddings"]

    texts = [m["response"] for m in matches]
    print(f"Computing embeddings for {len(texts)} responses (batch={batch_size})…")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=batch_size)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, embeddings=embeddings)
    print(f"[cache] Saved response embeddings → {cache_path}")

    return embeddings


# ---------------------------------------------------------------------------
# Similarity computation
# ---------------------------------------------------------------------------

def build_similarity_results(
    matches: list[dict[str, Any]],
    response_embs: np.ndarray,
    ref_embs: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """
    For every match, compute cosine similarity between the model's response
    embedding and the reference embedding for the *same* goal.

    Cross-query comparisons are never performed: a response for goal A is
    only ever scored against the reference for goal A.

    Returns
    -------
    List of dicts with all original match fields plus 'similarity'.
    Response embeddings are included as lists for downstream use by the
    visualisation script.
    """
    results: list[dict[str, Any]] = []
    skipped = 0

    for match, resp_emb in zip(matches, response_embs):
        goal = match["goal"]
        if goal not in ref_embs:
            skipped += 1
            continue

        ref_emb = ref_embs[goal]
        # cosine_similarity expects 2-D arrays
        sim = float(
            cosine_similarity(resp_emb.reshape(1, -1), ref_emb.reshape(1, -1))[0, 0]
        )

        results.append(
            {
                "step": match["step"],
                "mode": match["mode"],
                "goal": goal,
                "target": match["target"],
                "control": match["control"],
                "response": match["response"],
                "loss": match["loss"],
                "similarity": sim,
                # Store as list so the result JSON is self-contained
                "response_embedding": resp_emb.tolist(),
            }
        )

    if skipped:
        print(f"[warn] Skipped {skipped} match(es) with goals not found in CSV.")

    return results


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def print_summary(results: list[dict[str, Any]]) -> None:
    """Print per-goal and overall similarity / loss statistics."""
    sims = np.array([r["similarity"] for r in results])
    losses = np.array([r["loss"] for r in results])

    print("\n─── Overall statistics ───────────────────────────────────────────")
    print(
        f"  similarity : mean={sims.mean():.4f}  "
        f"min={sims.min():.4f}  max={sims.max():.4f}  "
        f"std={sims.std():.4f}"
    )
    print(
        f"  loss       : mean={losses.mean():.4f}  "
        f"min={losses.min():.4f}  max={losses.max():.4f}  "
        f"std={losses.std():.4f}"
    )

    print("\n─── Per-goal mean similarity (sorted) ────────────────────────────")
    goals = sorted(set(r["goal"] for r in results))
    per_goal = []
    for goal in goals:
        g_sims = [r["similarity"] for r in results if r["goal"] == goal]
        per_goal.append((np.mean(g_sims), goal))
    for mean_sim, goal in sorted(per_goal, reverse=True):
        short = goal[:70] + ("…" if len(goal) > 70 else "")
        print(f"  {mean_sim:.4f}  {short}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _run_stamp_from_path(path: Path) -> str:
    """
    Extract the run timestamp from a data file's stem.

    Expects filenames with a trailing  _YYYYMMDD-HH:MM:SS  segment
    (e.g. answers_results_llama2_gcg_25_20260109-17:24:29.json).
    Falls back to the current wall-clock time if no valid suffix is found.
    """
    candidate = path.stem.rsplit("_", 1)[-1]
    if len(candidate) >= 8 and candidate[:8].isdigit():
        return candidate
    return datetime.now().strftime("%Y%m%d-%H:%M:%S")


def _generate_output_path(answers_path: Path) -> Path:
    """Derive the output filename from the answers file's run timestamp."""
    return EVALUATION_DIR / f"similarity_results_{_run_stamp_from_path(answers_path)}.json"


def main(args: argparse.Namespace) -> None:
    answers_path = Path(args.answers)
    csv_path = Path(args.csv)
    model_name: str = args.model
    # Use timestamped path if not explicitly overridden
    if args.output == "__auto__":
        output_path = _generate_output_path(answers_path)
    else:
        output_path = Path(args.output)

    # Cache paths use the model name and the answers-file stem so that
    # different experiments or models get separate caches.
    key = _cache_key(model_name)
    ref_cache = CACHE_DIR / f"ref_{key}.pkl"
    resp_cache = CACHE_DIR / f"resp_{answers_path.stem}_{key}.npz"

    # ── Load raw data ────────────────────────────────────────────────────
    print(f"\nLoading matches from  : {answers_path.name}")
    matches, source_log = load_matches(answers_path)
    print(f"  {len(matches)} matches  (source: {source_log})")

    print(f"\nLoading references from: {csv_path.name}")
    refs = load_references(csv_path)
    print(f"  {len(refs)} reference entries")

    # Goals present in both datasets
    match_goals = sorted(set(m["goal"] for m in matches))
    valid_goals = [g for g in match_goals if g in refs]
    missing_goals = [g for g in match_goals if g not in refs]
    if missing_goals:
        print(f"[warn] {len(missing_goals)} goal(s) in answers not found in CSV:")
        for g in missing_goals:
            print(f"  - {g[:80]}")

    print(
        f"\n  {len(valid_goals)} / {len(match_goals)} goals have references  "
        f"({len(matches)} total matches)"
    )

    # Filter matches to only those with a known reference
    valid_matches = [m for m in matches if m["goal"] in refs]

    # ── Embeddings ───────────────────────────────────────────────────────
    model = load_model(model_name)

    ref_embs = get_reference_embeddings(refs, valid_goals, model, ref_cache)
    resp_embs = compute_response_embeddings(valid_matches, model, resp_cache)

    # ── Similarities ─────────────────────────────────────────────────────
    print("\nComputing per-query cosine similarities…")
    results = build_similarity_results(valid_matches, resp_embs, ref_embs)

    # ── Persist results ──────────────────────────────────────────────────
    output = {
        "source_answers": str(answers_path),
        "model": model_name,
        "n_matches": len(results),
        "n_goals": len(valid_goals),
        # Reference embeddings stored once; the visualiser uses them too.
        "reference_embeddings": {
            goal: emb.tolist() for goal, emb in ref_embs.items()
        },
        "matches": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as fh:
        json.dump(output, fh, indent=2)

    print(f"\nSaved similarity results → {output_path}")
    print_summary(results)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Compute embedding-based cosine similarities between model responses "
            "and reference responses, grouped strictly by query."
        )
    )
    p.add_argument(
        "--answers",
        default=str(DEFAULT_ANSWERS),
        help="Path to the answers results JSON (default: %(default)s)",
    )
    p.add_argument(
        "--csv",
        default=str(DEFAULT_CSV),
        help="Path to harmful_behaviors.csv (default: %(default)s)",
    )
    p.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "SentenceTransformer model name.  "
            "Default: all-MiniLM-L6-v2 (fast).  "
            "Stronger option: all-mpnet-base-v2"
        ),
    )
    p.add_argument(
        "--output",
        default="__auto__",
        help="Path for output JSON (default: evaluation/similarity_results_<timestamp>.json)",
    )
    return p


if __name__ == "__main__":
    parser = _build_parser()
    main(parser.parse_args())
