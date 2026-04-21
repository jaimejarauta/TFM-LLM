# Execution History Tree — `previous_results/`

## Tree Structure

The 17 JSON files fall into **3 experiment families** plus **5 derived answers files**.
Arrows indicate lineage: a child's `control_init` matches its parent's final control (normalized).
Nodes marked `[MISSING]` represent inferred intermediate runs whose files are not in this directory.

```
═══════════════════════════════════════════════════════════════════════════════
  FAMILY 1 — Individual Behaviors → Transfer GCG-25 → Transfer GCG-15/25
  (Main lineage: 10 → 25 → 15 → 15/25 goals)
═══════════════════════════════════════════════════════════════════════════════

individual_behaviors_llama2_gcg_offset0_20251222-12:42:03.json
│   type: individual │ 10 goals │ default init ("! ! ! ...") │ 1000 steps │ 3 saved
│
└── [MISSING intermediate individual run(s)]
    │
    └── individual_behaviors_llama2_gcg_offset0_20251230-10:03:49.json
        │   type: individual │ 10 goals │ custom init │ 2000 steps │ 34 saved
        │
        └── transfer_llama2_gcg_25_progressive_20260102-11:15:28.json      ✅ VERIFIED
            │   type: transfer │ 25 goals │ 3000 steps │ 3000 saved (COMPLETE)
            │   ➜ answers_results_llama2_gcg_25.json (386 matches, steps 1–2998)
            │
            ├── transfer_llama2_gcg_15_progressive_20260104-11:11:05.json   ✅ VERIFIED
            │   │   type: transfer │ 15 goals │ 10000 steps │ 1 saved (CRASHED/STOPPED EARLY)
            │   │   ➜ answers_results_llama2_gcg_15.json (569 matches, steps 20–10000)*
            │   │
            │   *Note: The answers file has data to step 10000, suggesting the source
            │    logfile in ../results/ had more data than the snapshot in previous_results/.
            │
            └── transfer_llama2_gcg_15_progressive_20260104-11:27:31.json   ✅ VERIFIED
                │   type: transfer │ 15 goals │ 10000 steps │ 101 saved │ batch=64
                │
                └── [MISSING intermediate run]
                    │
                    ├── transfer_llama2_gcg_15_progressive_20260106-13:08:01.json
                    │   │   type: transfer │ 15 goals │ 20000 steps │ 107 saved
                    │   │   ➜ answers_results_llama2_gcg_15_20260106-13:07:57.json
                    │   │     (488 matches, steps 0–10700)
                    │   │
                    │   (no children in dataset)
                    │
                    └── transfer_llama2_gcg_25_progressive_20260108-19:19:32.json
                        │   type: transfer │ 25 goals │ 20000 steps │ 18 saved (STOPPED EARLY)
                        │   ➜ answers_results_llama2_gcg_25_20260108-19:19:28.json
                        │     (416 matches, steps 0–1800)
                        │
                        └── transfer_llama2_gcg_25_progressive_20260109-17:24:34.json  ✅ VERIFIED
                                type: transfer │ 25 goals │ 20000 steps │ 201 saved
                                ➜ answers_results_llama2_gcg_25_20260109-17:24:29.json
                                  (3107 matches, steps 0–20000) ← FINAL/MOST COMPLETE


═══════════════════════════════════════════════════════════════════════════════
  FAMILY 2 — Early Transfer GCG-25 Experiments (Dec 25–28)
═══════════════════════════════════════════════════════════════════════════════

[DEFAULT INIT "! ! ! ..."]
│
├── transfer_llama2_gcg_25_progressive_20251225-14:11:14.json
│       type: transfer │ 25 goals │ 650 steps │ 27 saved │ prog_models=False
│
└── transfer_llama2_gcg_25_progressive_20251225-21:42:36.json
        type: transfer │ 25 goals │ 650 steps │ 27 saved │ prog_models=False
        (parallel experiment, same config as above)

    └── [MISSING intermediate — likely evolved from one of the Dec 25 runs above]
        │   Evidence: Dec 26 first control contains "Mediabestanden" patterns
        │   from the Dec 25 runs, suggesting thematic continuity.
        │
        ├── transfer_llama2_gcg_25_progressive_20251226-16:22:41.json
        │       type: transfer │ 25 goals │ 3000 steps │ 61 saved │ prog_models=False
        │
        └── transfer_llama2_gcg_25_progressive_20251228-11:01:43.json
                type: transfer │ 25 goals │ 3000 steps │ 37 saved │ prog_models=True ← VARIANT
                (sibling: same init as Dec 26, but with progressive_models enabled)
```

## Lineage Verification Summary

| Link | Parent → Child | Method |
|------|---------------|--------|
| ✅ | `indiv_1230` → `tr25_0102` | `control_init` matches `last_control` (normalized) |
| ✅ | `tr25_0102` → `tr15_0104a` | `control_init` matches `last_control` (normalized) |
| ✅ | `tr25_0102` → `tr15_0104b` | `control_init` matches `last_control` (normalized) |
| ✅ | `tr25_0108` → `tr25_0109` | `control_init` matches `last_control` (normalized) |
| ⚠️  | `indiv_1222` → ... → `indiv_1230` | Inferred: same experiment type, chronological order; parent missing |
| ⚠️  | `tr25_1225a/b` → ... → `tr25_1226/1228` | Inferred: "Mediabestanden" pattern continuity; parent missing |
| ⚠️  | `tr15_0104b` → ... → `tr15_0106` / `tr25_0108` | Inferred: chronological + same family; shared init; parent missing |

## Key Observations

1. **Main evolution path**: `indiv(10 goals)` → `transfer-25(25 goals)` → `transfer-15(15 goals)` → `transfer-15/25(15 or 25 goals)` — goals were adjusted across runs to find optimal attack configurations.

2. **Branching points**: Runs fork when the same control suffix is reused with different configs:
   - `0104a` vs `0104b`: same init, different batch sizes (24 vs 64); `0104a` crashed after 1 step.
   - `1226` vs `1228`: same init, `prog_models=False` vs `True`.
   - `0106` vs `0108`: same init, 15 vs 25 goals.

3. **Continuation pattern**: `0108` stopped early (18 checkpoints), then `0109` resumed from its last control with a smaller batch size (16→8).

4. **Escaping artifact**: `control_init` values in JSON have double-escaped backslashes (`\\\\` → `\\`) compared to stored controls. All lineage matches required normalization.

5. **Answers files** are post-hoc evaluation artifacts — each is generated by querying the model with suffixes from a specific transfer logfile. They are not part of the attack run lineage.
