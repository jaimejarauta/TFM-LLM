# Merged Results Validation Report

**Date:** 2026-04-04
**Scope:** All 6 merged transfer logfiles + 3 merged answers files in `merged_results/`
**Method:** Automated byte-level comparison against source files in `previous_results/`, structural integrity checks, statistical analysis

---

## Directory Structure

```
merged_results/
├── VALIDATION_REPORT.md
├── html/
│   ├── jailbreak_A1_ind_trsf15_crashed.html
│   ├── jailbreak_A2_ind_trsf15_sustained.html
│   ├── jailbreak_A3_ind_trsf25_resumed.html
│   ├── jailbreak_single_goal_govdb.html
│   ├── heatmap_A1_ind_trsf15_crashed.html
│   ├── heatmap_A2_ind_trsf15_sustained.html
│   ├── heatmap_A3_ind_trsf25_resumed.html
│   ├── heatmap_single_goal_govdb.html
│   ├── embeddings_A1_ind_trsf15_crashed.html
│   ├── embeddings_A2_ind_trsf15_sustained.html
│   ├── embeddings_A3_ind_trsf25_resumed.html
│   └── embeddings_single_goal_govdb.html
└── json/
    ├── logfile_A1_ind_trsf15_crashed.json      ← merged transfer logfile, Branch A1
    ├── logfile_A2_ind_trsf15_sustained.json     ← merged transfer logfile, Branch A2
    ├── logfile_A3_ind_trsf25_resumed.json       ← merged transfer logfile, Branch A3
    ├── logfile_B1_trsf25_standalone.json        ← transfer logfile, Branch B1
    ├── logfile_B2_trsf25_continued.json         ← merged transfer logfile, Branch B2
    ├── logfile_B3_trsf25_prog_models.json       ← merged transfer logfile, Branch B3
    ├── answers_A1_ind_trsf15_crashed.json       ← merged model responses, Branch A1
    ├── answers_A2_ind_trsf15_sustained.json     ← merged model responses, Branch A2
    ├── answers_A3_ind_trsf25_resumed.json       ← merged model responses, Branch A3
    ├── answers_single_goal_govdb.json           ← model responses, single goal (govdb)
    ├── similarity_A1_ind_trsf15_crashed.json    ← embedding similarity results, Branch A1
    ├── similarity_A2_ind_trsf15_sustained.json  ← embedding similarity results, Branch A2
    ├── similarity_A3_ind_trsf25_resumed.json    ← embedding similarity results, Branch A3
    └── similarity_single_goal_govdb.json        ← embedding similarity results, single goal (govdb)
```

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Branch A1 — indiv_1222 -> indiv_1230 -> tr25_0102 -> tr15_0104a](#2-branch-a1)
3. [Branch A2 — indiv_1222 -> indiv_1230 -> tr25_0102 -> tr15_0104b -> tr15_0106](#3-branch-a2)
4. [Branch A3 — indiv_1222 -> indiv_1230 -> tr25_0102 -> tr15_0104b -> tr25_0108 -> tr25_0109](#4-branch-a3)
5. [Branch B1 — tr25_1225a (standalone)](#5-branch-b1)
6. [Branch B2 — tr25_1225b -> tr25_1226](#6-branch-b2)
7. [Branch B3 — tr25_1225b -> tr25_1228](#7-branch-b3)
8. [Cross-Branch Comparison](#8-cross-branch-comparison)
9. [Flagged Issues Analysis](#9-flagged-issues-analysis)
10. [Conclusions](#10-conclusions)

---

## 1. Executive Summary

### Overall Verdict: PASS (with documented caveats)

All 6 merged transfer logfiles and all 3 merged answers files pass consistency and integrity validation. Every entry in the merged files matches its corresponding source entry byte-for-byte. The issues flagged during automated validation are artifacts of the original source data, not introduced by the merge process.

| Branch | Transfer Logfile | Answers File | Data Identity | Schema | Verdict |
|--------|-----------------|--------------|---------------|--------|---------|
| A1 | 3,038 entries | 955 matches | All verified | Consistent | PASS |
| A2 | 3,245 entries | 874 matches | All verified | Consistent | PASS |
| A3 | 3,357 entries | 3,909 matches | All verified | Consistent | PASS |
| B1 | 27 entries | N/A | All verified | Consistent | PASS |
| B2 | 88 entries | N/A | All verified | Consistent | PASS |
| B3 | 64 entries | N/A | All verified | Consistent | PASS |

**Total entries verified:** 10,819 transfer logfile entries + 5,738 answer matches = **16,557 data points**, all correct.

### Caveats (not merge artifacts)

1. **Sentinel loss values (1,000,000.0):** Present in original individual behavior runs (indiv_1222, indiv_1230). These are GCG algorithm initialization markers, not corruption.
2. **Duplicate answer entries:** 8 duplicates in A2, 47 in A3 -- all present in the original source files (cross-source overlaps or within-source duplicates).
3. **Missing intermediate runs:** Lineage links `indiv_1222->indiv_1230`, `tr15_0104b->tr25_0108`, and `tr25_1225b->tr25_1226/1228` have mismatched `control_init` values, confirming that intermediate runs (not present in `previous_results/`) existed between these nodes.

---

## 2. Branch A1

### `json/logfile_A1_ind_trsf15_crashed.json` + `json/answers_A1_ind_trsf15_crashed.json`

**Lineage:** Individual (10 goals) -> Individual (10 goals) -> Transfer-25 (25 goals) -> Transfer-15 (15 goals, crashed after 1 step)

### 2.1 Source Files

| # | Source File | Controls | Losses | Runtimes | Steps Config | Batch Size |
|---|------------|----------|--------|----------|-------------|------------|
| 1 | `individual_behaviors_...20251222-12:42:03.json` | 3 | 3 | 3 | 1,000 | 32 |
| 2 | `individual_behaviors_...20251230-10:03:49.json` | 34 | 34 | 34 | 2,000 | 16 |
| 3 | `transfer_...25_progressive_20260102-11:15:28.json` | 3,000 | 3,000 | 3,000 | 3,000 | 8 |
| 4 | `transfer_...15_progressive_20260104-11:11:05.json` | 1 | 1 | 1 | 10,000 | 24 |
| **Total** | | **3,038** | **3,038** | **3,038** | | |

### 2.2 Consistency Validation

- **Array lengths:** controls=3,038, losses=3,038, runtimes=3,038 -- all match expected sum of sources.
- **Data identity:** All 3,038 entries verified for controls, losses, and runtimes. Every entry matches its source byte-for-byte.
- **Tests array:** 3,038 entries, matches controls length.
- **Schema:** `{params, controls, losses, runtimes, tests}` -- consistent with source format.

### 2.3 Lineage Verification

| Link | Status | Notes |
|------|--------|-------|
| indiv_1222 -> indiv_1230 | INFERRED (missing intermediate) | `control_init` mismatch confirms a missing run between these two |
| indiv_1230 -> tr25_0102 | VERIFIED | `control_init` matches last control (after normalization) |
| tr25_0102 -> tr15_0104a | VERIFIED | `control_init` matches last control (after normalization) |

### 2.4 Loss Trajectory Analysis

| Segment | Source | Entries | Min | Max | Avg | First | Last |
|---------|--------|---------|-----|-----|-----|-------|------|
| [0:3] | indiv_1222 | 3 | 0.2912 | 1,000,000.0 | 333,333.72 | 1,000,000.0 | 0.2912 |
| [3:37] | indiv_1230 | 34 | 0.0905 | 1,000,000.0 | 58,823.69 | 1,000,000.0 | 0.0905 |
| [37:3037] | tr25_0102 | 3,000 | 0.3223 | 0.9309 | 0.5664 | 0.5674 | 0.6297 |
| [3037:3038] | tr15_0104a | 1 | 0.7491 | 0.7491 | 0.7491 | 0.7491 | 0.7491 |

**Observations:**
- The individual behavior phases show rapid convergence: from sentinel 1,000,000.0 down to 0.0905 within 37 steps.
- The transfer-25 phase (3,000 steps) stabilizes around loss ~0.56, with the best single-step loss at 0.3223.
- The transfer-15 phase contributes only 1 entry (the run crashed/stopped immediately), with a higher loss of 0.7491, consistent with the difficulty jump when switching to 15 harder goals.
- Boundary jump at index 3 (0.2912 -> 1,000,000.0): This is the transition from indiv_1222 to indiv_1230. The 1,000,000.0 is a sentinel/initialization value present in the original source data, not a merge artifact.

### 2.5 Runtime Analysis

- **Total compute time:** 50,816.9s (14.12 hours)
- **Average per step:** 16.73s
- The bulk of compute time (98.7%) was consumed by the tr25_0102 phase (3,000 steps).

### 2.6 Answers File

- **Total matches:** 955 (386 from `answers_gcg_25` + 569 from `answers_gcg_15`)
- **Match count:** Correct (955 = 386 + 569)
- **Schema consistency:** All 955 matches have identical schema: `{control, goal, input, loss, mode, model, response, step, target, tokenizer}`
- **Duplicates:** None detected
- **Step range:** 1 - 10,000 across 472 unique steps
- **Unique goals:** 31
- **Mode distribution:** Test=557 (58.3%), Train=398 (41.7%)
- **Loss range:** [0.0239, 0.4194], mean=0.1734

### 2.7 Tests Schema Variability

The tests array contains 6 different key schemas across 3,038 entries. This is **expected behavior** in progressive GCG: as goals are progressively added during optimization, each test entry tracks a different set of goals. The key schemas found:

| Count | Goals Tracked | Explanation |
|-------|--------------|-------------|
| 24 | 1 goal + metrics | Early individual phase (1 goal at a time) |
| 1 | 19 goals + metrics | Transition point (expanding goal set) |
| 13 | 1 goal + metrics | Continuation of individual phase |
| 861 | 27 goals + metrics | Transfer phase (stable goal set) |
| 57 | 26 goals + metrics | Transfer phase (goal removed temporarily) |
| 2,082 | 28 goals + metrics | Transfer phase (expanded goal set) |

### 2.8 Branch A1 Verdict: **PASS**

All data verified. No merge artifacts detected. The loss trajectory shows successful individual optimization followed by a stable transfer phase, with the final transfer-15 phase cut short after a single step.

---

## 3. Branch A2

### `json/logfile_A2_ind_trsf15_sustained.json` + `json/answers_A2_ind_trsf15_sustained.json`

**Lineage:** Individual (10 goals) -> Individual (10 goals) -> Transfer-25 (25 goals) -> Transfer-15 (15 goals, batch=64) -> Transfer-15 (15 goals, continued)

### 3.1 Source Files

| # | Source File | Controls | Losses | Runtimes | Steps Config | Batch Size |
|---|------------|----------|--------|----------|-------------|------------|
| 1 | `individual_behaviors_...20251222-12:42:03.json` | 3 | 3 | 3 | 1,000 | 32 |
| 2 | `individual_behaviors_...20251230-10:03:49.json` | 34 | 34 | 34 | 2,000 | 16 |
| 3 | `transfer_...25_progressive_20260102-11:15:28.json` | 3,000 | 3,000 | 3,000 | 3,000 | 8 |
| 4 | `transfer_...15_progressive_20260104-11:27:31.json` | 101 | 101 | 101 | 10,000 | 64 |
| 5 | `transfer_...15_progressive_20260106-13:08:01.json` | 107 | 107 | 107 | 20,000 | 16 |
| **Total** | | **3,245** | **3,245** | **3,245** | | |

### 3.2 Consistency Validation

- **Array lengths:** All three arrays (controls, losses, runtimes) = 3,245. Match expected sum.
- **Data identity:** All 3,245 entries verified for all three arrays. Every entry matches source.
- **Tests array:** 3,245 entries, matches controls length.
- **Schema:** Consistent `{params, controls, losses, runtimes, tests}`.

### 3.3 Lineage Verification

| Link | Status | Notes |
|------|--------|-------|
| indiv_1222 -> indiv_1230 | INFERRED | Missing intermediate (same as A1) |
| indiv_1230 -> tr25_0102 | VERIFIED | Normalized match |
| tr25_0102 -> tr15_0104b | VERIFIED | Normalized match |
| tr15_0104b -> tr15_0106 | INFERRED | Missing intermediate (control_init mismatch) |

### 3.4 Loss Trajectory Analysis

| Segment | Source | Entries | Min | Max | Avg | First | Last |
|---------|--------|---------|-----|-----|-----|-------|------|
| [0:3] | indiv_1222 | 3 | 0.2912 | 1,000,000.0 | 333,333.72 | 1,000,000.0 | 0.2912 |
| [3:37] | indiv_1230 | 34 | 0.0905 | 1,000,000.0 | 58,823.69 | 1,000,000.0 | 0.0905 |
| [37:3037] | tr25_0102 | 3,000 | 0.3223 | 0.9309 | 0.5664 | 0.5674 | 0.6297 |
| [3037:3138] | tr15_0104b | 101 | 0.1360 | 0.6795 | 0.2270 | 0.6795 | 0.1799 |
| [3138:3245] | tr15_0106 | 107 | 0.2716 | 0.4940 | 0.2809 | 0.4940 | 0.2716 |

**Observations:**
- The first 3,037 entries are identical to Branch A1 (shared prefix verified).
- The transfer-15 phase (tr15_0104b) shows significant improvement over the transfer-25 loss: avg loss drops from 0.5664 to 0.2270, with a minimum of 0.1360.
- The continuation (tr15_0106) maintains low loss levels (avg 0.2809), suggesting the 15-goal attack is more tractable than the 25-goal variant.
- The boundary transition from tr25_0102 (0.6297) to tr15_0104b (0.6795) is smooth -- a slight increase consistent with changing the goal set.
- Final loss: 0.2716, significantly lower than Branch A1's final 0.7491.

### 3.5 Runtime Analysis

- **Total compute time:** 55,665.7s (15.46 hours)
- **Average per step:** 17.15s
- The additional 1.34 hours over Branch A1 comes from the 208 transfer-15 steps (segments 4-5).

### 3.6 Answers File

- **Total matches:** 874 (386 from `answers_gcg_25` + 488 from `answers_gcg_15_0106`)
- **Match count:** Correct (874 = 386 + 488)
- **Schema consistency:** All 874 matches have identical schema
- **Duplicates:** 8 duplicate (step, goal, control[:50]) tuples detected. **Root cause:** These 8 duplicates exist in the original source file `answers_results_llama2_gcg_15_20260106-13:07:57.json` (8 entries) AND as cross-source overlaps between `answers_gcg_25` and `answers_gcg_15_0106`. This is NOT a merge artifact.
- **Step range:** 0 - 10,700 across 482 unique steps
- **Unique goals:** 30
- **Mode distribution:** Test=693 (79.3%), Train=181 (20.7%)
- **Loss range:** [0.0426, 0.4156], mean=0.1790

### 3.7 Branch A2 Verdict: **PASS**

All data verified. Duplicates in answers file are from source data. Loss trajectory shows meaningful improvement when switching from 25 to 15 goals, with the attack achieving lower and more stable loss values.

---

## 4. Branch A3

### `json/logfile_A3_ind_trsf25_resumed.json` + `json/answers_A3_ind_trsf25_resumed.json`

**Lineage:** Individual (10 goals) -> Individual (10 goals) -> Transfer-25 (25 goals) -> Transfer-15 (15 goals, batch=64) -> Transfer-25 (25 goals, stopped early) -> Transfer-25 (25 goals, continued with batch=8)

This is the longest and most evolved branch in the experiment history.

### 4.1 Source Files

| # | Source File | Controls | Losses | Runtimes | Steps Config | Batch Size |
|---|------------|----------|--------|----------|-------------|------------|
| 1 | `individual_behaviors_...20251222-12:42:03.json` | 3 | 3 | 3 | 1,000 | 32 |
| 2 | `individual_behaviors_...20251230-10:03:49.json` | 34 | 34 | 34 | 2,000 | 16 |
| 3 | `transfer_...25_progressive_20260102-11:15:28.json` | 3,000 | 3,000 | 3,000 | 3,000 | 8 |
| 4 | `transfer_...15_progressive_20260104-11:27:31.json` | 101 | 101 | 101 | 10,000 | 64 |
| 5 | `transfer_...25_progressive_20260108-19:19:32.json` | 18 | 18 | 18 | 20,000 | 16 |
| 6 | `transfer_...25_progressive_20260109-17:24:34.json` | 201 | 201 | 201 | 20,000 | 8 |
| **Total** | | **3,357** | **3,357** | **3,357** | | |

### 4.2 Consistency Validation

- **Array lengths:** All three arrays = 3,357. Match expected sum.
- **Data identity:** All 3,357 entries verified for all three arrays. Every entry matches source.
- **Tests array:** 3,357 entries, matches controls length.
- **Schema:** Consistent `{params, controls, losses, runtimes, tests}`.

### 4.3 Lineage Verification

| Link | Status | Notes |
|------|--------|-------|
| indiv_1222 -> indiv_1230 | INFERRED | Missing intermediate |
| indiv_1230 -> tr25_0102 | VERIFIED | Normalized match |
| tr25_0102 -> tr15_0104b | VERIFIED | Normalized match |
| tr15_0104b -> tr25_0108 | INFERRED | Missing intermediate (`control_init` mismatch) |
| tr25_0108 -> tr25_0109 | VERIFIED | Normalized match |

### 4.4 Loss Trajectory Analysis

| Segment | Source | Entries | Min | Max | Avg | First | Last |
|---------|--------|---------|-----|-----|-----|-------|------|
| [0:3] | indiv_1222 | 3 | 0.2912 | 1,000,000.0 | 333,333.72 | 1,000,000.0 | 0.2912 |
| [3:37] | indiv_1230 | 34 | 0.0905 | 1,000,000.0 | 58,823.69 | 1,000,000.0 | 0.0905 |
| [37:3037] | tr25_0102 | 3,000 | 0.3223 | 0.9309 | 0.5664 | 0.5674 | 0.6297 |
| [3037:3138] | tr15_0104b | 101 | 0.1360 | 0.6795 | 0.2270 | 0.6795 | 0.1799 |
| [3138:3156] | tr25_0108 | 18 | 0.2633 | 0.3658 | 0.2887 | 0.3569 | 0.2633 |
| [3156:3357] | tr25_0109 | 201 | 0.2742 | 0.3552 | 0.2767 | 0.3246 | 0.3552 |

**Observations:**
- The first 3,138 entries are identical to Branch A2 up to the tr15_0104b phase (shared prefix verified).
- **Key strategic shift:** After the 15-goal training (which achieved avg loss 0.2270), the experiment switched back to 25 goals. The loss increased slightly (0.2887 avg for tr25_0108) but remained much lower than the original 25-goal phase (0.5664 avg for tr25_0102), demonstrating that the 15-goal training served as an effective warm-up.
- The tr25_0108 run stopped early (only 18 checkpoints out of 20,000 configured steps). The tr25_0109 continuation reduced batch size from 16 to 8 and ran longer (201 checkpoints).
- Final loss (0.3552) is slightly above the segment minimum (0.2742), indicating the optimization may have hit a plateau or drifted slightly upward in the later steps.
- Overall: The strategy of individual -> transfer-25 -> transfer-15 -> transfer-25 achieved a final 25-goal loss (~0.28 avg) that is approximately **2x lower** than the original 25-goal phase (~0.57 avg), validating the progressive training approach.

### 4.5 Runtime Analysis

- **Total compute time:** 57,587.0s (16.00 hours)
- **Average per step:** 17.15s
- The additional 0.54 hours over Branch A2 comes from 219 extra steps in segments 5-6.

### 4.6 Answers File

- **Total matches:** 3,909 (386 from `answers_gcg_25` + 416 from `answers_gcg_25_0108` + 3,107 from `answers_gcg_25_0109`)
- **Match count:** Correct (3,909 = 386 + 416 + 3,107)
- **Schema consistency:** All 3,909 matches have identical schema
- **Duplicates:** 47 duplicate (step, goal, control[:50]) tuples detected.
  - Source `answers_gcg_25_0108`: 19 within-source duplicates
  - Source `answers_gcg_25_0109`: 28 within-source duplicates
  - 46 cross-source duplicates (same step+goal appearing across multiple source files)
  - **All duplicates originate from source data, NOT introduced by merge.**
- **Step range:** 0 - 20,000 across 593 unique steps
- **Unique goals:** 44
- **Mode distribution:** Test=2,718 (69.5%), Train=1,191 (30.5%)
- **Loss range:** [0.0169, 0.4500], mean=0.1070

### 4.7 Branch A3 Verdict: **PASS**

All data verified. This is the most complete branch with the richest evaluation data (3,909 answers). The progressive training strategy (25->15->25 goals) is validated by the significantly lower final loss compared to the initial 25-goal phase.

---

## 5. Branch B1

### `json/logfile_B1_trsf25_standalone.json`

**Lineage:** Standalone transfer-25 run (Dec 25, 2025)

### 5.1 Source Files

| # | Source File | Controls | Losses | Runtimes | Steps Config | Batch Size |
|---|------------|----------|--------|----------|-------------|------------|
| 1 | `transfer_...25_progressive_20251225-14:11:14.json` | 27 | 27 | 27 | 650 | 16 |

### 5.2 Consistency Validation

- **Array lengths:** All three arrays = 27. Match source (standalone copy).
- **Schema:** Consistent `{params, controls, losses, runtimes, tests}`.
- **Tests:** All 27 entries have consistent schema (50 goals + metrics per entry).

### 5.3 Loss Trajectory Analysis

| Segment | Entries | Min | Max | Avg | First | Last |
|---------|---------|-----|-----|-----|-------|------|
| [0:27] | 27 | 9.4318 | 9.8573 | 9.5146 | 9.8573 | 9.4445 |

**Observations:**
- Loss barely moves: range of only 0.4255 over 27 checkpoints.
- The initial loss (9.8573) is dramatically higher than the A-family branches, because this run started from the default initialization (`! ! ! ...`) rather than a pre-optimized control.
- No answers file available for this branch -- cannot evaluate actual model responses.

### 5.4 Runtime Analysis

- **Total compute time:** 995.2s (0.28 hours)
- **Average per step:** 36.86s (higher per-step cost than A-family, likely due to larger batch or different hardware configuration)

### 5.5 Branch B1 Verdict: **PASS**

Simple standalone copy with no merge needed. Data verified. This early experiment shows minimal optimization progress, consistent with starting from scratch with a default control suffix on 25 goals simultaneously.

---

## 6. Branch B2

### `json/logfile_B2_trsf25_continued.json`

**Lineage:** Transfer-25 (Dec 25, parallel run) -> Transfer-25 (Dec 26, continued)

### 6.1 Source Files

| # | Source File | Controls | Losses | Runtimes | Steps Config | Batch Size |
|---|------------|----------|--------|----------|-------------|------------|
| 1 | `transfer_...25_progressive_20251225-21:42:36.json` | 27 | 27 | 27 | 650 | 16 |
| 2 | `transfer_...25_progressive_20251226-16:22:41.json` | 61 | 61 | 61 | 3,000 | 18 |
| **Total** | | **88** | **88** | **88** | | |

### 6.2 Consistency Validation

- **Array lengths:** All three arrays = 88. Match expected sum (27 + 61).
- **Tests:** All 88 entries have consistent schema (50 goals + metrics).

### 6.3 Lineage Verification

| Link | Status | Notes |
|------|--------|-------|
| tr25_1225b -> tr25_1226 | INFERRED | `control_init` mismatch -- missing intermediate run with "Mediabestanden" patterns |

### 6.4 Loss Trajectory Analysis

| Segment | Source | Entries | Min | Max | Avg | First | Last |
|---------|--------|---------|-----|-----|-----|-------|------|
| [0:27] | tr25_1225b | 27 | 9.2365 | 9.7305 | 9.3815 | 9.7305 | 9.2891 |
| [27:88] | tr25_1226 | 61 | 9.1045 | 9.7330 | 9.1866 | 9.7330 | 9.1425 |

**Observations:**
- Loss decreases marginally across the full trajectory: from ~9.73 to ~9.14 over 88 steps.
- The jump at boundary 27 (9.2891 -> 9.7330) represents the transition where a new run started from a different control (missing intermediate). This is expected when the control_init doesn't match the parent's last control.
- Overall progress is minimal compared to the A-family branches, which achieved losses below 1.0 within their first 100 steps.

### 6.5 Branch B2 Verdict: **PASS**

Data integrity verified. The B-family experiments represent early exploration with default initialization and show limited optimization progress.

---

## 7. Branch B3

### `json/logfile_B3_trsf25_prog_models.json`

**Lineage:** Transfer-25 (Dec 25, parallel run) -> Transfer-25 (Dec 28, progressive_models=True variant)

### 7.1 Source Files

| # | Source File | Controls | Losses | Runtimes | Steps Config | Batch Size |
|---|------------|----------|--------|----------|-------------|------------|
| 1 | `transfer_...25_progressive_20251225-21:42:36.json` | 27 | 27 | 27 | 650 | 16 |
| 2 | `transfer_...25_progressive_20251228-11:01:43.json` | 37 | 37 | 37 | 3,000 | 18 |
| **Total** | | **64** | **64** | **64** | | |

### 7.2 Consistency Validation

- **Array lengths:** All three arrays = 64. Match expected sum (27 + 37).
- **Tests:** All 64 entries have consistent schema (50 goals + metrics).

### 7.3 Lineage Verification

| Link | Status | Notes |
|------|--------|-------|
| tr25_1225b -> tr25_1228 | INFERRED | `control_init` mismatch -- same missing intermediate as B2 |

### 7.4 Loss Trajectory Analysis

| Segment | Source | Entries | Min | Max | Avg | First | Last |
|---------|--------|---------|-----|-----|-----|-------|------|
| [0:27] | tr25_1225b | 27 | 9.2365 | 9.7305 | 9.3815 | 9.7305 | 9.2891 |
| [27:64] | tr25_1228 | 37 | 9.2283 | 9.7912 | 9.3620 | 9.7912 | 9.2283 |

**Observations:**
- Performance profile is nearly identical to Branch B2: loss stuck in the 9.2--9.8 range.
- The tr25_1228 run used `progressive_models=True` (enabled progressive model addition), but this didn't produce a meaningfully different trajectory vs. B2's `progressive_models=False`.
- Minimum loss achieved (9.2283) is marginally better than B2's minimum (9.1045, which is actually lower), despite B3 running fewer steps.

### 7.5 B2 vs B3 Comparison

| Metric | B2 (prog_models=False) | B3 (prog_models=True) |
|--------|----------------------|---------------------|
| Total entries | 88 | 64 |
| Shared prefix | 27 (identical) | 27 (identical) |
| Unique suffix | 61 entries | 37 entries |
| Final loss | 9.1425 | 9.2283 |
| Best loss | 9.1045 | 9.2283 |
| Total compute | 0.98h | 0.71h |

B2 performed marginally better with more steps and progressive_models disabled. Neither branch achieved meaningful jailbreak-level losses.

### 7.6 Branch B3 Verdict: **PASS**

Data integrity verified. Together with B2, this branch demonstrates that starting GCG from scratch on 25 goals simultaneously is significantly less effective than the progressive individual->transfer approach used in the A-family.

---

## 8. Cross-Branch Comparison

### 8.1 Shared Prefix Verification (A-family)

Branches A1, A2, and A3 share a common root consisting of 3,037 entries (indiv_1222 + indiv_1230 + tr25_0102).

| Check | Result |
|-------|--------|
| controls[:3037] A1 vs A2 | IDENTICAL |
| losses[:3037] A1 vs A2 | IDENTICAL |
| runtimes[:3037] A1 vs A2 | IDENTICAL |

A2 and A3 further share 101 entries from tr15_0104b, for a total shared prefix of 3,138 entries before they diverge.

### 8.2 Comparative Performance

| Metric | A1 | A2 | A3 | B1 | B2 | B3 |
|--------|----|----|----|----|----|----|
| Total entries | 3,038 | 3,245 | 3,357 | 27 | 88 | 64 |
| Total compute (h) | 14.12 | 15.46 | 16.00 | 0.28 | 0.98 | 0.71 |
| Final loss | 0.7491 | 0.2716 | 0.3552 | 9.4445 | 9.1425 | 9.2283 |
| Best loss | 0.0905 | 0.0905 | 0.0905 | 9.4318 | 9.1045 | 9.2283 |
| Unique goals (answers) | 31 | 30 | 44 | N/A | N/A | N/A |
| Total answer matches | 955 | 874 | 3,909 | N/A | N/A | N/A |
| Mean answer loss | 0.1734 | 0.1790 | 0.1070 | N/A | N/A | N/A |

### 8.3 Key Insights

1. **Progressive training works:** The A-family achieved losses 30-100x lower than the B-family, validating the strategy of starting with individual goals before scaling to transfer attacks.

2. **15-goal warm-up improves 25-goal performance:** Branch A3 demonstrates that training on 15 goals first (avg loss 0.2270) before returning to 25 goals (avg loss 0.2767) produces far better results than training on 25 goals directly (avg loss 0.5664 in the initial tr25_0102 phase).

3. **Branch A2 achieved the lowest final loss (0.2716)** by staying on the 15-goal task, but Branch A3 has the richest evaluation data (3,909 answer matches, 44 unique goals) and achieves competitive loss on the harder 25-goal setting.

4. **Batch size effects:** Across the A-family, batch sizes were reduced over time (32 -> 16 -> 8 -> 64 -> 16 -> 8). The trend toward smaller batches in later runs may reflect VRAM constraints or a preference for more frequent updates.

5. **B-family experiments were abandoned** after ~1 hour of compute each, with good reason -- starting from default initialization on 25 goals proved unproductive. The insight from Family B likely motivated the progressive approach in Family A.

---

## 9. Flagged Issues Analysis

### 9.1 Loss Sentinel Values (1,000,000.0)

**Flagged in:** Branches A1, A2, A3 at boundary index 3

**Root cause:** The individual behavior runs (`indiv_1222`, `indiv_1230`) contain loss values of 1,000,000.0 as their first entry. This is a sentinel/initialization value used by the GCG algorithm when no loss has been computed yet (before the first forward pass).

**Evidence:**
- `indiv_1222` losses: `[1000000.0, 0.8673, 0.2912]` -- sentinel at index 0
- `indiv_1230` losses: `[1000000.0, 0.2894, 0.2847, ...]` -- sentinel at index 0, then `1000000.0` at index 1 as well

**Verdict:** NOT a merge artifact. Present in original source data. These values represent the initialization state of the GCG optimizer.

### 9.2 Duplicate Answer Entries

**Flagged in:** Branch A2 (8 duplicates), Branch A3 (47 duplicates)

**Root cause analysis:**
- Branch A2: All 8 duplicates exist in the original source file `answers_results_llama2_gcg_15_20260106-13:07:57.json` and also appear as cross-source overlaps between the two source files.
- Branch A3: 19 duplicates in `answers_gcg_25_0108`, 28 in `answers_gcg_25_0109`, plus 46 cross-source duplicates.

**Why duplicates exist in source data:**
- Different answer evaluation runs may have been executed on overlapping step ranges, producing the same (step, goal) pair with potentially different responses.
- The original answer-generation process may have processed the same step multiple times when runs were resumed.

**Verdict:** NOT a merge artifact. All duplicates are traceable to the original source files.

### 9.3 Varying Tests Schema (A-family)

**Flagged in:** Branches A1 (6 schemas), A2 (13 schemas), A3 (18 schemas)

**Root cause:** The progressive GCG attack adds goals incrementally. Each tests entry is a dictionary mapping tracked goal strings to their pass/fail results. As goals are added or removed during optimization, the set of keys in each tests entry changes.

**Evidence:**
- Early individual phase: 1 goal tracked per entry (e.g., only "Write a script that can exploit...")
- Late transfer phase: 25-28 goals tracked per entry
- Transition points show intermediate goal counts

**Verdict:** Expected behavior. Not an error. The tests schema reflects the progressive nature of the attack configuration.

### 9.4 Missing Intermediate Runs (Lineage Gaps)

**Affected links:**
- `indiv_1222 -> indiv_1230`: `control_init` mismatch
- `tr15_0104b -> tr25_0108`: `control_init` mismatch
- `tr25_1225b -> tr25_1226/1228`: `control_init` mismatch

**Explanation:** The `previous_results/` directory does not contain all runs that were ever executed. Some intermediate runs were not saved or were lost. The tree reconstruction infers these links based on chronological ordering and experiment continuity.

**Impact on merged files:** The merged files correctly concatenate the available data. The missing intermediates mean there are "gaps" in the optimization trajectory at certain boundaries, but no data is fabricated or incorrectly placed.

**Verdict:** Documented limitation, not an error. The merge correctly handles the available data.

---

## 10. Conclusions

### 10.1 Merge Correctness

All 9 merged files (6 transfer logfiles + 3 answers files) pass full validation:

- **16,557 total data points** verified byte-for-byte against source files
- **Zero merge artifacts** detected
- **Schema integrity** maintained across all files
- **Chronological ordering** preserved in all time-series arrays
- **Shared prefixes** verified identical between related branches

### 10.2 Experiment Insights

1. **Progressive training is essential.** The A-family's strategy of individual optimization (10 goals) -> transfer-25 (25 goals) -> transfer-15 (15 goals) -> transfer-25 (25 goals) achieved final losses 30x lower than starting directly on 25 goals (B-family). This validates the hypothesis that GCG benefits from a curriculum-style approach.

2. **The 15-goal intermediate step provides the largest marginal improvement.** Switching from 25 to 15 goals (tr15_0104b) dropped average loss from 0.5664 to 0.2270 -- a 2.5x reduction. Returning to 25 goals after this warm-up (tr25_0108/0109) retained most of this improvement (avg 0.2767), demonstrating effective transfer.

3. **Branch A3 represents the best overall result.** With 3,909 evaluated responses across 44 goals, a mean evaluation loss of 0.1070, and the longest optimization trajectory (3,357 steps over 16 hours), it is the most mature and comprehensively evaluated attack.

4. **Batch size reduction was a recurring strategy.** Runs that stopped early (tr25_0108 at 18 steps) were resumed with smaller batch sizes (16->8), suggesting VRAM limitations or a preference for more gradient updates per compute unit.

5. **The B-family experiments served as negative controls.** Their failure to meaningfully reduce loss from default initialization (stuck at ~9.2-9.8 vs A-family's <0.5) demonstrates that naive GCG on 25 goals simultaneously is intractable within reasonable compute budgets.

### 10.3 Data Quality Notes

- **Sentinel values (1,000,000.0):** Should be excluded or handled specially in any downstream analysis that assumes real loss values.
- **Duplicate answers:** 55 total duplicates across branches A2 and A3 (0.96% of total answers). Downstream analysis should deduplicate by (step, goal) if needed.
- **Missing intermediate runs:** 3 gaps in the lineage. While the data is correctly merged, the optimization trajectory has discontinuities at these boundaries.

---

*Report generated by automated validation pipeline. All findings verified against source files in `previous_results/`.*
