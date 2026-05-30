# Coarse Benchmark And Debug Guide

This document covers Phase 6 observability for the V1 shape matching coarse localization path.

## Debug Output

Debug is controlled by `CoarseDebugParams` and is disabled by default.

Enable only the outputs needed for a run:

- `saveProposalOverlay`: proposal boxes, search windows, origins, and priors.
- `saveCandidateOverlay`: local coarse candidates and scores.
- `saveEdgeDebug`: Canny edge and morphology support maps.
- `saveLocalResponseMaps`: selected local response heatmaps.
- `saveStatsText` / `saveStatsJson`: pipeline stats reports.

Default output structure:

```text
debug_coarse/
  000_input_level.png
  001_edge.png
  002_edge_support.png
  003_proposals_overlay.png
  004_candidates_overlay.png
  005_stats.json
  006_stats.txt
  response_maps/
    p0_a0p00_s1p000_score.png
    p0_a0p00_s1p000_overlay.png
```

All proposal and response-map coordinates are in the active proposal pyramid level. Debug helpers clone or create new images and do not modify the input image.

## Response Maps

Response maps are debug-only and intentionally bounded:

- `maxResponseMapProposals` limits proposal count.
- `maxResponseMapsPerProposal` limits angle-scale maps per proposal.
- `responseMapUseTopProposalsOnly` selects proposals by prior score.
- `responseMapUseTopCandidatePose` uses the best candidate angle/scale for that proposal when available.

Each response map is `CV_32F` in local `searchWindow` coordinates:

```text
globalX = searchWindow.x + localX
globalY = searchWindow.y + localY
```

Only selected local heatmaps are saved. The code does not write every angle-scale map and does not write files from the parallel scoring inner loop.

## Benchmark Runner

`benchmark_coarse` is a console executable. It uses a deterministic synthetic rectangle model and scene so it can run without UI.

Examples:

```text
benchmark_coarse --out-dir data/shape_match/reports/phase6_benchmark --repeat 3
benchmark_coarse --run-global --run-proposal --run-fallback
benchmark_coarse --out-dir data/shape_match/reports/phase6_sweep --repeat 1 --sweep --max-sweep-cases 20
```

Outputs:

- `coarse_benchmark.csv`
- `coarse_benchmark.json`
- console summary

The current runner is a minimal synthetic benchmark. External image/model loading can be added later while preserving the CSV/JSON schema.

## CSV And JSON Fields

Stable top-level record fields include:

- case and input: `caseName`, `imageName`, `modelName`, `imageWidth`, `imageHeight`
- path: `proposalEnabled`, `parallelUsed`, `fallbackUsed`, `path`, `fallbackReason`
- counts: `proposalCount`, `proposalCandidateCount`, `globalCandidateCount`, `finalCandidateCount`, `jobCount`, `usedThreads`
- scores: `bestProposalScore`, `bestGlobalScore`, `bestFinalScore`
- timing: `bboxLutBuildTimeMs`, `proposalTimeMs`, `proposalCoarseTimeMs`, `globalCoarseTimeMs`, `totalCoarsePipelineTimeMs`, `totalMatchTimeMs`
- parameters: `proposalPyramidLevel`, `cannyLow`, `cannyHigh`, `morphRadius`, bbox tolerances, `searchMarginRatio`, `fallbackScoreThreshold`
- optional ground truth: `gtX`, `gtY`, `gtAngleDeg`, `gtScale`, pose errors, `success`

JSON stores the same content under `records[]`, with nested `timing`, `counts`, `scores`, `params`, and `groundTruth` objects.

## Parameter Sweep

Sweep is disabled by default and capped by `maxSweepCases`.

Supported dimensions:

- proposal pyramid level
- Canny low/high thresholds
- morphology radius
- bbox width/height/aspect tolerance
- search margin ratio
- proposal best-score fallback threshold

Recommended tuning order:

1. Record a global-only baseline.
2. Tune pyramid level.
3. Tune Canny thresholds and morphology radius for stable proposal counts.
4. Widen bbox tolerances until recall is reliable.
5. Tune search margin for speed versus origin coverage.
6. Tune fallback score threshold so weak proposal runs fall back to global search.

## Phase 7

Use benchmark CSV/JSON to build data-driven parameter defaults. The next robustness set should include occlusion, broken edges, cluttered backgrounds, and nearby multiple targets. Track recall, fallback frequency, top-pose error, candidate counts, and total coarse pipeline time.
