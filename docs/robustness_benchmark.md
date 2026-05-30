# Robustness Benchmark

Phase 7 turns the V1 proposal coarse acceleration path into a measurable tuning target. The goal is to compare recall, fallback behavior, pose error, candidate counts, and timing across controlled synthetic scenarios before changing industrial defaults.

## Scenarios

The synthetic generator supports:

- `Clean`
- `Occlusion`
- `BrokenEdges`
- `ClutterBackground`
- `NearbyObjects`
- `RotationVariation`
- `ScaleVariation`
- optional placeholders: `LowContrast`, `Blur`, `Noise`, `Mixed`

All generated cases use fixed random seeds and store ground truth in original image coordinates.

## Generate Dataset

Console app:

```text
benchmark_robustness --generate-dataset --dataset-out robustness_dataset --cases-per-scenario 20 --seed 12345
```

Output:

```text
robustness_dataset/
  manifest.csv
  manifest.json
  images/
    clean_000.png
    occlusion_000.png
    brokenedges_000.png
    clutterbackground_000.png
    nearbyobjects_000.png
```

Manifest CSV stores one row per object. Multi-target cases repeat `caseId` with different `objectId`.

Important fields:

- `caseId`
- `imagePath`
- `scenario`
- `difficulty`
- `objectId`
- `gtX`, `gtY`, `gtAngleDeg`, `gtScale`
- `gtBboxX`, `gtBboxY`, `gtBboxW`, `gtBboxH`
- generation controls such as `randomSeed`, `occlusionRatio`, `brokenEdgeRatio`, `clutterEdgeCount`

## Run Benchmark

```text
benchmark_robustness --dataset robustness_dataset/manifest.json --benchmark-out robustness_benchmark
benchmark_robustness --dataset robustness_dataset/manifest.json --benchmark-out robustness_benchmark --sweep --max-sweep-cases 50
```

If no dataset is provided, the app generates a synthetic dataset first and then runs the benchmark.

## Outputs

```text
robustness_benchmark/
  per_case_results.csv
  scenario_summary.csv
  robustness_summary.json
  failure_cases.csv
  recommended_params.json
  robustness_report.md
```

`per_case_results.csv` records one row per preset and case, including success, fallback, pose error, proposal/job/candidate counts, timing, speedup, and active parameters.

`scenario_summary.csv` records per-scenario recall, fallback rate, median/p90/p95 errors, proposal/job/candidate counts, timing, and speedup.

`failure_cases.csv` is the first file to inspect for missed or badly localized cases.

## Metrics

- `recall`: successful cases divided by total cases.
- `fallbackRate`: cases that used global fallback divided by total cases.
- `top pose error`: position, angle, and scale error against ground truth.
- `proposalCount`: number of generated edge-component proposals.
- `jobCount`: number of proposal coarse search jobs.
- `candidateCount`: final coarse candidate count.
- `totalCoarsePipelineTimeMs`: coarse path timing from pipeline stats.
- `speedupVsGlobal`: global-only wall time divided by proposal-path wall time for the same case.

For multi-target cases, the default evaluation succeeds if any ground-truth object is matched by the top-K candidates. Set `requireAllObjectsMatched=true` when full multi-object recall is required.

## Failure Analysis

Use `failure_cases.csv` with `scenario_summary.csv`:

- High failure in `Occlusion` or `BrokenEdges`: loosen bbox tolerances, increase search margin, lower visible-ratio threshold, or rely on fallback.
- High fallback in `ClutterBackground`: tighten component filtering or reduce `maxProposalCountBeforeFallback`.
- High latency with good recall: inspect proposal/job counts and tune `morphRadius`, bbox tolerance, and search margin.
- Large angle error: verify angle sweep range and symmetric-template ambiguity.

Coordinates in all robustness metrics are original image coordinates. The current synthetic runner uses V1 coarse results that already report original-level final candidates.
