# Shape Match Phase 10

Phase 10 adds a repeatable performance and validation layer around the existing
Phase 0-9 shape matching pipeline. It does not replace the production pipeline
and does not run automatically when the application starts.

## What Is Included

- `ShapeMatchPipelineRunner`: runs Phase 1-8 on a test case and records per-phase timing.
- `ShapeMatchSyntheticData`: creates deterministic synthetic template/input pairs.
- `ShapeMatchAccuracyEvaluator`: computes center error, angle error, TP/FP/FN/TN and summary stats.
- `ShapeMatchRegressionSuite`: runs default synthetic regression cases without stopping on the first failure.
- `ShapeMatchBenchmarkReport`: exports JSON and CSV reports.
- `ShapeMatchOptimizationOptions`: exposes low-risk runtime switches for benchmark runs.

## Running The Self Test

Configure and build as usual, then run:

```powershell
cmake --build --preset msvc-debug --target ShapeMatchPerformanceSelfTest
.\build\msvc-debug\ShapeMatchPerformanceSelfTest.exe
```

or through CTest:

```powershell
ctest --test-dir build\msvc-debug -R ShapeMatchPerformanceSelfTest --output-on-failure
```

The self-test covers synthetic reproducibility, angle error handling, no-target
evaluation, pipeline profiling, debug-off equivalence, repeated-run stability,
regression-suite smoke execution, and JSON/CSV report writing.

## Synthetic Cases

The generator supports:

- rectangle
- L shape
- cross
- ring
- triangle
- arrow
- optional no-target scenes
- deterministic noise
- blur
- brightness and contrast changes
- occlusion
- distractor candidates
- background texture

All randomness is driven by `randomSeed`, so the same options create identical
images and ground truth.

## Regression Cases

`ShapeMatchRegressionSuite::defaultSyntheticRegressionCases()` currently includes:

- `lshape_0`
- `lshape_30`
- `lshape_315`
- `arrow_90`
- `lshape_noise`
- `lshape_blur`
- `lshape_occlusion`
- `no_target`

The regression runner records failures instead of aborting the suite. This keeps
performance reports useful even when a difficult case exposes a weakness.

## Report Format

JSON reports contain:

- report id and timestamp
- build metadata
- `ShapeMatchParams`
- `ShapeMatchOptimizationOptions`
- summary metrics
- per-case accuracy
- per-case runtime profiles

CSV reports have one row per case with fixed columns:

```text
caseId, caseName, expectedHasTarget, detected, tp, fp, fn, tn,
centerErrorPx, angleErrorDeg, finalScore, totalElapsedMs,
templateBuildMs, preprocessMs, candidateGenerationMs, candidateFilterMs,
roiEdgeMs, responseMs, refineMs, finalizeMs,
rawCandidates, filteredCandidates, responseCandidates, refinedCandidates, finalCandidates
```

## Optimization Options

`ShapeMatchOptimizationOptions::enabled` defaults to `false`, so normal Phase 9
behavior is unchanged. The first implemented runtime switches are:

- `disableDebugDataForRuntime`: copies params and sets debug off during benchmark runs.
- `skipBestResponseMap`: disables Phase 6 best response map storage during benchmark runs.

The following options are exposed for future controlled work but do not currently
change the core algorithm by themselves:

- rotated-template precompute
- response-kernel precompute
- orientation-bin cache
- candidate parallelism
- buffer reuse
- aggressive angle early exit

Any option that changes algorithm internals must be guarded by equivalence tests
before it is enabled by default.

## Interpreting Accuracy

- `centerErrorPx`: Euclidean distance between predicted and ground truth center.
- `angleErrorDeg`: wrap-around aware angle error.
- Rotational symmetry is handled by `rotationalSymmetryOrder`.
- `TP`: target exists and result is detected.
- `FP`: no target exists but result is detected.
- `FN`: target exists but result is not detected.
- `TN`: no target exists and result is not detected.

Runtime summaries include mean, median, p95 and p99 values. Use p95/p99 to find
tail latency problems that average time hides.

## Adding Real Cases

Real case loading is intentionally left as a small future extension. The intended
layout is:

```text
test_data/shape_match/
  cases.json
  templates/
  images/
  masks/
```

Each case should provide template image path, input image path, optional mask,
target presence, ground truth pose, and pose tolerances.

## Known Limits

- The benchmark mechanism is a lightweight custom runner, not Google Benchmark.
- Candidate-level parallel execution is not enabled in this phase.
- Cache-oriented optimizations are exposed as options but not wired into Phase 6 internals yet.
- Synthetic cases are intended for regression coverage, not as a substitute for real production image sets.
