# Industrial Default Parameter Selection

Phase 7 recommends parameters from batch robustness metrics. It does not blindly change core defaults.

## Selection Principle

Priority:

1. Recall first.
2. Keep fallback enabled.
3. Avoid large pose-error tails.
4. Reduce total coarse time only after recall is acceptable.
5. Keep proposal/job/candidate counts bounded.

Hard constraints used by `IndustrialDefaultSelector`:

- `overallRecall >= minRequiredRecall`
- key scenario recall >= `minScenarioRecall`
- `p95PositionError <= maxP95PositionError`
- `fallbackRate <= maxAllowedFallbackRate`
- `meanProposalCount <= maxMeanProposalCount`
- `meanJobCount <= maxMeanJobCount`

If no preset satisfies these constraints, the selector chooses the highest-recall preset and writes a warning in `recommended_params.json`.

## Objective

The objective score is:

```text
1000 * recall
- 100 * fallbackRate
- 10 * medianPositionError
- 5 * p95PositionError
- 0.1 * medianTotalCoarseTimeMs
+ 50 * meanSpeedupVsGlobal
```

This objective is used only after checking hard constraints.

## Current Recommendation Source

The current recommendation is produced by:

```text
benchmark_robustness --sweep --max-sweep-cases N
```

The generated `recommended_params.json` records the selected preset, constraints, metrics, parameters, and any warning.

## Tunable Parameters

- `proposalPyramidLevel`: controls proposal image level. Higher levels are faster but may lose fine edges.
- `cannyLow` / `cannyHigh`: control edge density. Too low creates clutter; too high loses weak edges.
- `morphRadius`: connects broken edges. Too high can merge nearby objects.
- `bboxLogWidthTolerance`, `bboxLogHeightTolerance`, `aspectLogTolerance`: proposal bbox recall gates. Prefer loose values until recall is stable.
- `searchMarginRatio`: expands local origin search. Too low misses shifted origins; too high increases job cost.
- `proposalBestScoreFallbackThreshold`: controls fallback to global coarse search. Keep fallback enabled.

## Recommended Baseline Policy

For early industrial trials:

- Keep `useComponentProposal` and `useProposalCoarseSearch` behind explicit switches.
- Keep `fallbackToGlobalCoarse=true`.
- Use `recommended_params.json` as a product preset, not as universal global defaults.
- Re-run robustness benchmark for each camera, lens, illumination, material, and product family.

## Limitations

Synthetic robustness data does not replace real industrial images. It is useful for repeatable regression and first-pass tuning, but final defaults need real images with real edge breaks, reflections, texture, blur, and production tolerances.

Future work should add per-product presets and real dataset manifests beside the synthetic generator.
