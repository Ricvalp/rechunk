# Bounded teacher screen on the local pilot

The screen uses all ten prespecified validation proposals from each of the three tasks in the local pilot at pipeline seed 17. The three tasks have separate models, frozen proposal policies and support indices. The first seven configurations test the baseline, a small CEM solver, smaller/larger native edit balls, B=2, and follow-through of zero or four ticks. All use H=16, K=4, L=2. Every variant uses the same ten complete history-and-chunk pairs as the baseline for its task. All ten physical outcomes remain in the denominator, including rejected corrections. Every paired branch completed. Changing B or follow-through changes the measurement time and objective. [Initial stage report, charts and videos](../artifacts/development_diagnostics/local_pilot-e7f3147b1e03/teacher-screen-1111c9b8b8f7/index.html) · [Frozen initial configurations and resource caps](../artifacts/development_diagnostics/local_pilot-e7f3147b1e03/teacher-screen-1111c9b8b8f7/plan.json)

The original CEM comparison uses four rounds, ten candidates per round and two elites. The implementation placed the expert and incumbent in separate slots even when they were identical. On all 20 toy cases the two identical commands occupied both elite slots on round one, shrinking the exploration standard deviation to its 1e−5 floor. The same collapse occurred on two of ten Push-T cases. Accepted counts were zero for both toys. Inspection of the per-round samples explained why the configured small population could make many nearly zero edits. Those attempted corrections and every rejection are retained. [Case traces and metrics](../artifacts/development_diagnostics/local_pilot-e7f3147b1e03/teacher-screen-1111c9b8b8f7/summary.json)

The eighth configuration is a paired debugging comparison on the same development data after diagnosing the duplicate-seed failure. The corrected solver reserves a second slot only for a distinct incumbent. When all elite costs tie, it returns the exploration variance to the initial configured scale. It also restores the initial variance for individual coordinates that collapsed to at most one millionth of the starting standard deviation. The physical feasible set and filtering thresholds stay common. The eighth condition uses the same population, iteration count, initial distribution and seeds as CEM v1. It adds no independent evaluation episodes. [Eighth configuration and paired execution gallery](../artifacts/development_diagnostics/local_pilot-e7f3147b1e03/teacher-screen-c54be2ef9677/index.html) · [Versioned plan](../artifacts/development_diagnostics/local_pilot-e7f3147b1e03/teacher-screen-c54be2ef9677/plan.json)

| Task | Solver | Accepted / ten | Paired branches with positive physical ΔG / ten | Mean physical ΔG |
|---|---|---:|---:|---:|
| Push-T | Adam | 4 | 9 | 0.001823 |
| Push-T | CEM v1 | 3 | 7 | 0.001000 |
| Push-T | CEM v2 | 4 | 9 | 0.001070 |
| Single route | Adam | 5 | 9 | 0.004938 |
| Single route | CEM v1 | 0 | 10 | 0.00000262 |
| Single route | CEM v2 | 6 | 9 | 0.003968 |
| Two routes | Adam | 5 | 9 | 0.004457 |
| Two routes | CEM v1 | 0 | 10 | 0.00000211 |
| Two routes | CEM v2 | 4 | 8 | 0.002811 |

Positive physical ΔG uses a strict sign test and includes tiny changes. For the unchanged pilot teacher, every Push-T accepted case improved under real execution, as did five of six rejected cases. The exact toy minimum-G solver found a physically feasible command sequence meeting both residual tolerances for every compared toy case. The largest difference between its independently computed lower and upper bounds across the first 140 toy case/configuration entries was 1.7e−7. These residual witnesses concern demonstrated reachability under the action/edit balls and native geometry. They do not establish support, model accuracy or successful student learning. The default teacher remained the basis for the reported student training.

Both CEM versions cost 252 forward native model transitions per optimization. Adam used 138 forward and 120 backward transitions. Median central solver times on Push-T were approximately 2.45 ms (CEM v1), 2.56 ms (CEM v2) and 24.6 ms (Adam). These sequential CPU measurements include different batching and parent-pilot host contention. The initial screen adds 19,616 native simulator commands beyond parent audit reuse, and the eighth configuration adds 3,296. No new training transitions, labels for student consumption, or world-model/policy fits were produced. [Complete first screen records](../artifacts/development_diagnostics/local_pilot-e7f3147b1e03/teacher-screen-1111c9b8b8f7/summary.json) · [Complete eighth configuration records](../artifacts/development_diagnostics/local_pilot-e7f3147b1e03/teacher-screen-c54be2ef9677/summary.json)

## Reproduce both panels

Start with a completed local pilot DAG through the policy proposals and baseline audit. Each screen checks hashes of the explicitly selected parent products. The first invocation writes the cap-checked plan before any physical branch. The second screen counts the seven earlier configurations toward the eight-configuration cap.

```bash
plan=artifacts/manifests/local_pilot-e7f3147b1e03/plan.json
for screen in configs/experiments/teacher_screen.yaml configs/experiments/teacher_screen_cem_v2.yaml
do
  uv run python -m rechunk.evaluation.teacher_screen plan --plan "$plan" --config "$screen"
  uv run python -m rechunk.evaluation.teacher_screen run --plan "$plan" --config "$screen"
done
```

The `report` command takes the same arguments and rebuilds charts, videos, case links, and the static HTML from completed shards. The first recipe explicitly replays the legacy CEM behavior. Other teacher entry points use the corrected solver by default. The version-two config records the exact historical screen directory used here. When targeting a different parent DAG, set its `earlier_screen` to the shard generated by that parent.
