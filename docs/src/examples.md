# [Examples Gallery](@id Examples-Gallery)

`SimCore.jl` ships with **8 standalone, self-verifying Julia scripts** in `examples/`. Every script ends with explicit `@assert` checks and is tested in CI.

## Running Any Example

From the `SimCore.jl` repository root:

```bash
julia --project=. examples/01_custom_event_loop.jl
julia --project=. examples/05_shifts_and_7state_residency.jl
```

Or inside the Julia REPL:

```julia
using Pkg; Pkg.activate(".")
include("examples/06_control_network_interlocks.jl")
```

## Example Index

| # | Script | Concepts & APIs Demonstrated |
| :-: | :--- | :--- |
| 1 | `01_custom_event_loop.jl` | Minimal event dispatch loop, `EventKey`, `CancellableEvent`, $O(1)$ `cancel!`, and `SimClock` speed throttling. |
| 2 | `02_welch_warmup_detection.jl` | Transient initialization bias detection using `WelchDetector`, `update!`, and `warmup_complete`. |
| 3 | `03_littles_law_audit.jl` | `StatsPipeline`, `MeanCollector`, `WeightedMeanCollector`, `P2QuantileCollector`, and `check_littles_law`. |
| 4 | `04_gpu_acceleration_demo.jl` | Parallel array statistics (`gpu_mean_var`, `gpu_histogram`) via `SimCoreGPUExt` (`AcceleratedKernels.jl`). |
| 5 | `05_shifts_and_7state_residency.jl` | Cyclic `ShiftSchedule`, `ShiftWindow` breaks/exceptions, `evaluate_shift_at`, `ZoneStateResidency`, `state_percentages`, `scheduled_utilization` vs. `calendar_utilization`. |
| 6 | `06_control_network_interlocks.jl` | Event-driven PLC DAG (`DeadbandNode`, `LogicControlNode`, `TimeDelayNode`, `ActuatorBinding`), exact FEL wakeup via `next_pending_delay_time`, and `FluidCommand` emission. |
| 7 | `07_simtable_and_tables_interop.jl` | `parse_csv_table`, `SimTable` primary-key `get_row_by_key`, `find_rows`, `get_next_scheduled_row`, `Tables.columns` interop, and `table_to_csv`. |
| 8 | `08_replications_and_hardware_planner.jl` | `batch_means_ci`, sequential `replicate` vs. multi-threaded `replicate_parallel` bit-exact parity, `probe_hardware`, and policy-capped `arbitrate_execution_plan`. |
