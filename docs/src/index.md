# SimCore.jl

*Foundational discrete-event simulation kernel, deterministic 128-bit event ordering, streaming statistics, PLC control networks, shift calendars, and hardware execution planning in pure Julia.*

[![CI](https://github.com/SouKot/SimCore.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/SouKot/SimCore.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/SouKot/SimCore.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/SouKot/SimCore.jl)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

---

## When to Use `SimCore.jl` vs. `SimDES.jl`

- Use **`SimCore.jl`** when you are building a **custom discrete-event, agent-based, or hybrid simulator** and want battle-tested kernel primitives (`SimWorld`, deterministic picosecond `EventKey`, `PackedEvent`, `SimClock`, `ShiftSchedule`, `ZoneStateResidency`, `ControlNetwork`, `SimTable`, `StatsPipeline`, `WelchDetector`, `batch_means_ci`, `replicate_parallel`, and `HardwarePlanner`).
- Use **[`SimDES.jl`](https://SouKot.github.io/SimDES.jl/)** on top of `SimCore.jl` when you want ready-to-run queueing networks, accumulating ZPA conveyors, combiners/separators/diverters, 3D storage racks, AGVs/forklifts, multi-threaded PDES, and Makie visualization recipes.
- Use **[HERMES Studio](https://soukot.github.io/HERMES-Studio/)** if you want a standalone desktop 2D/3D visual authoring environment built on these packages.

---

## Why `SimCore.jl`? (vs. Hand-Rolling a Simulation Kernel)

Most simulation authors end up re-implementing fragile clocks, tie-breaking queues, warm-up cutoffs, confidence intervals, and CSV schedule parsers from scratch. `SimCore.jl` packages those battle-tested primitives into a single zero-allocation, thread-safe kernel:

| Need | `SimCore.jl` | DIY (`PriorityQueue` + `OnlineStats` + Custom Code) |
| :--- | :--- | :--- |
| **Deterministic Tie-Breaking** | 128-bit picosecond `EventKey` + 48-byte `isbitstype` `PackedEvent` (`0` float drift) | `Float64` timestamps subject to `0.1 + 0.2 != 0.3` ULP drift & heap-boxed event structs |
| **Parallel Reproducibility** | Per-zone isolated `Xoshiro` RNGs + per-world `EventContext` (zero global state) | Shared RNG coupling across zones / manual thread-local isolation |
| **O(1) Streaming Output Analysis** | `StatsPipeline` (Welford + $P^2$ quantiles + Riemann time-weighted averages + `WelchDetector` + `check_littles_law` + `batch_means_ci` + `replicate_parallel` Student-$t$ CIs) | Stitch together 4+ separate libraries & hand-write time-weighted integrals |
| **Industrial Kernel Primitives** | Built-in `ShiftSchedule`, 7-state SEMI E10 `ZoneStateResidency`, `ControlNetwork` (PLC deadbands/delays/gates), typed `Tables.jl` `SimTable`, & `HardwarePlanner` | Build and test every subsystem from scratch |

For full head-to-head discrete-event benchmarks (`20×–260×` faster than `ConcurrentSim.jl`, `DiscreteEvents.jl`, and `SimPy`, and `2.6×` faster than `Agents.jl` on multi-cell plants via PDES), see the [`SimDES.jl` Benchmarks & Ecosystem Comparison](https://SouKot.github.io/SimDES.jl/dev/benchmarks_and_comparison/).

---

## Installation

```julia
using Pkg
Pkg.add("SimCore")
```

---

## 20-Line Quickstart

```@example index_qs
using SimCore, Random

rng = Xoshiro(42)
p = StatsPipeline(warmup = WARMUP_FIXED, warmup_n = 200)

# Feed synthetic M/M/1-style observations into the O(1)-memory streaming pipeline
for i in 1:1_200
    w_q = -log(rand(rng)) * 1.5
    s_t = -log(rand(rng)) * 1.0
    record_arrival!(p)
    record_queue_length!(p, 2, 1.0)
    record_departure!(p, w_q, w_q + s_t)
end

sm = sim_summary(p)
ok, err = check_littles_law(sm; tol = 0.25)
println("Departures = ", sm.total_departures,
        " | Mean W = ", round(sm.W; digits = 3),
        " | P95 W = ", round(sm.W_quantile; digits = 3),
        " | Little's Law err = ", round(100 * err; digits = 1), "%")
```

---

## "How Do I…?" Method-to-Example Lookup

| Goal | Primary APIs | Guide | Standalone Script |
| :--- | :--- | :--- | :--- |
| Build a deterministic event loop with cancellation | `SimWorld`, `EventKey`, `PackedEvent`, `cancel!`, `SimClock` | [Quickstart](@ref Quickstart) · [Architecture](@ref Architecture) | `examples/01_custom_event_loop.jl` |
| Attach custom domain state to `SimWorld` | `AbstractWorldExtension`, `set_extension!`, `get_extension!` | [Architecture](@ref Architecture) | — |
| Model repeating shifts, breaks & maintenance | `ShiftSchedule`, `ShiftWindow`, `evaluate_shift_at` | [Manufacturing & Shifts](@ref Manufacturing-and-Shifts) | `examples/05_shifts_and_7state_residency.jl` |
| Track 7-state SEMI E10 station utilization | `ZoneStateResidency`, `record_residency!`, `state_percentages`, `scheduled_utilization` | [Manufacturing & Shifts](@ref Manufacturing-and-Shifts) | `examples/05_shifts_and_7state_residency.jl` |
| Wire PLC interlocks (hysteresis, gates, delays) | `ControlNetwork`, `DeadbandNode`, `LogicControlNode`, `TimeDelayNode`, `ActuatorBinding` | [Control & Tables](@ref Control-and-Tables) | `examples/06_control_network_interlocks.jl` |
| Parse CSV schedules & query with `Tables.jl` | `SimTable`, `parse_csv_table`, `get_row_by_key`, `find_rows`, `get_next_scheduled_row` | [Control & Tables](@ref Control-and-Tables) | `examples/07_simtable_and_tables_interop.jl` |
| Remove initialization bias automatically | `WelchDetector`, `WarmupPolicy`, `WARMUP_AUTO`, `WARMUP_FIXED` | [Warmup Detection](@ref Warmup-Detection) | `examples/02_welch_warmup_detection.jl` |
| Compute O(1) mean, variance, P50/P95/P99 & Little's Law | `StatsPipeline`, `MeanCollector`, `P2QuantileCollector`, `check_littles_law` | [Statistics Pipeline](@ref Statistics-Pipeline) | `examples/03_littles_law_audit.jl` |
| Compute 95% Student-$t$ CIs (single run or parallel) | `batch_means_ci`, `replicate`, `replicate_parallel` | [Output Analysis](@ref Output-Analysis) | `examples/08_replications_and_hardware_planner.jl` |
| Probe host cores/RAM and arbitrate CPU/GPU threads | `probe_hardware`, `WorkloadProfile`, `ExecutionOverrides`, `arbitrate_execution_plan` | [Hardware Planner](@ref Hardware-Planner) | `examples/08_replications_and_hardware_planner.jl` |
| Run parallel array reductions on CPU/GPU | `gpu_mean_var`, `gpu_histogram` (`SimCoreGPUExt`) | [GPU Acceleration](@ref GPU-Acceleration) | `examples/04_gpu_acceleration_demo.jl` |

---

## Manual Contents

```@contents
Pages = [
    "quickstart.md",
    "architecture.md",
    "manufacturing_primitives.md",
    "control_and_tables.md",
    "warmup.md",
    "pipeline.md",
    "analysis.md",
    "hardware_planner.md",
    "gpu.md",
    "examples.md",
    "api.md",
]
Depth = 2
```
