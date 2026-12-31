# SimCore.jl

[![CI](https://github.com/SouKot/SimCore.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/SouKot/SimCore.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://SouKot.github.io/SimCore.jl/dev/)
[![Coverage](https://codecov.io/gh/SouKot/SimCore.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/SouKot/SimCore.jl)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPLv3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

**A lightweight, zero-allocation discrete-event simulation kernel in Julia providing virtual clocks, deterministic total-order event keys, streaming statistics, control networks, and hardware-aware execution planning.**

`SimCore.jl` provides the foundational primitives required to construct reproducible discrete-event and agent-based simulation engines—serving as the core substrate for downstream packages such as [`SimDES.jl`](https://github.com/SouKot/SimDES.jl).

---

## Why `SimCore.jl`? (vs. Hand-Rolling a Simulation Kernel)

Instead of stitching together `PriorityQueue`, ad-hoc `Float64` timestamps, manual warm-up cutoffs, and custom confidence-interval scripts, `SimCore.jl` provides a verified, zero-global-state simulation substrate out of the box:

| Capability | `SimCore.jl` | Hand-Rolled / Ad-Hoc Stack |
| :--- | :--- | :--- |
| **Event Ordering & Allocation** | Picosecond 128-bit `EventKey` + 48-byte `isbitstype` `PackedEvent` (`0` ULP tie drift) | `Float64` keys & heap-allocated event structs |
| **Thread-Safe Reproducibility** | Isolated `SimWorld` + per-zone `Xoshiro` RNGs + per-world `EventContext` | Global state or manual thread-local RNG plumbing |
| **Textbook Output Analysis** | $O(1)$ Welford + $P^2$ quantiles, Riemann time-averages, `WelchDetector`, `check_littles_law`, `batch_means_ci`, `replicate_parallel` (exact 95% Student-$t$ CIs) | Separate statistics packages + custom Riemann integrals |
| **Industrial Primitives** | `ShiftSchedule`, 7-state SEMI E10 `ZoneStateResidency`, PLC `ControlNetwork`, `Tables.jl` `SimTable`, OS `HardwarePlanner` | Build & test from scratch |

Powered by `SimCore.jl`, [`SimDES.jl`](https://github.com/SouKot/SimDES.jl) achieves **`18.9M` serial / `72.4M` 8-thread PDES events/s** (`20×–260×` faster and `8,130×–47,200×` less heap than `ConcurrentSim.jl`, `DiscreteEvents.jl`, and `SimPy`, and `2.6×` faster than `Agents.jl` on multi-cell plants via PDES).

---

## Installation

Install `SimCore` from the Julia package manager:

```julia
using Pkg
Pkg.add("SimCore")
```

Or from the Pkg REPL (press `]`):

```julia-pkg
pkg> add SimCore
```

For optional GPU/SIMD array reductions via `SimCoreGPUExt`, also install `AcceleratedKernels` and `KernelAbstractions` (alongside a backend such as `CUDA`):

```julia
Pkg.add(["AcceleratedKernels", "KernelAbstractions"])
```

---

## Quickstart

### Streaming Statistics (`StatsPipeline`)

```julia
using SimCore

# Initialize a streaming statistics pipeline with Welch warmup detection (WARMUP_AUTO)
pipeline = StatsPipeline(warmup=WARMUP_AUTO)

# Simulate arrival and departure updates in O(1) memory
for i in 1:10_000
    record_arrival!(pipeline)
    sojourn_time = rand() * 2.0
    record_departure!(pipeline, 0.0, sojourn_time)
end

summary = sim_summary(pipeline)
println("Mean sojourn time: ", round(summary.W; digits=4))
println("Estimated P95:     ", round(summary.W_quantile; digits=4))
```

### Interactive Event Stepping (`SimClock`)

```julia
using SimCore
using DataStructures: PriorityQueue, dequeue_pair!

clock = SimClock(1.0) # Real-time throttled clock (use Inf for unthrottled execution)
fel   = PriorityQueue{CancellableEvent, Float64}()

ev1 = CancellableEvent(EntityArrival(UInt64(101), 1, 0.05), 0.05)
push!(fel, ev1 => 0.05)

cev, t = dequeue_pair!(fel)
throttle!(clock, t)
println("Dispatched $(typeof(cev.inner)) at simulated time t = $t")
```

---

## Key Capabilities & Mathematical Formulations

1. **Deterministic Event Kernel**:
   - `SimClock`: Wall-clock synchronized or unthrottled (`Inf`) virtual clock with pause, speed scaling, and single-step support.
   - `EventKey` & `PackedEvent`: Picosecond-quantized total ordering `(t_ps, priority_eps, source_zone, seq)` and unboxed 48-byte `isbitstype` event payloads eliminating IEEE-754 tie drift, including port-indexed `EntityArrival` (`port_idx::UInt16`), `SetupComplete`, `TransporterArriveEvent`, `ResourceGrantedEvent`, and `RackReadyEvent`.
   - **7-State Station Residency & Shift Calendars**: Mutually exclusive `StationState` (`ZoneStateResidency`, `state_percentages`, `scheduled_utilization`, `calendar_utilization`, Roser active-period streak tracking) and zero-allocation `ShiftSchedule` / `ShiftWindow` (`evaluate_shift_at`).
   - **Per-Zone `Xoshiro` RNGs**: Isolated zone RNG streams (`enable_zone_rngs!`, `get_zone_rng`) for bit-for-bit reproducibility across serial and partitioned runs.
2. **Online Streaming Statistics (`StatsPipeline`)**:
   - **Welford's Algorithm**: Single-pass mean and variance ($M_{2,k}$) avoiding catastrophic cancellation.
   - **$P^2$ Streaming Quantiles**: Five-marker piecewise-parabolic quantile estimation ($P_{50}$, $P_{95}$, $P_{99}$) in $O(1)$ space.
   - **Welch Warmup Detection**: Moving-average truncation of initialization bias via `WelchDetector`.
   - **Output Analysis**: `check_littles_law`, `batch_means_ci`, and multi-threaded `replicate_parallel`.
3. **Control Networks, Typed Tables & Hook Plumbing**:
   - `ControlNetwork` (`LogicControlNode`, `TimeDelayNode`, `DeadbandNode`, `ActuatorBinding`), concrete-typed `SimTable` (`Tables.jl` interface, `parse_csv_table`, `table_to_csv`), modular `AbstractWorldExtension` slots on `SimWorld`, and `HookContext` / `PortDirectory`.
4. **Hardware Arbitration & GPU Acceleration (`SimCoreGPUExt`)**:
   - `HardwareProfile`, cross-platform live capacity probers (`LinuxProcProber`, `WindowsHardwareProber`, `MacOSHardwareProber`), `WorkloadProfile`, and policy-capped `arbitrate_execution_plan` (`allow_gpu`, `max_cpu_threads`) delineate sequential CPU event dispatch from parallel array reductions (`gpu_mean_var`, `gpu_histogram` via `AcceleratedKernels.jl`).

---

## Examples

Eight standalone, self-verifying scripts in [`examples/`](examples/) demonstrate every subsystem:

| Script | Topic |
| :--- | :--- |
| [`01_custom_event_loop.jl`](examples/01_custom_event_loop.jl) | Raw event dispatch loop with $O(1)$ lazy cancellation and throttling. |
| [`02_welch_warmup_detection.jl`](examples/02_welch_warmup_detection.jl) | Transient bias elimination via Welch's moving average. |
| [`03_littles_law_audit.jl`](examples/03_littles_law_audit.jl) | Riemann time-average queue length vs. $\lambda_{\text{eff}} W$. |
| [`04_gpu_acceleration_demo.jl`](examples/04_gpu_acceleration_demo.jl) | Parallel array reductions with `AcceleratedKernels.jl`. |
| [`05_shifts_and_7state_residency.jl`](examples/05_shifts_and_7state_residency.jl) | Repeating shift calendars, holiday exceptions, and SEMI E10 7-state residency. |
| [`06_control_network_interlocks.jl`](examples/06_control_network_interlocks.jl) | PLC control loop (`DeadbandNode` → `TimeDelayNode` → `LogicControlNode` → `ActuatorBinding`). |
| [`07_simtable_and_tables_interop.jl`](examples/07_simtable_and_tables_interop.jl) | CSV parsing, typed `SimTable` columns, keyed lookup, and `Tables.jl` interop. |
| [`08_replications_and_hardware_planner.jl`](examples/08_replications_and_hardware_planner.jl) | `batch_means_ci`, `replicate_parallel`, host probing, and execution arbitration. |

```bash
julia --project=. examples/01_custom_event_loop.jl
julia --project=. examples/05_shifts_and_7state_residency.jl
```

---

## Documentation & Compatibility

- **Online Documentation**: [SimCore.jl Dev Docs](https://SouKot.github.io/SimCore.jl/dev/)
- **Local Documentation Build**:
  ```bash
  julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate(); include("docs/make.jl")'
  ```
- **Julia Compatibility**: Requires **Julia ≥ 1.10**; continuously tested across Linux, Windows, and macOS via GitHub Actions.

---

## Companion 3D Desktop Studio (HERMES Studio)

`SimCore.jl` is a 100% standalone Julia package with zero GUI dependencies. If you are looking for an interactive 2D/3D visual simulation studio built on `SimCore.jl` and `SimDES.jl` (featuring accumulating conveyors, pedestrian crowd flow, live ImPlot charts, and embedded Julia scripting — 100% offline with zero telemetry), see [**HERMES Studio (Community Beta)**](https://github.com/SouKot/HERMES-Studio) and its [documentation portal](https://soukot.github.io/HERMES-Studio/).

---

## Development Status, AI Disclosure & License

`SimCore.jl` is currently in pre-`v1.0` development (`v0.4.1`). Public APIs may evolve based on community feedback; issue reports and analytical audit contributions are welcome via [GitHub Issues](https://github.com/SouKot/SimCore.jl/issues).

Portions of this codebase were developed with AI pair-programming assistance under human engineering review and formal test verification in [`test/runtests.jl`](test/runtests.jl).

Licensed under the [GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)](LICENSE).
