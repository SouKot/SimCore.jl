# SimCore.jl

*Foundational discrete-event simulation engine, deterministic 128-bit event ordering, streaming statistics, control networks, and hardware execution planning in Julia.*

[![CI](https://github.com/SouKot/SimCore.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/SouKot/SimCore.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/SouKot/SimCore.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/SouKot/SimCore.jl)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

---

## Overview

`SimCore.jl` provides the core event scheduling, deterministic clock synchronization, online statistical accumulators, control logic networks, tabular schedules, and output analysis primitives for scientific simulation. It serves as the independent foundational kernel for [`SimDES.jl`](https://github.com/SouKot/SimDES.jl) and coupled multi-physics / agent-based systems.

### Scope & Design Boundaries

- **Deterministic Event Scheduling:** 24-byte `EventKey` total-order priority keys in integer picoseconds (`10^-12 s`), zero-allocation `PackedEvent` records, $O(1)$ lazy cancellation, per-zone `Xoshiro` RNG streams, and `SimClock` wall-clock throttling.
- **Hook Execution Plumbing & Port Topology:** Thread-safe task-local `HookContext` (`with_hook_context`, `current_ctx`), unboxed `EntityHandle` addressing, and `PortDirectory` wiring.
- **Control Networks & Tabular Data:** Event-driven `ControlNetwork` DAG (`LogicControlNode`, `TimeDelayNode`, `DeadbandNode`, `ActuatorBinding`, `FluidCommand`) and typed `SimTable` CSV/JSON schedule stores.
- **Streaming Mathematical Accumulators:** Single-pass Welford online variance, Rajan running extrema, and Jain-Chlamtac $P^2$ streaming quantiles.
- **Warmup Detection & Exact Inference:** Automated initialization bias detection via Welch moving-average smoothing (Welch 1983), composable `StatsPipeline` with Little's Law verification, and exact Student-$t$ confidence intervals.
- **Hardware Assessment & Acceleration Boundaries:** `HardwareProfile`, `WorkloadProfile`, and `arbitrate_execution_plan` for CPU/GPU coordination. Discrete event loops execute strictly on CPU threads; post-simulation batch reductions and histograms are parallelized via `SimCoreGPUExt` (`KernelAbstractions.jl` / `AcceleratedKernels.jl`).

---

## Installation

```julia
using Pkg
Pkg.add("SimCore")
```

---

## Development Status (`v0.3.0`)

> **Notice:** `SimCore.jl` is at version `v0.3.0`. While all mathematical accumulators, deterministic ordering invariants, and test suites pass verification, APIs may refine prior to `v1.0.0`. Numerical bugs, edge cases, or documentation inaccuracies can be reported on [GitHub Issues](https://github.com/SouKot/SimCore.jl/issues).

---

## AI Collaboration Disclosure

This codebase was developed with the assistance of **Google DeepMind Antigravity**, an agentic AI pair programmer. All mathematical formulations, statistical invariants (Welford recurrence, $P^2$ quantile parabolic interpolation, exact Student-$t$ quantiles, Welch windowing), and test suites have been verified through empirical unit tests and analytical queueing theory benchmarks.

---

## Runnable Verification Examples

`SimCore.jl` provides 4 standalone examples in its `examples/` directory:

| Script | Algorithmic Focus |
| :--- | :--- |
| `01_custom_event_loop.jl` | Minimal raw event dispatch loop with $O(1)$ lazy cancellation and speed throttling. |
| `02_welch_warmup_detection.jl` | Numerical transient bias elimination via Welch's moving average. |
| `03_littles_law_audit.jl` | Riemann time-average queue length vs $\lambda_{\text{eff}} W$ verified to 0.00% discrepancy. |
| `04_gpu_acceleration_demo.jl` | Parallel array statistics reduction via `AcceleratedKernels.jl`. |

### Running from the Terminal
```bash
julia --project=. examples/01_custom_event_loop.jl
```

### Running from the Julia REPL
```julia
using Pkg; Pkg.activate(".")
include("examples/01_custom_event_loop.jl")
include("examples/03_littles_law_audit.jl")
```

---

## Environment & Local Documentation Build

* **Operating System**: **Ubuntu 26.04.1 LTS** (`x86_64`)
* **Julia Compatibility**: Julia 1.10+ and Julia 1.13 (`909/909` tests passing, 100%, including `Aqua` quality checks and `SimCoreGPUExt`)
* **CI/CD Status**: Automated GitHub Actions documentation builds are configured for manual `workflow_dispatch`.
* **Building Documentation Locally**:
  ```bash
  julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate(); include("docs/make.jl")'
  ```

---

## Manual Contents

```@contents
Pages = [
    "architecture.md",
    "warmup.md",
    "pipeline.md",
    "analysis.md",
    "control_and_tables.md",
    "hardware_planner.md",
    "gpu.md",
    "api.md",
]
Depth = 2
```
