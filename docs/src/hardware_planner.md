# Hardware Assessment & Execution Planner

## Overview

`SimCore.jl` provides an upfront hardware-assessment and capability-safe execution arbitrator (`hardware_planner.jl`) that inspects host CPU/GPU resources and workload characteristics before constructing solver threads or worker pools:

- **OS Capacity Probing:** `AbstractHardwareProber` (`LinuxProcProber`, `WindowsHardwareProber`, `MacOSHardwareProber`, `FallbackHardwareProber`, `MockHardwareProber`) reads live core counts, cache topology (`detect_cpu_cache_hierarchy`), free host RAM (`probe_unused_capacity!`), and STREAM-style CPU memory bandwidth (`calibrate_cpu_roofline`) via `probe_hardware`.
  - `WindowsHardwareProber` queries `GetSystemTimes`, `GetProcessTimes`, and `Sys.*_memory()` via zero-allocation buffers.
  - `MacOSHardwareProber` queries `getloadavg` and `Sys.*_memory()`.
- **Capability & Policy Guardrails:** `EngineCapabilities` and `backend_supports_workload` / `unsupported_capabilities` prevent incompatible solver/precision combinations (e.g. unsupported arrival processes or missing shared libraries). `ExecutionOverrides` also supports explicit `allow_gpu::Bool` and `max_cpu_threads::Int` caps so license or SKU policies constrain hardware selection cleanly.
- **Thread & Memory Arbitration:** `arbitrate_execution_plan(hw, wl; overrides=ExecutionOverrides())` computes `ExecutionPlan` thread counts across coupled workloads (discrete-event worker budgets, CPU fluid threads via `select_optimal_cpu_fluid_threads`, and memory footprints via `estimate_des_ram_bytes`, `estimate_abm_memory_bytes`, `estimate_fluid_memory_bytes`).

```julia
using SimCore

hw = probe_hardware()
wl = WorkloadProfile(n_des_zones = 24, n_crowd_agents = 5_000, n_fluid_cells = 128^3)
plan = arbitrate_execution_plan(hw, wl; overrides = ExecutionOverrides(allow_gpu = false, max_cpu_threads = 8))
summary = execution_plan_to_dict(plan)
```
