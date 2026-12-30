# [Hardware Assessment & Execution Planner](@id Hardware-Planner)

## Overview

`SimCore.jl` provides an upfront hardware-assessment and capability-safe execution arbitrator (`hardware_planner.jl`) that inspects host CPU/GPU resources and workload characteristics before launching solver threads or worker pools:

- **Cross-Platform OS Probing:** [`LinuxProcProber`](@ref), [`WindowsHardwareProber`](@ref), [`MacOSHardwareProber`](@ref), [`FallbackHardwareProber`](@ref), and [`MockHardwareProber`](@ref) inspect live core availability, cache topology, and free host RAM via [`probe_hardware`](@ref) and [`probe_unused_capacity!`](@ref).
- **Capability & Policy Guardrails:** [`EngineCapabilities`](@ref) and [`backend_supports_workload`](@ref) guard against unsupported feature combinations, while [`ExecutionOverrides`](@ref) enforces explicit `allow_gpu` and `max_cpu_threads` caps.
- **Multi-Paradigm Thread Arbitration:** [`arbitrate_execution_plan`](@ref) computes optimal [`ExecutionPlan`](@ref) thread budgets across DES, ABM crowd, and 3D fluid solvers.

```@example sc_hw
using SimCore

hw = probe_hardware()
wl = WorkloadProfile(
    n_des_zones       = 24,
    n_submodels       = 4,
    n_abm_agents      = 5_000,
    n_fluid_3d_voxels = 64^3,
    n_replications    = 10,
)
plan = arbitrate_execution_plan(hw, wl,
    ExecutionOverrides(allow_gpu = false, max_cpu_threads = 4))
d = execution_plan_to_dict(plan, hw, wl)

println("Host physical cores: ", hw.cpu_physical_cores)
println("DES backend:   ", d["des_backend"], " (threads = ", plan.des_threads, ")")
println("ABM backend:   ", d["abm_backend"], " (threads = ", plan.abm_threads, ")")
println("Fluid backend: ", d["fluid_backend"], " (threads = ", plan.fluid_threads, ")")
```

See `examples/08_replications_and_hardware_planner.jl` for a full runnable example.
