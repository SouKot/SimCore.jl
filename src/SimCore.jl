"""
    SimCore

Shared foundation for the Hermes simulation platform.

Provides:
- Abstract event hierarchy and cancellable event wrapper
- `SimClock` — adjustable-speed simulation clock
- ECS component structs (`CrowdAgent`, `FluidParticle`, `DESAgent`, etc.)
- `SimWorld` — global simulation state container
- `SimStats` — legacy statistics accumulator (retained for backward compat)
- `WelchDetector` — online steady-state detector (Welch 1983)
- `AbstractCollector` + 5 concrete collectors (Sprint 4I)
- `StatsPipeline` — composable, warmup-aware statistics pipeline (Sprint 4I)
- `WarmupPolicy` — pluggable warmup strategies (Sprint 4I)
- Output analysis: `check_littles_law`, `batch_means_ci`, `replicate` (Sprint 4I)
- `SimEntity` ID management
"""
module SimCore

using DataStructures: PriorityQueue, enqueue!, dequeue!, dequeue_pair!, peek, isempty
using Random: AbstractRNG, Xoshiro
using StaticArrays: SVector
import StatsAPI: fit!
import Tables

# Mark API symbols `public` on Julia >= 1.11 without needing a Compat dep on 1.10
macro _public(exs...)
    syms = length(exs) == 1 && exs[1] isa Expr && exs[1].head === :tuple ? exs[1].args : collect(exs)
    @static if VERSION >= v"1.11.0-DEV.469"
        return esc(Expr(:public, syms...))
    else
        return nothing
    end
end

# ── Source files (order matters: dependencies first) ─────────────────────────
include("events.jl")
include("time_key.jl")
include("clock.jl")
include("components.jl")
include("hybrid_sync.jl")
include("warmup.jl")     # WelchDetector — must precede pipeline.jl
include("collectors.jl") # AbstractCollector + 5 collectors — must precede pipeline.jl
include("pipeline.jl")   # StatsPipeline, WarmupPolicy — uses warmup + collectors
include("student_t.jl")  # Exact Student-t quantile — must precede analysis.jl
include("analysis.jl")   # check_littles_law, batch_means_ci, replicate — uses pipeline
include("stats.jl")      # SimStats (legacy) — must be defined before SimWorld
include("control_network.jl") # HookOpCode, ControlNetwork, FluidCommand — before SimWorld
include("tables/sim_table.jl") # SimTable — Wave 3: must precede world.jl (SimWorld.tables)
include("world.jl")
include("hook_context.jl")
include("hardware_planner.jl")

# ── Public API exports ────────────────────────────────────────────────────────

# Events
export SimEvent, EventContext
export EntityArrival, ProcessComplete, SetupComplete, ResourceFailure, ScheduledChange,
       TransferOut, NullEvent, CustomUserEvent,
       LoadingStart, LoadingComplete, UnloadingStart, UnloadingComplete,
       ResourceGrantedEvent, RackReadyEvent, TransporterArriveEvent
export CancellableEvent, cancel!, consume_cancelled!, next_event_id!, is_cancelled
export PackedEvent, pack_event, unpack_event, release_packed_event!,
       intern_event_symbol, event_symbol
export PICOSECONDS_PER_SEC, SEC_PER_PICOSECOND, to_picoseconds, from_picoseconds,
       EventKey, default_event_priority_eps, default_event_zone
export enable_zone_rngs!, disable_zone_rngs!, get_zone_rng, next_zone_event_seq!

@_public EventKindTag, EV_NULL, EV_ENTITY_ARRIVAL, EV_PROCESS_COMPLETE, EV_TRANSFER_OUT,
        EV_RESOURCE_FAILURE, EV_SCHEDULED_CHANGE, EV_LOADING_START, EV_LOADING_COMPLETE,
        EV_UNLOADING_START, EV_UNLOADING_COMPLETE, EV_CUSTOM_USER, EV_EXTERNAL_EXT,
        EV_SETUP_COMPLETE, EV_TRANSPORTER_ARRIVE, EV_RESOURCE_GRANTED, EV_RACK_READY

# Clock
export SimClock, throttle!, pause!, unpause!, set_speed!, step_once!, reset!,
       is_paused, sim_time

# Components & Extensions (domain-specific types marked `public` to keep kernel namespace clean)
export DESAgent, AbstractWorldExtension,
       set_extension!, get_extension, get_extension!, has_extension, delete_extension!
@_public CrowdAgent, FluidParticle, CrowdObstacle, width, height, center

# Hybrid sync (Task 24 scaffolding; fluid-specific sync marked `public`)
export HybridSyncConfig, ServiceZone, HybridSyncBuffers, HybridSyncState,
    AbstractSyncTransport, LocalSyncTransport,
    validate_sync_config, reset_sync_buffers!, reset_sync_state!, sync_step!, mark_departure!
@_public FluidSyncConfig, validate_fluid_sync_config, FluidSyncBuffers, reset_fluid_sync_buffers!

# World & Kernel Hook Context
export SimWorld, ZoneState, DirectEntityTable, new_entity_id!,
       add_des_agent!, remove_des_agent!,
       remove_entity!, get_des_agent,
       add_zone!, get_zone, get_zone_or_nothing, entity_count,
       get_zone_stats_fast, get_system_zone_stats_fast, record_first_entry_time!,
       EntityHandle, INVALID_HANDLE, EntityKinematics, kinematics_distance, kinematics_progress,
       PortDescriptor, PortWireLink, PortDirectory, UserTelemetryStore,
       get_entity_attributes, get_entity_attribute, set_entity_attribute!,
       get_zone_attributes, get_zone_attribute, set_zone_attribute!,
       get_entity_visuals, set_entity_visual!, EntityStateView, get_entity_state,
       HookOpCode, HookCommand, PortCandidate, HookContext, current_ctx, with_hook_context,
       register_entity_handle!, register_port!, register_port_wire!,
       SimTable, SimTableRow, nrows, ncols, rebuild_key_index!,
       get_table, get_row, get_row_by_key, get_col, get_cell, set_cell!, add_row!,
       to_matrix, find_rows, find_first, get_next_scheduled_row,
       parse_csv_table, table_to_csv,
       ResourcePool, ShiftWindow, ShiftSchedule, evaluate_shift_at

@_public add_crowd_agent!, remove_crowd_agent!, add_fluid_particle!, add_obstacle!,
        get_crowd_agent, update_crowd_agent!,
        OP_SET_FLOW_OVERRIDE, OP_TRIGGER_BOUNDARY_EVENT, OP_SET_AGENT_FLAG, OP_SET_AGENT_TRAIT, OP_SIGNAL_PULSE,
        VerificationInvariantRecord, VerificationMilestoneRecord

# Legacy stats (SimStats — retained for backward compatibility)
export SimStats, record_arrival!, record_departure!, record_queue_length!,
       record_utilization!, record_uptime!, record_blocked!, reset_stats!, sim_summary,
       mean_queue_length, mean_wait_time, mean_sojourn_time,
       utilization, blocking_probability,
       StationState, STATE_OFF_SHIFT, STATE_FAILED, STATE_PAUSED, STATE_BLOCKED,
       STATE_SETUP, STATE_WORKING, STATE_WAITING_RESOURCE, STATE_STARVED,
       InterruptionPolicy, INTERRUPT_FINISH_CURRENT, INTERRUPT_PREEMPT_RESUME,
       INTERRUPT_PREEMPT_RESTART, INTERRUPT_PREEMPT_SCRAP,
       ZoneStateResidency, reset_residency!, record_residency!,
       state_percentages, scheduled_utilization, calendar_utilization

# ── Sprint 4I: Warmup ─────────────────────────────────────────────────────────
export WelchDetector, update!, welch_update!, warmup_complete
export WarmupMode, WARMUP_AUTO, WARMUP_NONE, WARMUP_FIXED, WARMUP_IMMEDIATE
export WarmupPolicy, tick_warmup!

# ── Sprint 4I: Collectors ─────────────────────────────────────────────────────
export AbstractCollector
export MeanCollector, WeightedMeanCollector, P2QuantileCollector
export ExtremaCollector, CounterCollector
export fit!, value, collector_value, reset!

# ── Sprint 4I: Pipeline ───────────────────────────────────────────────────────
export StatsPipeline, add_collector!, reset!, reset_delta!
export record_idle!, record_downtime!   # new — not in legacy SimStats

# ── Sprint 4I: Analysis ───────────────────────────────────────────────────────
export check_littles_law, batch_means_ci, replicate, replicate_parallel
# Accelerated extension (SimCoreGPUExt) — available when AcceleratedKernels +
# KernelAbstractions are loaded.  Works on CPU threads AND all GPU backends.
export gpu_mean_var, gpu_histogram

# ── Phase 4, 3A & 3B: Hardware Assessment & Multi-Paradigm Resource Arbitrator ──
@_public CAP_ZONE_HOOKS, CAP_HYBRID_ABM_SYNC, CAP_FAILURES, CAP_FORK_JOIN,
        CAP_NON_FIFO, CAP_DYNAMIC_ROUTING, CAP_CUSTOM_PROCESS,
        CAP_INDEXING_CONVEYOR, CAP_UNSUPPORTED_ARRIVAL, CAP_ERS_RUNTIME_UNAVAILABLE,
        apply_core_hysteresis,
        estimate_fluid_memory_bytes, estimate_abm_memory_bytes,
        estimate_des_ram_bytes, estimate_host_ram_bytes,
        estimate_fluid_step_cost_us, select_optimal_cpu_fluid_threads
export AbstractHardwareProber, OSCapacitySample,
       LinuxProcProber, WindowsHardwareProber, MacOSHardwareProber,
       FallbackHardwareProber, MockHardwareProber,
       default_hardware_prober, probe_unused_capacity!, probe_unused_cpu_cores,
       HardwareProfile, update_hardware_profile,
       detect_physical_cores, detect_cpu_cache_hierarchy,
       calibrate_cpu_roofline, probe_hardware,
       EngineCapabilities, engine_capabilities, backend_supports_workload, unsupported_capabilities,
       WorkloadProfile, update_workload_profile,
       ExecutionOverrides, ExecutionPlan,
       arbitrate_execution_plan, execution_plan_to_dict

# ── Sub-Phase 4C: Composable Control Network & Fluid Command Queue ───────────
export AbstractControlNode, ControlInputState, LogicControlNode, TimeDelayNode, DeadbandNode,
       ActuatorBinding, FluidCommand, ControlNetwork,
       rebuild_control_topology!, add_control_node!, add_actuator_binding!,
       set_control_input!, evaluate_control_network!, next_pending_delay_time,
       actuator_action_to_opcode

# ── Accelerated-extension stubs (methods added by SimCoreGPUExt) ───────────────
"""
    gpu_mean_var(arr::AbstractArray{Float64}) → (mean::Float64, variance::Float64)

Compute the mean and unbiased sample variance of an array in a single parallel pass.

This function is a stub in `SimCore`. The implementation is added by `SimCoreGPUExt`
when `AcceleratedKernels` and `KernelAbstractions` are loaded.  It then works on:
- Plain `Array{Float64}` via KA CPU backend (multithreaded)
- `CuArray{Float64}` via AK CUDA backend
- `ROCArray{Float64}` via AK ROCm backend
- `MtlArray{Float64}` via AK Metal backend

Throws `MethodError` if the extension is not loaded (i.e., AcceleratedKernels not
in the active environment).  Check `SimCore._accel_available()` before calling.
"""
function gpu_mean_var end

"""
    gpu_histogram(samples::AbstractArray{Float64}, nbins::Int;
                  lo::Float64=0.0, hi::Union{Nothing,Float64}=nothing)
    → (edges::Vector{Float64}, counts::Vector{Int32})

Compute a histogram of `samples` using one `AK.mapreduce` per bin.

This function is a stub in `SimCore`. The implementation is added by `SimCoreGPUExt`
when `AcceleratedKernels` and `KernelAbstractions` are loaded.
"""
function gpu_histogram end

end

