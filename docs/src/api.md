# API Reference

Every exported symbol in `SimCore.jl` is grouped below by subsystem.

```@docs
SimCore
```

## SimClock & Simulation Time

```@docs
SimClock
pause!
unpause!
set_speed!
step_once!
throttle!
reset!
is_paused
sim_time
```

---

## Events, Total Ordering & Per-Zone RNGs

```@docs
SimEvent
EventContext
EntityArrival
ProcessComplete
SetupComplete
ResourceFailure
ScheduledChange
TransferOut
NullEvent
CustomUserEvent
LoadingStart
LoadingComplete
UnloadingStart
UnloadingComplete
ResourceGrantedEvent
RackReadyEvent
TransporterArriveEvent
CancellableEvent
cancel!
consume_cancelled!
next_event_id!
is_cancelled
PackedEvent
pack_event
unpack_event
release_packed_event!
intern_event_symbol
event_symbol
PICOSECONDS_PER_SEC
SEC_PER_PICOSECOND
EventKey
to_picoseconds
from_picoseconds
default_event_priority_eps
default_event_zone
enable_zone_rngs!
disable_zone_rngs!
get_zone_rng
next_zone_event_seq!
```

---

## World, Zones, Kinematics & Extensions

```@docs
SimWorld
ZoneState
DESAgent
DirectEntityTable
EntityHandle
INVALID_HANDLE
EntityKinematics
kinematics_distance
kinematics_progress
EntityStateView
UserTelemetryStore
AbstractWorldExtension
set_extension!
get_extension
get_extension!
has_extension
delete_extension!
new_entity_id!
add_des_agent!
remove_des_agent!
remove_entity!
get_des_agent
add_zone!
get_zone
get_zone_or_nothing
entity_count
get_zone_stats_fast
get_system_zone_stats_fast
record_first_entry_time!
get_entity_attributes
get_entity_attribute
set_entity_attribute!
get_zone_attributes
get_zone_attribute
set_zone_attribute!
get_entity_visuals
set_entity_visual!
get_entity_state
```

---

## HookContext, PortDirectory & Hybrid Sync

```@docs
HookOpCode
HookCommand
HookContext
current_ctx
with_hook_context
PortDescriptor
PortWireLink
PortCandidate
PortDirectory
register_entity_handle!
register_port!
register_port_wire!
HybridSyncConfig
ServiceZone
HybridSyncBuffers
HybridSyncState
AbstractSyncTransport
LocalSyncTransport
validate_sync_config
reset_sync_buffers!
reset_sync_state!
sync_step!
mark_departure!
```

---

## Control Networks & SimTable

```@docs
AbstractControlNode
ControlInputState
LogicControlNode
TimeDelayNode
DeadbandNode
ActuatorBinding
FluidCommand
ControlNetwork
rebuild_control_topology!
add_control_node!
add_actuator_binding!
set_control_input!
evaluate_control_network!
next_pending_delay_time
actuator_action_to_opcode
SimTable
SimTableRow
nrows
ncols
rebuild_key_index!
get_table
get_row
get_row_by_key
get_col
get_cell
set_cell!
add_row!
to_matrix
find_rows
find_first
get_next_scheduled_row
parse_csv_table
table_to_csv
```

---

## Manufacturing, Shift Calendars & 7-State Residency

```@docs
StationState
InterruptionPolicy
ZoneStateResidency
reset_residency!
record_residency!
state_percentages
scheduled_utilization
calendar_utilization
ShiftWindow
ShiftSchedule
evaluate_shift_at
ResourcePool
```

---

## Warmup Detection, Collectors & Statistics Pipeline

```@docs
WelchDetector
update!
welch_update!
warmup_complete
WarmupMode
WarmupPolicy
tick_warmup!
AbstractCollector
MeanCollector
WeightedMeanCollector
P2QuantileCollector
ExtremaCollector
CounterCollector
fit!
value
collector_value
StatsPipeline
add_collector!
reset_delta!
SimStats
record_arrival!
record_departure!
record_queue_length!
record_utilization!
record_idle!
record_uptime!
record_downtime!
record_blocked!
reset_stats!
mean_queue_length
mean_wait_time
mean_sojourn_time
utilization
blocking_probability
sim_summary
```

---

## Hardware Planner & Output Analysis

```@docs
AbstractHardwareProber
OSCapacitySample
LinuxProcProber
WindowsHardwareProber
MacOSHardwareProber
FallbackHardwareProber
MockHardwareProber
default_hardware_prober
probe_unused_capacity!
probe_unused_cpu_cores
HardwareProfile
update_hardware_profile
detect_physical_cores
detect_cpu_cache_hierarchy
calibrate_cpu_roofline
probe_hardware
EngineCapabilities
engine_capabilities
backend_supports_workload
unsupported_capabilities
WorkloadProfile
update_workload_profile
ExecutionOverrides
ExecutionPlan
arbitrate_execution_plan
execution_plan_to_dict
check_littles_law
batch_means_ci
replicate
replicate_parallel
gpu_mean_var
gpu_histogram
```
