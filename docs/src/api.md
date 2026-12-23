# API Reference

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
EntityArrival
ProcessComplete
SetupComplete
ResourceFailure
ScheduledChange
TransferOut
CustomUserEvent
ResourceGrantedEvent
RackReadyEvent
TransporterArriveEvent
CancellableEvent
EventContext
cancel!
consume_cancelled!
is_cancelled
PackedEvent
release_packed_event!
EventKey
to_picoseconds
from_picoseconds
default_event_priority_eps
default_event_zone
enable_zone_rngs!
disable_zone_rngs!
get_zone_rng
```

---

## HookContext & PortDirectory Plumbing

```@docs
HookContext
PortCandidate
PortDirectory
register_entity_handle!
register_port!
register_port_wire!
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
set_control_input!
evaluate_control_network!
next_pending_delay_time
SimTable
parse_csv_table
table_to_csv
```

---

## Warmup Detection

```@docs
WelchDetector
update!
welch_update!
warmup_complete
```

---

## Statistics Pipeline & Collectors

```@docs
StatsPipeline
WarmupPolicy
collector_value
StationState
ZoneStateResidency
ShiftWindow
ShiftSchedule
evaluate_shift_at
ResourcePool
AbstractWorldExtension
set_extension!
get_extension
get_extension!
has_extension
delete_extension!
record_arrival!
record_departure!
record_queue_length!
record_utilization!
record_idle!
record_uptime!
record_blocked!
sim_summary
```

---

## Hardware Planner & Output Analysis

```@docs
HardwareProfile
WorkloadProfile
EngineCapabilities
ExecutionOverrides
ExecutionPlan
probe_hardware
WindowsHardwareProber
MacOSHardwareProber
arbitrate_execution_plan
execution_plan_to_dict
check_littles_law
batch_means_ci
replicate
replicate_parallel
gpu_mean_var
gpu_histogram
```
