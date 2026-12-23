# Manufacturing & Shift Primitives (`v0.4.0`)

## 7-State Station Residency & Bottleneck Accounting

`SimCore.jl` provides mutually-exclusive station residency accounting (`ZoneStateResidency`, attached to `SimStats.residency`) aligned with SEMI E10 state decomposition and Roser-Nakano-Tanaka active-period bottleneck detection:

- **`StationState` enum**:
  - `STATE_OFF_SHIFT` — station closed by its bound shift calendar
  - `STATE_FAILED` — unscheduled breakdown / active repair
  - `STATE_PAUSED` — manual or control-network pause
  - `STATE_BLOCKED` — outlet / downstream buffer full
  - `STATE_SETUP` — sequence-dependent or family changeover
  - `STATE_WORKING` — productive value-add processing
  - `STATE_WAITING_RESOURCE` — waiting on an external labor/tool pool
  - `STATE_STARVED` — idle waiting for upstream work
- **`InterruptionPolicy` enum**:
  - `INTERRUPT_FINISH_CURRENT`, `INTERRUPT_PREEMPT_RESUME`, `INTERRUPT_PREEMPT_RESTART`, `INTERRUPT_PREEMPT_SCRAP`

Each residency update via `record_residency!` updates fractional state times, `active_time`, and `longest_active_streak` (longest uninterrupted active period across `STATE_WORKING`, `STATE_SETUP`, `STATE_FAILED`, and `STATE_WAITING_RESOURCE`). Helper summaries include:

- `state_percentages(r)` — NamedTuple of percentage breakdowns across all 8 states
- `scheduled_utilization(r)` — `working_time / (elapsed_time - off_shift_time - paused_time)`
- `calendar_utilization(r)` — `working_time / elapsed_time`
- `reset_residency!(r, t = 0.0)` — reset residency accumulators cleanly at warmup completion or model reset

---

## Shift Calendars & Resource Pools

`ShiftSchedule` models either repeating cyclic calendars (`cycle_length > 0`) or one-shot schedules (`cycle_length <= 0`) composed of `ShiftWindow(start_s, end_s; capacity_scale=1.0, kind=:work, label="")` intervals, plus optional `exceptions::Vector{ShiftWindow}` for holidays or planned maintenance windows.

Calling `evaluate_shift_at(sched, t)` performs a zero-allocation lookup returning:
```julia
(active::Bool, scale::Float64, kind::Symbol, label::String, next_change_t::Float64)
```
so downstream engines can schedule sparse `ScheduledChange{:ShiftChange}` boundary events without fixed-step polling.

`ResourcePool(name::Symbol, capacity::Integer)` provides lightweight shared capacity tracking on `SimWorld.resource_pools`.

---

## Port-Indexed Arrivals & Material-Handling Events

To support multi-infeed stations, setups, resource arbitration, racks, and transporters without heap allocations in hot discrete-event loops, `SimCore` extends `PackedEvent` (48-byte `isbitstype`) with:

- **`EntityArrival.port_idx::UInt16`**: 1-based arrival port index packed into `PackedEvent.reserved` (`0` = default intake).
- **`SetupComplete(entity_id, station_id, time)`**: marks changeover completion prior to `ProcessComplete`.
- **`ResourceGrantedEvent(pool_idx, unit_idx, request_id, zone_id, entity_id, phase, time)`**: signals granted labor/tool unit arrival.
- **`RackReadyEvent(zone_id, entity_id, slot_idx, time)`**: signals putaway lift + minimum dwell completion in a storage rack.
- **`TransporterArriveEvent(fleet_idx, vehicle_idx, event_subkind, node_idx, job_id, entity_id, time)`**: signals node step, load/unload completion, charging completion, or manual driver boarding/dismount.
