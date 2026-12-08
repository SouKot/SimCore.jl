# Architecture & Event Dispatch

## Core Principles

`SimCore.jl` follows three core architectural principles:

1. **No Global Mutable State:** All simulation state is encapsulated within struct instances (`SimWorld`, `StatsPipeline`, `SimClock`).
2. **Type-Stable & Deterministic Dispatch:** Inner event loops, 128-bit event ordering, and statistical updates are strictly type-stable and allocation-free on hot paths.
3. **Downward Dependencies Only:** `SimCore` has zero knowledge of visualizers, GUI shells, or higher-level domain solvers.

```mermaid
flowchart TD
    Clock["SimClock\n(Time & Wall-Clock Throttling)"] --> Loop["Event Scheduler / Loop"]
    Key["EventKey + PackedEvent\n(128-bit Deterministic Tie-Breaking)"] --> FEL["FutureEventList"]
    FEL --> Loop
    Loop --> Dispatch["dispatch!(world, fel, event, t)"]
    Dispatch --> Control["ControlNetwork + FluidCommand"]
    Dispatch --> Pipeline["StatsPipeline\n(Online Streaming Reductions)"]
```

---

## Simulation Clock (`SimClock`)

The `SimClock` manages simulated time `t` and wall-clock synchronization.

```julia
clock = SimClock()
set_speed!(clock, 2.0)   # Run at 2x real-time speed
# or set_speed!(clock, Inf) for unthrottled maximum-speed computation
```

### Throttle Behavior
- `speed_factor == Inf`: Updates `sim_time` without sleeping (fastest execution).
- `speed_factor < Inf`: Sleeps the calling thread until real elapsed wall time matches `sim_time / speed_factor`.
- `paused == true`: Blocks execution until `unpause!(clock)` or `step_once!(clock)` is invoked.

---

## Event Scheduling, Total Ordering & Per-Zone RNGs

Every simulation event inherits from the abstract type `SimEvent`.

### Event Types
- `EntityArrival(entity_id, zone_id, time, priority, is_external)`: Entry of an item or customer.
- `ProcessComplete(entity_id, station_id, time)`: Service completion at a server or station.
- `ResourceFailure(resource_id, severity, time)`: Machine breakdown or degradation.
- `ScheduledChange{S}(zone_id, time)`: Pre-scheduled state transition.
- `TransferOut`, `LoadingStart`, `LoadingComplete`, `UnloadingStart`, `UnloadingComplete`: Transport and carrier-cargo handoff events.
- `CustomUserEvent(zone_id, element_id, tag, time, payload, interval, callback)`: User-injected scheduled callbacks.

### Deterministic 128-bit `EventKey` & `PackedEvent`
Floating-point addition drifts by 1 ULP across execution orders (`0.1 + 0.1 + 0.1 != 0.3`). `SimCore` quantizes time to exact integer picoseconds (`PICOSECONDS_PER_SEC = 10^12`) inside a 24-byte immutable `EventKey(t_ps, priority_eps, source_zone, seq)`, guaranteeing identical total ordering across both serial and multi-threaded PDES runs.

`PackedEvent` stores lightweight value-type event payloads (`EventKindTag`, timestamp, entity, zone, symbol intern ID, integer priority/arg, and auxiliary float) for zero-GC-pressure FEL heaps.

### Per-Zone Deterministic RNG Streams
Calling `enable_zone_rngs!(world, master_seed)` equips each zone with an independent `Xoshiro` PRNG (`get_zone_rng(world, zone_id)`) and monotonic per-zone sequence counter (`next_zone_event_seq!(world, zone_id)`), keeping Monte Carlo sampling reproducible regardless of cross-zone scheduling order.

### Lazy Cancellation
Events can be cancelled in $O(1)$ time by passing their unique `UInt64` identifier to `cancel!(id)` or `cancel!(fel, id)`. The event remains in the heap but is skipped upon dequeue.

---

## Kernel `HookContext` & `PortDirectory` Wiring

`SimCore.jl` provides the kernel execution context and port-topology directory shared with higher-level runtimes and user scripts:

- **`HookContext` & TLS Scoping:** `with_hook_context(f, ctx)` binds the active `HookContext` onto Julia's task-local storage so `current_ctx()` resolves safely without global mutable state across concurrent tasks.
- **`PortDirectory` & `EntityHandle`:** Compact `isbits` `EntityHandle(id, kind)` handles plus directed port descriptors (`PortDescriptor`, `PortWireLink`) registered via `register_entity_handle!`, `register_port!`, and `register_port_wire!`.
- **Buffered `HookCommand` Queue:** Structural mutations emitted during callbacks are captured in `ctx.commands` (`HookOpCode`) for atomic application after callback return.
