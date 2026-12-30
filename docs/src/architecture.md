# [Architecture & Event Dispatch](@id Architecture)

## Core Principles

`SimCore.jl` follows three core architectural principles:

1. **No Global Mutable State:** All simulation state is encapsulated within struct instances (`SimWorld`, `StatsPipeline`, `SimClock`, `EventContext`).
2. **Type-Stable & Deterministic Dispatch:** Inner event loops, 128-bit event ordering, and statistical updates are strictly type-stable and allocation-free on hot paths.
3. **Downward Dependencies Only:** `SimCore` has zero knowledge of visualizers, GUI shells, or higher-level domain solvers.

---

## Simulation Clock (`SimClock`)

`SimClock` manages simulated time `t` and optional wall-clock synchronization:

```@example sc_arch
using SimCore

clock = SimClock(Inf)     # Unthrottled maximum-speed execution
throttle!(clock, 12.5)
println("sim_time = ", sim_time(clock), " | paused = ", is_paused(clock))

pause!(clock)
step_once!(clock)
unpause!(clock)
reset!(clock)
println("After reset: sim_time = ", sim_time(clock))
```

### Throttle Behavior
- `speed_factor == Inf`: Updates `sim_time` without sleeping (fastest execution).
- `speed_factor < Inf`: Sleeps the calling thread until real elapsed wall time matches `sim_time / speed_factor`.
- `paused == true`: Holds execution until `unpause!(clock)` or `step_once!(clock)` is invoked.

---

## Event Hierarchy, `EventKey` & `PackedEvent`

Every simulation event inherits from [`SimEvent`](@ref):

- [`EntityArrival`](@ref), [`ProcessComplete`](@ref), [`SetupComplete`](@ref), [`ResourceFailure`](@ref), [`ScheduledChange`](@ref), [`TransferOut`](@ref), [`NullEvent`](@ref), [`CustomUserEvent`](@ref)
- Material-handling & transport events: [`LoadingStart`](@ref), [`LoadingComplete`](@ref), [`UnloadingStart`](@ref), [`UnloadingComplete`](@ref), [`ResourceGrantedEvent`](@ref), [`RackReadyEvent`](@ref), [`TransporterArriveEvent`](@ref)

```@example sc_arch
ctx = EventContext()
ev  = SetupComplete(UInt64(7), 2, 15.25)
pe  = pack_event(ctx, ev)
println("Packed kind = ", pe.kind, " | time = ", pe.time, " | unpacked = ", unpack_event(ctx, pe))
release_packed_event!(pe)
```

---

## Kernel `HookContext` & `PortDirectory` Wiring

`with_hook_context(f, ctx)` binds `ctx` to Julia task-local storage so nested helper functions resolve `current_ctx()` safely across concurrent tasks, while buffering mutations into `ctx.commands` (`HookCommand`):

```@example sc_arch
w = SimWorld()
add_zone!(w, 1)
add_zone!(w, 2)
h1 = EntityHandle(Int32(1), UInt8(1))
h2 = EntityHandle(Int32(2), UInt8(1))
register_port!(w, h1, :out_1, :out)
register_port!(w, h2, :in_1,  :in)
register_port_wire!(w, h1, :out_1, h2, :in_1; weight = 1.0)

ctx_h = HookContext(w, UInt64(1), 1, "station_1", 5.0)
n_cmds = with_hook_context(ctx_h) do c
    @assert current_ctx() === c
    push!(c.commands, HookCommand(SimCore.OP_ROUTE_TO_ZONE; target_id = 2))
    length(c.commands)
end
println("Buffered commands emitted inside hook scope: ", n_cmds)
```
