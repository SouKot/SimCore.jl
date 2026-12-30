"""
    events.jl — Simulation event type hierarchy

Defines the abstract event base type and all concrete event structs.
Uses Julia multiple dispatch so each event type routes to its own handler
in SimDES without any if/elseif chains.

Design ref: §7.11 (Event Handler Pattern), §7.12 (Cancel Support)
"""

# ── Abstract base ─────────────────────────────────────────────────────────────

"""
    SimEvent

Abstract supertype for all simulation events.
Each concrete subtype is dispatched by `SimDES.dispatch!` via Julia multiple dispatch.
Industry-specific events should subtype the generic events below.
"""
abstract type SimEvent end

# ── Per-world / per-run EventContext ─────────────────────────────────────────

mutable struct _ExtEventArena
    lock      :: ReentrantLock
    slots     :: Vector{SimEvent}
    gens      :: Vector{UInt32}
    free_list :: Vector{UInt32}
end

_ExtEventArena() = _ExtEventArena(ReentrantLock(), SimEvent[], UInt32[], UInt32[])

"""
    EventContext()

Scoped event identity, cancellation, and external-event arena state. Attaching an
`EventContext` per `SimWorld` (or simulation run) isolates parallel replications from
global locks and cross-run ID collisions while defaulting cleanly when omitted.
"""
mutable struct EventContext
    next_id     :: Threads.Atomic{UInt64}
    cancel_lock :: ReentrantLock
    cancelled   :: Set{UInt64}
    ext_arena   :: _ExtEventArena
end

EventContext() = EventContext(Threads.Atomic{UInt64}(0), ReentrantLock(), Set{UInt64}(), _ExtEventArena())

const _DEFAULT_EVENT_CTX = EventContext()

"""
    next_event_id!([ctx::EventContext]) -> UInt64

Thread-safe monotonically increasing event ID (defaults to the global kernel `EventContext`).
"""
@inline next_event_id!(ctx::EventContext) = Threads.atomic_add!(ctx.next_id, UInt64(1)) + UInt64(1)
@inline next_event_id!() = next_event_id!(_DEFAULT_EVENT_CTX)

# ── Generic events (industry-agnostic) ────────────────────────────────────────

"""
    EntityArrival(entity_id, zone_id, time[, priority[, is_external]])

An entity (customer, package, patient, vehicle) arrives at a zone.

# Fields
- `entity_id::UInt64`: unique entity identifier
- `zone_id::Int`: destination zone (Logical Process ID)
- `time::Float64`: scheduled simulated time of arrival
- `priority::Int`: service priority; higher = served before lower-priority entities in queue.
  Default `0` = normal FIFO. Used by non-preemptive Head-Of-Line (HOL) priority queuing.
- `is_external::Bool`: `true` if this is a zone-owned Poisson arrival (triggers the next
  arrival to be self-scheduled); `false` if routed from another zone or spawned as a
  fork-join sub-entity. Default `true` for backward compatibility.
"""
struct EntityArrival <: SimEvent
    entity_id   :: UInt64
    zone_id     :: Int
    time        :: Float64
    priority    :: Int
    is_external :: Bool
    port_idx    :: UInt16
end

""" 3-arg constructor: FIFO priority, external arrival (backward compat). """
EntityArrival(entity_id::UInt64, zone_id::Int, time::Float64) =
    EntityArrival(entity_id, zone_id, time, 0, true, UInt16(0))

""" 4-arg constructor: custom priority, external arrival (backward compat). """
EntityArrival(entity_id::UInt64, zone_id::Int, time::Float64, priority::Int) =
    EntityArrival(entity_id, zone_id, time, priority, true, UInt16(0))

""" 5-arg constructor: explicit is_external, default port 0 (backward compat). """
EntityArrival(entity_id::UInt64, zone_id::Int, time::Float64, priority::Int, is_external::Bool) =
    EntityArrival(entity_id, zone_id, time, priority, is_external, UInt16(0))

""" Explicit Int port convenience constructor. """
EntityArrival(entity_id::UInt64, zone_id::Int, time::Float64, priority::Int, is_external::Bool, port_idx::Integer) =
    EntityArrival(entity_id, zone_id, time, priority, is_external, UInt16(max(0, port_idx)))

"""
    ProcessComplete(entity_id, station_id, time)

A service/process operation completes at a station.

# Fields
- `entity_id::UInt64`: entity that was being processed
- `station_id::Int`: station that completed the process
- `time::Float64`: scheduled simulated time of completion
"""
struct ProcessComplete <: SimEvent
    entity_id  :: UInt64
    station_id :: Int
    time       :: Float64
end

"""
    SetupComplete(entity_id, station_id, time)

A changeover / setup phase completes at a station before service begins.
"""
struct SetupComplete <: SimEvent
    entity_id  :: UInt64
    station_id :: Int
    time       :: Float64
end

"""
    ResourceFailure(resource_id, severity, time)

A resource (machine, server, vehicle) fails.

# Fields
- `resource_id::Int`: which resource failed
- `severity::Float32`: 0.0 = minor, 1.0 = complete failure
- `time::Float64`: time of failure
"""
struct ResourceFailure <: SimEvent
    resource_id :: Int
    severity    :: Float32
    time        :: Float64
end

"""
    ScheduledChange{S}(zone_id, time)

A pre-scheduled state change in a zone. Type parameter `S` is a Symbol
identifying the change type — e.g., `ScheduledChange{:Repair}`,
`ScheduledChange{:EvacAlarm}`, `ScheduledChange{:ShiftChange}`.

# Examples
```julia
# Machine repair scheduled at t=120.0
event = ScheduledChange{:Repair}(machine_id, 120.0)

# Evacuation alarm at t=60.0
event = ScheduledChange{:EvacAlarm}(building_id, 60.0)
```
"""
struct ScheduledChange{S} <: SimEvent
    zone_id :: Int
    time    :: Float64
end

"""
    TransferOut(entity_id, dest_zone, time)

An entity departs a zone and is transferred to a destination zone.
Handled by the destination zone as an `EntityArrival` after transit time.

> **Tier 2 use only.** In Tier 1 serial DES, use `FixedRoute` or `ProbRoute` in
> `ZoneConfig` instead. `TransferOut` is kept for the Chandy-Misra inter-LP
> message format in Conservative PDES (Tier 2 / Phase 5), where each LP dispatches
> `TransferOut` to send entities to downstream LP channels.
> Direct Tier 1 dispatch of `TransferOut` bypasses the `is_external` routing-loop
> guard and may cause duplicate arrival scheduling.

# Fields
- `entity_id::UInt64`: entity being transferred
- `dest_zone::Int`: destination zone LP ID
- `time::Float64`: time the transfer is initiated
"""
struct TransferOut <: SimEvent
    entity_id :: UInt64
    dest_zone :: Int
    time      :: Float64
end

"""
    NullEvent()

Chandy-Misra null message — carries a safe-time guarantee with no
actual state change. Used by Conservative PDES (Tier 2) to prevent
deadlock by announcing the minimum future event time.
"""
struct NullEvent <: SimEvent end

"""
    LoadingStart(carrier_id, item_id, station_id, time)

An entity begins being loaded onto a carrier at a station or transfer berth.

# Fields
- `carrier_id::UInt64`: ID of the carrier agent or vehicle
- `item_id::UInt64`: ID of the cargo entity being loaded
- `station_id::Int`: zone ID of the loading station / transfer berth
- `time::Float64`: scheduled simulated time of loading start
"""
struct LoadingStart <: SimEvent
    carrier_id :: UInt64
    item_id    :: UInt64
    station_id :: Int
    time       :: Float64
    duration   :: Float64
end
LoadingStart(carrier_id::UInt64, item_id::UInt64, station_id::Int, time::Float64) =
    LoadingStart(carrier_id, item_id, station_id, time, -1.0)

"""
    LoadingComplete(carrier_id, item_id, station_id, time)

An entity completes being loaded onto a carrier at a station or transfer berth.

# Fields
- `carrier_id::UInt64`: ID of the carrier agent or vehicle
- `item_id::UInt64`: ID of the cargo entity loaded
- `station_id::Int`: zone ID of the loading station / transfer berth
- `time::Float64`: scheduled simulated time of loading completion
"""
struct LoadingComplete <: SimEvent
    carrier_id :: UInt64
    item_id    :: UInt64
    station_id :: Int
    time       :: Float64
end

"""
    UnloadingStart(carrier_id, item_id, station_id, time[, duration])

An entity begins being unloaded from a carrier into a station or destination zone.

# Fields
- `carrier_id::UInt64`: ID of the carrier agent or vehicle
- `item_id::UInt64`: ID of the cargo entity being unloaded
- `station_id::Int`: destination zone ID
- `time::Float64`: scheduled simulated time of unloading start
- `duration::Float64`: service/handling duration (default -1.0: station default)
"""
struct UnloadingStart <: SimEvent
    carrier_id :: UInt64
    item_id    :: UInt64
    station_id :: Int
    time       :: Float64
    duration   :: Float64
end
UnloadingStart(carrier_id::UInt64, item_id::UInt64, station_id::Int, time::Float64) =
    UnloadingStart(carrier_id, item_id, station_id, time, -1.0)

"""
    UnloadingComplete(carrier_id, item_id, station_id, time)

An entity completes being unloaded from a carrier into a station or destination zone.

# Fields
- `carrier_id::UInt64`: ID of the carrier agent or vehicle
- `item_id::UInt64`: ID of the cargo entity unloaded
- `station_id::Int`: destination zone ID
- `time::Float64`: scheduled simulated time of unloading completion
"""
struct UnloadingComplete <: SimEvent
    carrier_id :: UInt64
    item_id    :: UInt64
    station_id :: Int
    time       :: Float64
end

"""
    CustomUserEvent(zone_id, element_id, tag, time[, payload, interval, callback])

A user-scheduled event injected into the FutureEventList via `schedule_event!`,
`schedule_at!`, `schedule_every!`, or `after!`.

# Fields
- `zone_id::Int`: integer zone ID of the target entity (`0` if global)
- `element_id::String`: authored element ID string of the target entity
- `tag::Symbol`: user-defined event tag (e.g., `:shift_break`, `:index_pulse`)
- `time::Float64`: scheduled simulated time
- `payload::Any`: optional payload passed by user script
- `interval::Float64`: if `> 0.0`, automatically reschedules every `interval` seconds
- `callback::Union{Nothing, Function}`: optional zero-arg closure (`after!(delay) do ... end`)
"""
struct CustomUserEvent <: SimEvent
    zone_id    :: Int
    element_id :: String
    tag        :: Symbol
    time       :: Float64
    payload    :: Any
    interval   :: Float64
    callback   :: Union{Nothing, Function}
end

CustomUserEvent(zone_id::Int, element_id::String, tag::Symbol, time::Float64;
                payload::Any = nothing,
                interval::Float64 = 0.0,
                callback::Union{Nothing, Function} = nothing) =
    CustomUserEvent(zone_id, element_id, tag, time, payload, interval, callback)

"""
    ResourceGrantedEvent(pool_idx, unit_idx, request_id, zone_id, entity_id, phase, time)

Dispatched when a resource unit from `pool_idx` arrives / is granted for a request.
"""
struct ResourceGrantedEvent <: SimEvent
    pool_idx   :: Int
    unit_idx   :: Int
    request_id :: UInt64
    zone_id    :: Int
    entity_id  :: UInt64
    phase      :: UInt8
    time       :: Float64
end

"""
    RackReadyEvent(zone_id, entity_id, slot_idx, time)

Dispatched when a stored item's putaway lift time and minimum dwell time have elapsed
at `storage_rack` zone `zone_id`.
"""
struct RackReadyEvent <: SimEvent
    zone_id   :: Int
    entity_id :: UInt64
    slot_idx  :: Int
    time      :: Float64
end

"""
    TransporterArriveEvent(fleet_idx, vehicle_idx, event_subkind, node_idx, job_id, entity_id, time)

Dispatched for a vehicle in `TransporterRuntime` (`fleet_idx`, `vehicle_idx`):
- `1`: node segment step arrival (`node_idx`)
- `2`: loading complete (`load_done`)
- `3`: unloading complete (`unload_done`)
- `4`: charging complete (`charge_done`)
- `5`: manual driver boarded (`driver_boarded`)
- `6`: idle grace driver dismount (`driver_dismount`)
"""
struct TransporterArriveEvent <: SimEvent
    fleet_idx     :: Int
    vehicle_idx   :: Int
    event_subkind :: UInt8
    node_idx      :: Int
    job_id        :: UInt64
    entity_id     :: UInt64
    time          :: Float64
end


# ── Cancellable event wrapper ──────────────────────────────────────────────────

"""
    cancel!([ctx::EventContext,] id::UInt64)

Mark event `id` as cancelled in `ctx` (or the default kernel `EventContext` when omitted).
Thread-safe (uses `ctx.cancel_lock`).

> **Note for SimDES users**: prefer `cancel!(fel::FutureEventList, id)` instead.
> It uses a per-FEL `Set{UInt64}` with no lock.
"""
function cancel!(ctx::EventContext, id::UInt64)
    lock(ctx.cancel_lock) do
        push!(ctx.cancelled, id)
    end
    return nothing
end
cancel!(id::UInt64) = cancel!(_DEFAULT_EVENT_CTX, id)

"""
    is_cancelled([ctx::EventContext,] id::UInt64) -> Bool

Check if event `id` has been cancelled in `ctx`.
"""
is_cancelled(ctx::EventContext, id::UInt64) = lock(ctx.cancel_lock) do
    id in ctx.cancelled
end
is_cancelled(id::UInt64) = is_cancelled(_DEFAULT_EVENT_CTX, id)

"""
    consume_cancelled!([ctx::EventContext,] id::UInt64)

Remove cancelled event `id` from `ctx.cancelled` after it has been skipped.
"""
consume_cancelled!(ctx::EventContext, id::UInt64) = lock(ctx.cancel_lock) do
    delete!(ctx.cancelled, id)
    return nothing
end
_consume_cancelled!(id::UInt64) = consume_cancelled!(_DEFAULT_EVENT_CTX, id)

"""
    CancellableEvent

Wraps a compact `isbits` `PackedEvent` (unpackable on demand via `cev.inner`) with a unique
ID to allow cancellation via `cancel!(id)`. Storing `PackedEvent` instead of an abstract
`SimEvent` reference keeps `CancellableEvent` and `FlatBinaryMinHeap` nodes `isbitstype`
with zero per-event heap boxing.

# Fields / Properties
- `id::UInt64`: unique event ID (use `cancel!(id)` to cancel)
- `packed::PackedEvent`: compact 48-byte inline representation of the event
- `inner::SimEvent` (property): unpacked `SimEvent` value for backward compatibility
- `time::Float64`: scheduled simulated time (mirrors the FEL key)
"""

@enum EventKindTag::UInt8 begin
    EV_NULL               = 0
    EV_ENTITY_ARRIVAL     = 1
    EV_PROCESS_COMPLETE   = 2
    EV_TRANSFER_OUT       = 3
    EV_RESOURCE_FAILURE   = 4
    EV_SCHEDULED_CHANGE   = 5
    EV_LOADING_START      = 6
    EV_LOADING_COMPLETE   = 7
    EV_UNLOADING_START    = 8
    EV_UNLOADING_COMPLETE = 9
    EV_CUSTOM_USER        = 10
    EV_EXTERNAL_EXT       = 11
    EV_SETUP_COMPLETE     = 12
    EV_TRANSPORTER_ARRIVE = 13
    EV_RESOURCE_GRANTED   = 14
    EV_RACK_READY         = 15
end

const _EVENT_SYM_LOCK = ReentrantLock()
const _EVENT_SYM_VEC  = Symbol[
    :Repair, :DetectorTrip, :OpenDoor, :StartFan, :EvacAlarm,
    :_accum_check, :_index_pulse, :_outlet_retry, :_upstream_wake, :_feeder_retry,
    :ShiftChange, :BatchTimeout, :MaintenanceStart, :MaintenanceEnd,
    :FailureClockCheck, :TransporterChargeDone,
]
const _EVENT_SYM_MAP  = Dict{Symbol, UInt32}(s => UInt32(i) for (i, s) in enumerate(_EVENT_SYM_VEC))

"""
    intern_event_symbol(s::Symbol) -> UInt32

Map an event symbol (such as `:ShiftChange` or `:Repair`) to a compact `UInt32` ID
for zero-allocation storage inside [`PackedEvent`](@ref). Built-in symbols `1..16`
resolve without locking.
"""
@inline function intern_event_symbol(s::Symbol)::UInt32
    s === :Repair                && return UInt32(1)
    s === :DetectorTrip          && return UInt32(2)
    s === :OpenDoor              && return UInt32(3)
    s === :StartFan              && return UInt32(4)
    s === :EvacAlarm             && return UInt32(5)
    s === :_accum_check          && return UInt32(6)
    s === :_index_pulse          && return UInt32(7)
    s === :_outlet_retry         && return UInt32(8)
    s === :_upstream_wake        && return UInt32(9)
    s === :_feeder_retry         && return UInt32(10)
    s === :ShiftChange           && return UInt32(11)
    s === :BatchTimeout          && return UInt32(12)
    s === :MaintenanceStart      && return UInt32(13)
    s === :MaintenanceEnd        && return UInt32(14)
    s === :FailureClockCheck     && return UInt32(15)
    s === :TransporterChargeDone && return UInt32(16)
    return lock(_EVENT_SYM_LOCK) do
        get!(_EVENT_SYM_MAP, s) do
            push!(_EVENT_SYM_VEC, s)
            UInt32(length(_EVENT_SYM_VEC))
        end
    end
end

"""
    event_symbol(id::UInt32) -> Symbol

Resolve an interned `UInt32` event symbol ID produced by [`intern_event_symbol`](@ref)
back to its original `Symbol`.
"""
@inline function event_symbol(id::UInt32)::Symbol
    (id >= UInt32(1) && id <= UInt32(16)) && return @inbounds _EVENT_SYM_VEC[Int(id)]
    return lock(_EVENT_SYM_LOCK) do
        @inbounds _EVENT_SYM_VEC[Int(id)]
    end
end

@inline function _encode_ext_handle(slot::UInt32, gen::UInt32)::UInt64
    return (UInt64(gen) << 32) | UInt64(slot)
end

function _store_ext_event(ctx::EventContext, ev::SimEvent)::UInt64
    arena = ctx.ext_arena
    return lock(arena.lock) do
        if !isempty(arena.free_list)
            slot = pop!(arena.free_list)
            @inbounds arena.slots[Int(slot)] = ev
            @inbounds gen = arena.gens[Int(slot)]
            return _encode_ext_handle(slot, gen)
        else
            push!(arena.slots, ev)
            push!(arena.gens, UInt32(1))
            slot = UInt32(length(arena.slots))
            return _encode_ext_handle(slot, UInt32(1))
        end
    end
end
@inline _store_ext_event(ev::SimEvent)::UInt64 = _store_ext_event(_DEFAULT_EVENT_CTX, ev)

function _load_ext_event(ctx::EventContext, handle::UInt64)::SimEvent
    slot = Int(handle & UInt64(0xFFFFFFFF))
    gen  = UInt32(handle >> 32)
    arena = ctx.ext_arena
    return lock(arena.lock) do
        if slot < 1 || slot > length(arena.slots) || @inbounds(arena.gens[slot]) != gen || gen == UInt32(0)
            throw(ErrorException("SimCore: invalid or already-released external event handle (slot=$slot, gen=$gen)"))
        end
        return @inbounds arena.slots[slot]
    end
end
@inline _load_ext_event(handle::UInt64)::SimEvent = _load_ext_event(_DEFAULT_EVENT_CTX, handle)

function _release_ext_event!(ctx::EventContext, handle::UInt64)::Nothing
    slot = Int(handle & UInt64(0xFFFFFFFF))
    gen  = UInt32(handle >> 32)
    gen == UInt32(0) && return nothing
    arena = ctx.ext_arena
    lock(arena.lock) do
        if slot >= 1 && slot <= length(arena.slots) && @inbounds(arena.gens[slot]) == gen
            @inbounds arena.slots[slot] = NullEvent()
            next_gen = gen == typemax(UInt32) ? UInt32(1) : (gen + UInt32(1))
            @inbounds arena.gens[slot] = next_gen
            push!(arena.free_list, UInt32(slot))
        end
    end
    return nothing
end
@inline _release_ext_event!(handle::UInt64)::Nothing = _release_ext_event!(_DEFAULT_EVENT_CTX, handle)

"""
    ext_event_live_count([ctx::EventContext]) -> Int

Return the number of external event payloads currently live in `ctx`'s arena.
"""
function ext_event_live_count(ctx::EventContext)::Int
    arena = ctx.ext_arena
    return lock(arena.lock) do
        return length(arena.slots) - length(arena.free_list)
    end
end
ext_event_live_count()::Int = ext_event_live_count(_DEFAULT_EVENT_CTX)

"""
    PackedEvent

48-byte `isbits` tagged representation of any concrete `SimEvent`.
Stored inline inside `CancellableEvent`, `FlatBinaryMinHeap`, and `CrossSubModelSyncEvent`
to eliminate heap allocations and dynamic dispatch on the FEL hot path.
"""
struct PackedEvent
    kind         :: EventKindTag
    flags        :: UInt8
    reserved     :: UInt16
    zone_id      :: Int32
    priority     :: Int32
    sym_id       :: UInt32
    entity_id    :: UInt64
    secondary_id :: UInt64
    time         :: Float64
    aux_float    :: Float64
end

"""
    pack_event([ctx::EventContext], ev::SimEvent) -> PackedEvent

Serialize a concrete [`SimEvent`](@ref) into a 48-byte `isbitstype` [`PackedEvent`](@ref)
for zero-allocation scheduling in the Future Event List.
"""
function pack_event end

@inline pack_event(::NullEvent)::PackedEvent = PackedEvent(
    EV_NULL, 0x00, 0x0000, Int32(0), Int32(0), UInt32(0),
    UInt64(0), UInt64(0), 0.0, 0.0,
)

@inline pack_event(ev::EntityArrival)::PackedEvent = PackedEvent(
    EV_ENTITY_ARRIVAL, UInt8(ev.is_external), ev.port_idx, Int32(ev.zone_id), Int32(ev.priority), UInt32(0),
    ev.entity_id, UInt64(0), ev.time, 0.0,
)

@inline pack_event(ev::ProcessComplete)::PackedEvent = PackedEvent(
    EV_PROCESS_COMPLETE, 0x00, 0x0000, Int32(ev.station_id), Int32(0), UInt32(0),
    ev.entity_id, UInt64(0), ev.time, 0.0,
)

@inline pack_event(ev::SetupComplete)::PackedEvent = PackedEvent(
    EV_SETUP_COMPLETE, 0x00, 0x0000, Int32(ev.station_id), Int32(0), UInt32(0),
    ev.entity_id, UInt64(0), ev.time, 0.0,
)

@inline pack_event(ev::TransferOut)::PackedEvent = PackedEvent(
    EV_TRANSFER_OUT, 0x00, 0x0000, Int32(ev.dest_zone), Int32(0), UInt32(0),
    ev.entity_id, UInt64(0), ev.time, 0.0,
)

@inline pack_event(ev::ResourceFailure)::PackedEvent = PackedEvent(
    EV_RESOURCE_FAILURE, 0x00, 0x0000, Int32(ev.resource_id), Int32(0), UInt32(0),
    UInt64(0), UInt64(0), ev.time, Float64(ev.severity),
)

@inline function pack_event(ctx::EventContext, ev::ScheduledChange{S})::PackedEvent where {S}
    if S isa Symbol
        return PackedEvent(
            EV_SCHEDULED_CHANGE, 0x00, 0x0000, Int32(ev.zone_id), Int32(-20), intern_event_symbol(S),
            UInt64(0), UInt64(0), ev.time, 0.0,
        )
    end
    slot = _store_ext_event(ctx, ev)
    return PackedEvent(
        EV_EXTERNAL_EXT, 0x02, 0x0000, Int32(ev.zone_id), Int32(-20), UInt32(0),
        UInt64(0), slot, ev.time, 0.0,
    )
end
@inline pack_event(ev::ScheduledChange{S}) where {S} = pack_event(_DEFAULT_EVENT_CTX, ev)

@inline pack_event(::EventContext, ev::NullEvent) = pack_event(ev)
@inline pack_event(::EventContext, ev::EntityArrival) = pack_event(ev)
@inline pack_event(::EventContext, ev::ProcessComplete) = pack_event(ev)
@inline pack_event(::EventContext, ev::SetupComplete) = pack_event(ev)
@inline pack_event(::EventContext, ev::TransferOut) = pack_event(ev)
@inline pack_event(::EventContext, ev::ResourceFailure) = pack_event(ev)
@inline pack_event(::EventContext, ev::LoadingStart) = pack_event(ev)
@inline pack_event(::EventContext, ev::LoadingComplete) = pack_event(ev)
@inline pack_event(::EventContext, ev::UnloadingStart) = pack_event(ev)
@inline pack_event(::EventContext, ev::UnloadingComplete) = pack_event(ev)
@inline pack_event(::EventContext, ev::ResourceGrantedEvent) = pack_event(ev)
@inline pack_event(::EventContext, ev::RackReadyEvent) = pack_event(ev)
@inline pack_event(::EventContext, ev::TransporterArriveEvent) = pack_event(ev)

@inline pack_event(ev::LoadingStart)::PackedEvent = PackedEvent(
    EV_LOADING_START, 0x00, 0x0000, Int32(ev.station_id), Int32(0), UInt32(0),
    ev.item_id, ev.carrier_id, ev.time, ev.duration,
)

@inline pack_event(ev::LoadingComplete)::PackedEvent = PackedEvent(
    EV_LOADING_COMPLETE, 0x00, 0x0000, Int32(ev.station_id), Int32(0), UInt32(0),
    ev.item_id, ev.carrier_id, ev.time, 0.0,
)

@inline pack_event(ev::UnloadingStart)::PackedEvent = PackedEvent(
    EV_UNLOADING_START, 0x00, 0x0000, Int32(ev.station_id), Int32(0), UInt32(0),
    ev.item_id, ev.carrier_id, ev.time, ev.duration,
)

@inline pack_event(ev::UnloadingComplete)::PackedEvent = PackedEvent(
    EV_UNLOADING_COMPLETE, 0x00, 0x0000, Int32(ev.station_id), Int32(0), UInt32(0),
    ev.item_id, ev.carrier_id, ev.time, 0.0,
)

@inline pack_event(ev::ResourceGrantedEvent)::PackedEvent = PackedEvent(
    EV_RESOURCE_GRANTED, ev.phase, 0x0000, Int32(ev.zone_id), Int32(ev.pool_idx), UInt32(max(0, ev.unit_idx)),
    ev.request_id, ev.entity_id, ev.time, 0.0,
)

@inline pack_event(ev::RackReadyEvent)::PackedEvent = PackedEvent(
    EV_RACK_READY, 0x00, 0x0000, Int32(ev.zone_id), Int32(ev.slot_idx), UInt32(0),
    ev.entity_id, UInt64(0), ev.time, 0.0,
)

@inline pack_event(ev::TransporterArriveEvent)::PackedEvent = PackedEvent(
    EV_TRANSPORTER_ARRIVE, ev.event_subkind, 0x0000, Int32(ev.fleet_idx), Int32(ev.vehicle_idx), UInt32(max(0, ev.node_idx)),
    ev.job_id, ev.entity_id, ev.time, 0.0,
)

@inline function pack_event(ctx::EventContext, ev::CustomUserEvent)::PackedEvent
    sym_id = intern_event_symbol(ev.tag)
    if isempty(ev.element_id) && ev.payload === nothing && ev.callback === nothing
        return PackedEvent(
            EV_CUSTOM_USER, 0x00, 0x0000, Int32(ev.zone_id), Int32(0), sym_id,
            UInt64(0), UInt64(0), ev.time, ev.interval,
        )
    end
    slot = _store_ext_event(ctx, ev)
    return PackedEvent(
        EV_CUSTOM_USER, 0x02, 0x0000, Int32(ev.zone_id), Int32(0), sym_id,
        UInt64(0), slot, ev.time, ev.interval,
    )
end
@inline pack_event(ev::CustomUserEvent) = pack_event(_DEFAULT_EVENT_CTX, ev)

"""
    unpack_event([ctx::EventContext], pe::PackedEvent) -> SimEvent

Reconstruct the typed [`SimEvent`](@ref) represented by a [`PackedEvent`](@ref).
"""
@inline function unpack_event(ctx::EventContext, pe::PackedEvent)::SimEvent
    k = pe.kind
    k === EV_ENTITY_ARRIVAL && return EntityArrival(pe.entity_id, Int(pe.zone_id), pe.time, Int(pe.priority), (pe.flags & 0x01) != 0x00, pe.reserved)
    k === EV_PROCESS_COMPLETE && return ProcessComplete(pe.entity_id, Int(pe.zone_id), pe.time)
    k === EV_SETUP_COMPLETE && return SetupComplete(pe.entity_id, Int(pe.zone_id), pe.time)
    k === EV_TRANSFER_OUT && return TransferOut(pe.entity_id, Int(pe.zone_id), pe.time)
    k === EV_RESOURCE_FAILURE && return ResourceFailure(Int(pe.zone_id), Float32(pe.aux_float), pe.time)
    if k === EV_SCHEDULED_CHANGE
        sid = pe.sym_id
        sid == UInt32(1) && return ScheduledChange{:Repair}(Int(pe.zone_id), pe.time)
        sid == UInt32(2) && return ScheduledChange{:DetectorTrip}(Int(pe.zone_id), pe.time)
        sid == UInt32(3) && return ScheduledChange{:OpenDoor}(Int(pe.zone_id), pe.time)
        sid == UInt32(4) && return ScheduledChange{:StartFan}(Int(pe.zone_id), pe.time)
        sid == UInt32(5) && return ScheduledChange{:EvacAlarm}(Int(pe.zone_id), pe.time)
        return ScheduledChange{event_symbol(sid)}(Int(pe.zone_id), pe.time)
    end
    k === EV_NULL && return NullEvent()
    k === EV_LOADING_START && return LoadingStart(pe.secondary_id, pe.entity_id, Int(pe.zone_id), pe.time, pe.aux_float)
    k === EV_LOADING_COMPLETE && return LoadingComplete(pe.secondary_id, pe.entity_id, Int(pe.zone_id), pe.time)
    k === EV_UNLOADING_START && return UnloadingStart(pe.secondary_id, pe.entity_id, Int(pe.zone_id), pe.time, pe.aux_float)
    k === EV_UNLOADING_COMPLETE && return UnloadingComplete(pe.secondary_id, pe.entity_id, Int(pe.zone_id), pe.time)
    k === EV_RESOURCE_GRANTED && return ResourceGrantedEvent(Int(pe.priority), Int(pe.sym_id), pe.entity_id, Int(pe.zone_id), pe.secondary_id, pe.flags, pe.time)
    k === EV_RACK_READY && return RackReadyEvent(Int(pe.zone_id), pe.entity_id, Int(pe.priority), pe.time)
    k === EV_TRANSPORTER_ARRIVE && return TransporterArriveEvent(Int(pe.zone_id), Int(pe.priority), pe.flags, Int(pe.sym_id), pe.entity_id, pe.secondary_id, pe.time)
    if k === EV_CUSTOM_USER
        (pe.flags & 0x02) != 0x00 && return _load_ext_event(ctx, pe.secondary_id)
        return CustomUserEvent(Int(pe.zone_id), "", event_symbol(pe.sym_id), pe.time, nothing, pe.aux_float, nothing)
    end
    return _load_ext_event(ctx, pe.secondary_id)
end
@inline unpack_event(pe::PackedEvent)::SimEvent = unpack_event(_DEFAULT_EVENT_CTX, pe)

"""
    release_packed_event!([ctx::EventContext,] pe::PackedEvent) -> Nothing

Release any external-event arena slot owned by `pe` (when `(pe.flags & 0x02) != 0x00`),
allowing its payload to be garbage-collected and its slot to be safely recycled with an
incremented generation tag. Zero-cost inline no-op for built-in inline events.
"""
@inline function release_packed_event!(ctx::EventContext, pe::PackedEvent)::Nothing
    (pe.flags & 0x02) == 0x00 && return nothing
    return _release_ext_event!(ctx, pe.secondary_id)
end
@inline release_packed_event!(pe::PackedEvent)::Nothing = release_packed_event!(_DEFAULT_EVENT_CTX, pe)

struct CancellableEvent
    id     :: UInt64
    packed :: PackedEvent
    time   :: Float64
end

"""
    CancellableEvent([ctx::EventContext,] event, time) -> CancellableEvent

Create a cancellable event with an auto-assigned unique ID.
"""
@inline CancellableEvent(id::Integer, ev::SimEvent, time::Real) =
    CancellableEvent(UInt64(id), pack_event(ev), Float64(time))
@inline CancellableEvent(ctx::EventContext, ev::SimEvent, time::Real) =
    CancellableEvent(next_event_id!(ctx), pack_event(ctx, ev), Float64(time))
@inline CancellableEvent(ctx::EventContext, pe::PackedEvent, time::Real) =
    CancellableEvent(next_event_id!(ctx), pe, Float64(time))
@inline CancellableEvent(ev::SimEvent, time::Real) =
    CancellableEvent(_DEFAULT_EVENT_CTX, ev, time)
@inline CancellableEvent(pe::PackedEvent, time::Real) =
    CancellableEvent(_DEFAULT_EVENT_CTX, pe, time)

@inline function Base.getproperty(cev::CancellableEvent, s::Symbol)
    s === :inner && return unpack_event(getfield(cev, :packed))
    return getfield(cev, s)
end

Base.propertynames(::CancellableEvent) = (:id, :packed, :time, :inner)
