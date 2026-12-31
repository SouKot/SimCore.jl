"""
    world.jl — SimWorld: global simulation state container

`SimWorld` holds all entity component data for Tier 1 (Dict-based, single-thread).
In Tier 2, Ark.jl replaces the Dict stores with cache-efficient SoA archetype storage,
but the public API (`add_crowd_agent!`, `get_crowd_agent`, etc.) remains identical.

Design ref: §5.1 (Shared ECS World Layout)
"""

# ── EntityHandle & Kinematics Stores (defined before ZoneState) ───────────────

"""
    EntityHandle(id::Int32, kind::UInt8)

Unboxed 64-bit integer handle for O(1) zero-allocation entity addressing.
- `kind = 1`: scene / station / conveyor / resource entity (server, queue, conveyor, source, sink, vehicle)
- `kind = 2`: flowing item entity (product, customer, pallet)
- `kind = 3`: container / subgraph entity
- `id = 0, kind = 0`: `INVALID_HANDLE`
"""
struct EntityHandle
    id   :: Int32
    kind :: UInt8
end

"""
    INVALID_HANDLE

Sentinel [`EntityHandle`](@ref) representing a null or unassigned entity reference
(`isvalid(INVALID_HANDLE) == false`).
"""
const INVALID_HANDLE = EntityHandle(Int32(0), UInt8(0))
Base.isvalid(h::EntityHandle) = h.id != Int32(0) && h.kind != UInt8(0)

"""
    EntityKinematics

Piecewise-linear O(1) trajectory state for an entity moving along a conveyor or spatial path.
"""
mutable struct EntityKinematics
    zone_id             :: Int
    path_length         :: Float64
    base_distance       :: Float64   # distance along path [m] at last_update_time
    current_speed       :: Float64   # current instantaneous speed [m/s] (0.0 when accumulated/stopped)
    nominal_speed       :: Float64   # nominal unblocked speed [m/s]
    last_update_time    :: Float64
    exit_event_id       :: UInt64    # FEL event ID of scheduled ProcessComplete (0 if stopped/accumulated)
    custom_pos_override :: Bool
    custom_pos          :: NTuple{3, Float64}
end

EntityKinematics(zone_id::Int, path_length::Float64, speed::Float64, t::Float64; exit_event_id::UInt64=UInt64(0)) =
    EntityKinematics(zone_id, max(0.001, path_length), 0.0, speed, speed, t, exit_event_id, false, (0.0, 0.0, 0.0))

"""
    kinematics_distance(k::EntityKinematics, t::Float64) -> Float64

Evaluate an entity's distance `[m]` along its conveyor or spatial path at time `t`,
clamped to `[0.0, k.path_length]`.
"""
@inline function kinematics_distance(k::EntityKinematics, t::Float64)::Float64
    return clamp(k.base_distance + max(0.0, t - k.last_update_time) * k.current_speed, 0.0, max(0.001, k.path_length))
end

"""
    kinematics_progress(k::EntityKinematics, t::Float64) -> Float64

Evaluate an entity's normalized fractional progress (`0.0..1.0`) along its path at time `t`.
"""
@inline function kinematics_progress(k::EntityKinematics, t::Float64)::Float64
    return clamp(kinematics_distance(k, t) / max(0.001, k.path_length), 0.0, 1.0)
end

# ── ZoneState (must be defined before SimWorld) ───────────────────────────────

"""
    ZoneState

Mutable runtime state for a single zone (DES logical process).

# Fields
- `queue_length::Int`: current number of entities waiting in queue
- `busy_servers::Int`: number of servers currently processing
- `capacity::Int`: maximum entities in system (queue + in-service)
- `num_servers::Int`: total number of parallel servers
- `last_event_time::Float64`: time of last event (for time-average stats)
- `queue::Vector{UInt64}`: pre-sized ordered list of waiting entity IDs.
- `conveyor_scratch::Vector{Tuple{UInt64, EntityKinematics, Float64}}`: pre-allocated scratch
  buffer for accumulating and indexing conveyor kinematics updates.
"""
mutable struct ZoneState
    queue_length            :: Int
    busy_servers            :: Int
    capacity                :: Int
    num_servers             :: Int
    last_event_time         :: Float64
    queue                   :: Vector{UInt64}   # pre-sized for steady-state zero-alloc ops
    # Phase 2B cached hot zone properties & runtime slots
    is_conveyor             :: Bool
    conveyor_mode           :: Symbol
    process_mode            :: Symbol
    intake_mode             :: Symbol
    path_length             :: Float64
    nominal_speed           :: Float64
    conveyor_pitch          :: Float64
    conveyor_gap            :: Float64
    conveyor_index_interval :: Float64
    infeed_held             :: Bool
    index_pulse_active      :: Bool
    feeder_retry_at         :: Float64
    accum_check_at          :: Float64
    has_custom_kinematics   :: Bool
    service_kind            :: UInt8
    service_param1          :: Float64
    service_param2          :: Int
    arrival_kind            :: UInt8
    arrival_rate_inv        :: Float64
    routing_kind            :: UInt8
    fixed_route_to          :: Int
    cached_config           :: Any
    config_capacity         :: Int
    is_simple_station       :: Bool
    fast_ready              :: Bool
    pending_arrivals        :: Set{UInt64}
    parked                  :: Vector{UInt64}
    feeder_wait             :: Vector{EntityArrival}
    wire_delays             :: Dict{Int, Float64}
    single_wire_to          :: Int
    single_wire_delay       :: Float64
    single_wire_delay_ps    :: Int64
    conveyor_scratch        :: Vector{Tuple{UInt64, EntityKinematics, Float64}}
    nominal_servers         :: Int
    is_paused               :: Bool
    paused_at               :: Float64
    in_service              :: Vector{Tuple{UInt64, Float64, UInt64}}
    preempted               :: Vector{Tuple{UInt64, Float64}}
    in_setup                :: Vector{Tuple{UInt64, Float64, UInt64}}
    preempted_setup         :: Vector{Tuple{UInt64, Float64, Symbol}}
    waiting_resource        :: Vector{UInt64}
    last_setup_family       :: Symbol
    off_shift               :: Bool
    off_shift_pending       :: Bool
    shift_capacity_scale    :: Float64
    failed_servers          :: Int
    completed_cycles        :: Int
end

ZoneState(ql::Int, bs::Int, cap::Int, ns::Int, let_t::Float64, q::Vector{UInt64}) =
    ZoneState(
        ql, bs, cap, ns, let_t, q,
        false, :free_flow, :standard, :slot_order, 5.0, 1.5, 0.5, 0.0, 1.0,
        false, false, -1.0, -1.0, false,
        0x00, 0.0, 0, 0x00, 0.0, 0x00, 0, nothing, cap, false, false,
        Set{UInt64}(), UInt64[], EntityArrival[],
        Dict{Int, Float64}(), 0, 0.0, Int64(0),
        Tuple{UInt64, EntityKinematics, Float64}[],
        ns, false, -1.0,
        Tuple{UInt64, Float64, UInt64}[],
        Tuple{UInt64, Float64}[],
        Tuple{UInt64, Float64, UInt64}[],
        Tuple{UInt64, Float64, Symbol}[],
        UInt64[],
        Symbol(""), false, false, 1.0, 0, 0,
    )

"""
    ZoneState(; capacity, num_servers) -> ZoneState

Create a fresh zone state with empty pre-sized queue and idle servers.
"""
ZoneState(; capacity::Int = typemax(Int), num_servers::Int = 1) =
    ZoneState(0, 0, capacity, num_servers, 0.0, sizehint!(UInt64[], 64))

"""
    PortDescriptor

Metadata for a strictly directional port (`:in` or `:out`) on a scene entity.
"""
struct PortDescriptor
    name        :: Symbol
    direction   :: Symbol   # strictly :in or :out
    domain      :: Symbol   # :flow, :signal, :event, :metric
    cardinality :: Symbol   # :single or :multi
end

"""
    PortWireLink

Represents one connected wire on a port at 1-based slot index `slot`.
"""
struct PortWireLink
    slot        :: Int
    peer_handle :: EntityHandle
    peer_port   :: Symbol
    wire_id     :: String
    weight      :: Float64
end

"""
    PortDirectory

Pre-indexed topology and port-connection lookup tables for O(1) scripting and runtime queries.
"""
mutable struct PortDirectory
    name_to_handle      :: Dict{String, EntityHandle}
    handle_to_name      :: Dict{EntityHandle, String}
    handle_to_zone      :: Dict{EntityHandle, Int}
    zone_to_handle      :: Dict{Int, EntityHandle}
    handle_to_kind      :: Dict{EntityHandle, Symbol}
    by_kind             :: Dict{Symbol, Vector{EntityHandle}}
    by_group            :: Dict{Symbol, Vector{EntityHandle}}
    ports               :: Dict{EntityHandle, Vector{PortDescriptor}}
    wires               :: Dict{Tuple{EntityHandle, Symbol}, Vector{PortWireLink}}
    round_robin_cursors :: Dict{Tuple{EntityHandle, Symbol}, Int}
end

PortDirectory() = PortDirectory(
    Dict{String, EntityHandle}(),
    Dict{EntityHandle, String}(),
    Dict{EntityHandle, Int}(),
    Dict{Int, EntityHandle}(),
    Dict{EntityHandle, Symbol}(),
    Dict{Symbol, Vector{EntityHandle}}(),
    Dict{Symbol, Vector{EntityHandle}}(),
    Dict{EntityHandle, Vector{PortDescriptor}}(),
    Dict{Tuple{EntityHandle, Symbol}, Vector{PortWireLink}}(),
    Dict{Tuple{EntityHandle, Symbol}, Int}(),
)

"""
    UserTelemetryStore

Stores user-emitted counters, gauges, time-series, histograms, tallies, and trace logs.
"""
mutable struct UserTelemetryStore
    counters   :: Dict{Symbol, Int64}
    gauges     :: Dict{Symbol, Float64}
    timeseries :: Dict{Symbol, Vector{Tuple{Float64, Float64}}}
    histograms :: Dict{Symbol, Vector{Float64}}
    tally_sums :: Dict{Symbol, Tuple{Float64, Int64}}
    logs       :: Vector{Tuple{Float64, String, String}}
end

UserTelemetryStore() = UserTelemetryStore(
    Dict{Symbol, Int64}(),
    Dict{Symbol, Float64}(),
    Dict{Symbol, Vector{Tuple{Float64, Float64}}}(),
    Dict{Symbol, Vector{Float64}}(),
    Dict{Symbol, Tuple{Float64, Int64}}(),
    Tuple{Float64, String, String}[],
)

# ── DirectEntityTable (O(1) L2-resident slot map with overflow Dict fallback) ──

const _ENTITY_SLOT_BITS = 12
const _ENTITY_SLOT_SIZE = 1 << _ENTITY_SLOT_BITS
const _ENTITY_SLOT_MASK = UInt64(_ENTITY_SLOT_SIZE - 1)

struct _EntityTableMissing end
const _ENTITY_TABLE_MISSING = _EntityTableMissing()

@inline function _entity_slot_index(uid::UInt64)::Int
    mixed = (uid & UInt64(0x000FFFFF)) ⊻ ((uid >> 20) * UInt64(257))
    return Int(mixed & _ENTITY_SLOT_MASK) + 1
end

"""
    DirectEntityTable{V} <: AbstractDict{UInt64, V}

Contiguous direct-mapped entity table indexed by a mixed 12-bit slot (`4096` slots,
fitting inside L2 cache) with a secondary `overflow::Dict{UInt64, V}` for hash collisions
or concurrent populations above 4096. Eliminates `Dict` hashing on the `des_agents` and
`entry_times` hot paths.
"""
mutable struct DirectEntityTable{V} <: AbstractDict{UInt64, V}
    keys     :: Vector{UInt64}
    vals     :: Vector{V}
    count    :: Int
    min_slot :: Int
    max_slot :: Int
    overflow :: Dict{UInt64, V}
end

function DirectEntityTable{V}() where {V}
    return DirectEntityTable{V}(
        zeros(UInt64, _ENTITY_SLOT_SIZE),
        Vector{V}(undef, _ENTITY_SLOT_SIZE),
        0,
        _ENTITY_SLOT_SIZE + 1,
        0,
        Dict{UInt64, V}(),
    )
end

@inline Base.length(t::DirectEntityTable)::Int  = t.count
@inline Base.isempty(t::DirectEntityTable)::Bool = (t.count == 0)

function Base.empty!(t::DirectEntityTable)
    if t.count > 0
        if t.min_slot <= t.max_slot
            fill!(view(t.keys, t.min_slot:t.max_slot), UInt64(0))
        end
        !isempty(t.overflow) && empty!(t.overflow)
        t.count = 0
        t.min_slot = _ENTITY_SLOT_SIZE + 1
        t.max_slot = 0
    end
    return t
end

Base.empty(::DirectEntityTable{V}, ::Type{K}=UInt64, ::Type{W}=V) where {V,K,W} =
    K === UInt64 ? DirectEntityTable{W}() : Dict{K, W}()

@inline function Base.haskey(t::DirectEntityTable, uid::UInt64)::Bool
    uid == UInt64(0) && return haskey(t.overflow, uid)
    slot = _entity_slot_index(uid)
    @inbounds k = t.keys[slot]
    k == uid && return true
    isempty(t.overflow) && return false
    return haskey(t.overflow, uid)
end
@inline Base.haskey(t::DirectEntityTable, k::Integer)::Bool = haskey(t, UInt64(k))

@inline function Base.get(t::DirectEntityTable{V}, uid::UInt64, default) where {V}
    uid == UInt64(0) && return get(t.overflow, uid, default)
    slot = _entity_slot_index(uid)
    @inbounds k = t.keys[slot]
    if k == uid
        return @inbounds t.vals[slot]
    end
    isempty(t.overflow) && return default
    return get(t.overflow, uid, default)
end
@inline Base.get(t::DirectEntityTable, k::Integer, default) = get(t, UInt64(k), default)

@inline function Base.getindex(t::DirectEntityTable{V}, uid::UInt64)::V where {V}
    uid == UInt64(0) && return t.overflow[uid]
    slot = _entity_slot_index(uid)
    @inbounds k = t.keys[slot]
    if k == uid
        return @inbounds t.vals[slot]
    end
    !isempty(t.overflow) && haskey(t.overflow, uid) && return t.overflow[uid]
    throw(KeyError(uid))
end
@inline Base.getindex(t::DirectEntityTable, k::Integer) = getindex(t, UInt64(k))

@inline function Base.setindex!(t::DirectEntityTable{V}, val, uid::UInt64) where {V}
    v = convert(V, val)
    if uid == UInt64(0)
        had = haskey(t.overflow, uid)
        t.overflow[uid] = v
        !had && (t.count += 1)
        return t
    end
    slot = _entity_slot_index(uid)
    @inbounds k = t.keys[slot]
    if k == uid
        @inbounds t.vals[slot] = v
        return t
    elseif k == UInt64(0)
        if !isempty(t.overflow) && haskey(t.overflow, uid)
            delete!(t.overflow, uid)
            t.count -= 1
        end
        @inbounds t.keys[slot] = uid
        @inbounds t.vals[slot] = v
        t.count += 1
        slot < t.min_slot && (t.min_slot = slot)
        slot > t.max_slot && (t.max_slot = slot)
        return t
    else
        had = haskey(t.overflow, uid)
        t.overflow[uid] = v
        !had && (t.count += 1)
        return t
    end
end
@inline Base.setindex!(t::DirectEntityTable, val, k::Integer) = setindex!(t, val, UInt64(k))

function Base.get!(f::Function, t::DirectEntityTable{V}, uid::UInt64) where {V}
    existing = get(t, uid, _ENTITY_TABLE_MISSING)
    existing !== _ENTITY_TABLE_MISSING && return existing
    val = convert(V, f())
    t[uid] = val
    return val
end

function Base.get!(t::DirectEntityTable{V}, uid::UInt64, default) where {V}
    existing = get(t, uid, _ENTITY_TABLE_MISSING)
    existing !== _ENTITY_TABLE_MISSING && return existing
    val = convert(V, default)
    t[uid] = val
    return val
end

"""
    record_first_entry_time!(t::DirectEntityTable{Float64}, uid::UInt64, time_val::Float64) -> Bool

Insert `uid => time_val` only if `uid` has not already been recorded in `t` (preserving
initial system entry timestamps for exact sojourn time calculation). Returns `true` if inserted.
"""
@inline function record_first_entry_time!(t::DirectEntityTable{Float64}, uid::UInt64, time_val::Float64)::Bool
    if uid != UInt64(0)
        slot = _entity_slot_index(uid)
        @inbounds k = t.keys[slot]
        if k == uid
            return false
        elseif k == UInt64(0)
            if !isempty(t.overflow) && haskey(t.overflow, uid)
                return false
            end
            @inbounds t.keys[slot] = uid
            @inbounds t.vals[slot] = time_val
            t.count += 1
            slot < t.min_slot && (t.min_slot = slot)
            slot > t.max_slot && (t.max_slot = slot)
            return true
        end
    end
    haskey(t.overflow, uid) && return false
    t.overflow[uid] = time_val
    t.count += 1
    return true
end

@inline function Base.delete!(t::DirectEntityTable, uid::UInt64)
    if uid != UInt64(0)
        slot = _entity_slot_index(uid)
        @inbounds k = t.keys[slot]
        if k == uid
            @inbounds t.keys[slot] = UInt64(0)
            t.count -= 1
            if t.count == 0
                t.min_slot = _ENTITY_SLOT_SIZE + 1
                t.max_slot = 0
            end
            return t
        end
    end
    if !isempty(t.overflow)
        old_len = length(t.overflow)
        delete!(t.overflow, uid)
        if length(t.overflow) < old_len
            t.count -= 1
            if t.count == 0
                t.min_slot = _ENTITY_SLOT_SIZE + 1
                t.max_slot = 0
            end
        end
    end
    return t
end
@inline Base.delete!(t::DirectEntityTable, k::Integer) = delete!(t, UInt64(k))

@inline function Base.pop!(t::DirectEntityTable{V}, uid::UInt64)::V where {V}
    res = pop!(t, uid, _ENTITY_TABLE_MISSING)
    res === _ENTITY_TABLE_MISSING && throw(KeyError(uid))
    return res::V
end

@inline function Base.pop!(t::DirectEntityTable{V}, uid::UInt64, default) where {V}
    if uid != UInt64(0)
        slot = _entity_slot_index(uid)
        @inbounds k = t.keys[slot]
        if k == uid
            v = @inbounds t.vals[slot]
            @inbounds t.keys[slot] = UInt64(0)
            t.count -= 1
            if t.count == 0
                t.min_slot = _ENTITY_SLOT_SIZE + 1
                t.max_slot = 0
            end
            return v
        end
    end
    if !isempty(t.overflow)
        res = pop!(t.overflow, uid, _ENTITY_TABLE_MISSING)
        if res !== _ENTITY_TABLE_MISSING
            t.count -= 1
            if t.count == 0
                t.min_slot = _ENTITY_SLOT_SIZE + 1
                t.max_slot = 0
            end
            return res::V
        end
    end
    return default
end
@inline Base.pop!(t::DirectEntityTable, k::Integer, default) = pop!(t, UInt64(k), default)

@inline function Base.iterate(t::DirectEntityTable{V}) where {V}
    t.count == 0 && return nothing
    return iterate(t, t.min_slot)
end

@inline function Base.iterate(t::DirectEntityTable{V}, idx::Int) where {V}
    keys = t.keys
    vals = t.vals
    max_s = t.max_slot
    while idx <= max_s
        k = @inbounds keys[idx]
        if k != UInt64(0)
            return ((k => (@inbounds vals[idx])), idx + 1)
        end
        idx += 1
    end
    isempty(t.overflow) && return nothing
    res = iterate(t.overflow)
    res === nothing && return nothing
    return (res[1], (:ov, res[2]))
end

@inline function Base.iterate(t::DirectEntityTable{V}, st::Tuple{Symbol, Any}) where {V}
    res = iterate(t.overflow, st[2])
    res === nothing && return nothing
    return (res[1], (:ov, res[2]))
end

# ── SimWorld ──────────────────────────────────────────────────────────────────

# ── Wave 3: shared resources, shifts & verification records ──────────────────

"""
    ResourcePool

Named shared capacity pool (non-zone) for `seize_resource!` / `release_resource!` hooks.
"""
mutable struct ResourcePool
    name     :: Symbol
    capacity :: Int
    in_use   :: Int
    holders  :: Dict{UInt64, Int}
end
ResourcePool(name::Symbol, capacity::Integer) = ResourcePool(name, Int(capacity), 0, Dict{UInt64, Int}())

"""Interval `[start_s, end_s)` of a shift schedule with optional capacity scale and label."""
struct ShiftWindow
    start_s        :: Float64
    end_s          :: Float64
    capacity_scale :: Float64
    kind           :: Symbol
    label          :: String
end

ShiftWindow(start_s::Real, end_s::Real; capacity_scale::Real=1.0, kind::Symbol=:work, label::AbstractString="") =
    ShiftWindow(Float64(start_s), Float64(end_s), max(0.0, Float64(capacity_scale)), kind, String(label))

"""
    ShiftSchedule

Repeating (`cycle_length > 0`) or one-shot (`cycle_length <= 0`) calendar schedule
with cyclic/one-shot intervals, optional start offset, capacity scaling, interruption policy,
and exception windows (holidays / planned shutdowns).
"""
struct ShiftSchedule
    name                :: Symbol
    cycle_length        :: Float64
    windows             :: Vector{ShiftWindow}
    start_offset_s      :: Float64
    interruption_policy :: InterruptionPolicy
    exceptions          :: Vector{ShiftWindow}
end

ShiftSchedule(name::Symbol, cycle_length::Real, windows::Vector{ShiftWindow};
              start_offset_s::Real=0.0,
              interruption_policy::InterruptionPolicy=INTERRUPT_FINISH_CURRENT,
              exceptions::Vector{ShiftWindow}=ShiftWindow[]) =
    ShiftSchedule(name, Float64(cycle_length), windows, Float64(start_offset_s), interruption_policy, exceptions)

"""
    evaluate_shift_at(sched::ShiftSchedule, t::Float64)
        -> (active::Bool, scale::Float64, kind::Symbol, label::String, next_change_t::Float64)

Evaluate a shift schedule at simulation time `t` and return the current shift state plus
the exact timestamp `next_change_t` (`Inf` if no future boundary exists). Zero-allocation.
"""
function evaluate_shift_at(sched::ShiftSchedule, t::Float64)
    # 1. Check absolute-time exception windows first (holidays, planned maintenance, overtime)
    next_exc_start = Inf
    for ex in sched.exceptions
        if t >= ex.start_s && t < ex.end_s
            return (ex.capacity_scale > 0.0, ex.capacity_scale, ex.kind, ex.label, ex.end_s)
        elseif ex.start_s > t && ex.start_s < next_exc_start
            next_exc_start = ex.start_s
        end
    end

    # 2. Evaluate base cyclic or one-shot windows
    cl = sched.cycle_length
    active = false
    scale = 0.0
    kind = :off
    label = ""
    next_base_t = Inf

    if cl <= 0.0
        if isempty(sched.windows)
            return (true, 1.0, :work, "", next_exc_start)
        end
        for w in sched.windows
            if t >= w.start_s && t < w.end_s
                active = w.capacity_scale > 0.0
                scale = w.capacity_scale
                kind = w.kind
                label = w.label
                next_base_t = min(next_base_t, w.end_s)
            elseif w.start_s > t
                next_base_t = min(next_base_t, w.start_s)
            end
        end
        return (active, scale, kind, label, min(next_base_t, next_exc_start))
    end

    if isempty(sched.windows)
        return (true, 1.0, :work, "", next_exc_start)
    end

    tc = mod(t + sched.start_offset_s, cl)
    min_dt = Inf
    for w in sched.windows
        ws = mod(w.start_s, cl)
        we = w.end_s
        span = we - w.start_s
        if span >= cl
            active = w.capacity_scale > 0.0
            scale = w.capacity_scale
            kind = w.kind
            label = w.label
        elseif we <= cl
            if tc >= w.start_s && tc < we
                active = w.capacity_scale > 0.0
                scale = w.capacity_scale
                kind = w.kind
                label = w.label
            end
        else
            # Midnight-crossing cyclic interval: [ws, cl) union [0, mod(we, cl))
            we_mod = mod(we, cl)
            if tc >= ws || tc < we_mod
                active = w.capacity_scale > 0.0
                scale = w.capacity_scale
                kind = w.kind
                label = w.label
            end
        end
        ds = mod(ws - tc, cl)
        ds > 1e-12 && (min_dt = min(min_dt, ds))
        de = mod(we - tc, cl)
        de > 1e-12 && (min_dt = min(min_dt, de))
    end
    next_base_t = isfinite(min_dt) ? (t + min_dt) : Inf
    return (active, scale, kind, label, min(next_base_t, next_exc_start))
end

mutable struct VerificationInvariantRecord
    name         :: Symbol
    passed       :: Bool
    pass_count   :: Int
    fail_count   :: Int
    last_t       :: Float64
    last_message :: String
end

mutable struct VerificationMilestoneRecord
    name   :: Symbol
    t      :: Float64
    value  :: Any
    passed :: Bool
    note   :: String
end

"""
    AbstractWorldExtension

Abstract supertype for modular domain extensions stored inside `SimWorld.extensions`.
Allows downstream packages and extensions to attach
typed state without bloating or breaking the core `SimWorld` kernel layout.
"""
abstract type AbstractWorldExtension end

struct _LegacyDomainStore <: AbstractWorldExtension
    crowd_agents    :: Dict{UInt64, CrowdAgent}
    fluid_particles :: Dict{UInt64, FluidParticle}
    obstacles       :: Dict{UInt64, CrowdObstacle}
end
_LegacyDomainStore() = _LegacyDomainStore(
    Dict{UInt64, CrowdAgent}(),
    Dict{UInt64, FluidParticle}(),
    Dict{UInt64, CrowdObstacle}(),
)

"""
    SimWorld

The simulation world — holds all entity state for a single simulation run.

Uses `DirectEntityTable` and dense zone vectors (`zone_states_vec`, `zone_stats_vec`,
`zone_rngs_vec`, `zone_event_seqs_vec`, `zone_entity_seqs_vec`) for O(1) array-indexed
hot paths, an isolated `event_ctx::EventContext`, and typed `extensions` slots
(`AbstractWorldExtension`) for modular domain extensions.
"""
mutable struct SimWorld
    _next_entity_id        :: Threads.Atomic{UInt64}
    des_agents             :: DirectEntityTable{DESAgent}
    zone_states            :: Dict{Int, ZoneState}
    stats                  :: SimStats
    zone_stats             :: Dict{Int, SimStats}                      # per-zone stats
    entry_times            :: DirectEntityTable{Float64}               # system entry time per entity
    join_barriers          :: Dict{UInt64, Tuple{Int,Int,Float64}}     # parent → (total,done,t_entry)
    sub_entity_map         :: Dict{UInt64, UInt64}                     # sub_id → parent_id
    time                   :: Float64
    entity_attributes      :: Dict{UInt64, Dict{String, Any}}
    entity_visuals         :: Dict{UInt64, Dict{String, Any}}
    entity_route_overrides :: Dict{UInt64, Int}
    zone_attributes        :: Dict{Int, Dict{String, Any}}
    entity_kinematics      :: Dict{UInt64, EntityKinematics}
    port_directory         :: PortDirectory
    user_telemetry         :: UserTelemetryStore
    containment_parent     :: Dict{EntityHandle, EntityHandle}
    containment_children   :: Dict{EntityHandle, Vector{EntityHandle}}
    zone_signals           :: Dict{Tuple{Int, Symbol}, Any}
    last_processed_attrs   :: Dict{Int, Dict{String, Any}}
    zone_paused            :: Dict{Int, Tuple{Bool, Int}}
    zone_service_override  :: Dict{Tuple{Int, UInt64}, Float64}
    zone_setup_time        :: Dict{Tuple{Int, UInt64}, Float64}
    active_user_events     :: Dict{Int, Set{UInt64}}
    entity_type_templates  :: Dict{Symbol, Dict{String, Any}}
    carrier_cargo              :: Dict{UInt64, Vector{UInt64}}
    cargo_carrier              :: Dict{UInt64, UInt64}
    token_bindings             :: Dict{UInt64, String}
    active_loading             :: Dict{UInt64, Tuple{UInt64, Int, Float64}}
    master_seed                :: UInt64
    use_zone_rngs              :: Bool
    zone_rngs                  :: Dict{Int, Xoshiro}
    zone_event_seqs            :: Dict{Int, UInt64}
    zone_entity_seqs           :: Dict{Int, UInt64}
    use_partitioned_entity_ids :: Bool
    # Phase 2B dense zone lookup vectors
    zone_states_vec            :: Vector{Union{Nothing, ZoneState}}
    zone_stats_vec             :: Vector{Union{Nothing, SimStats}}
    system_zone_stats          :: Union{Nothing, SimStats}
    prio0_zone_stats           :: Union{Nothing, SimStats}
    zone_rngs_vec              :: Vector{Union{Nothing, Xoshiro}}
    zone_event_seqs_vec        :: Vector{UInt64}
    zone_entity_seqs_vec       :: Vector{UInt64}
    has_conveyor_zones         :: Bool
    total_parked_count         :: Int
    # Sub-Phase 4C: Fluid controls & command queue
    fluid_commands             :: Vector{FluidCommand}
    control_network            :: Union{Nothing, ControlNetwork}
    join_final_zones           :: Dict{UInt64, Int}
    # Wave 1 (M-07): Held entities, crowd/visual FX command queues, hook diagnostics & live query bridges
    held_entities              :: Dict{UInt64, Int}
    crowd_commands             :: Vector{HookCommand}
    visual_fx_commands         :: Vector{HookCommand}
    hook_errors                :: Vector{Dict{String, Any}}
    fluid_query_fn             :: Any
    crowd_query_fn             :: Any
    # Wave 3: model-level stores backing :tables/:globals/:random/:resources/:shifts/:verification
    tables                     :: Dict{String, SimTable}
    globals                    :: Dict{Symbol, Any}
    rng_streams                :: Dict{Symbol, Xoshiro}
    resource_pools             :: Dict{Symbol, ResourcePool}
    shift_schedules            :: Dict{Symbol, ShiftSchedule}
    verification_invariants    :: Dict{Symbol, VerificationInvariantRecord}
    verification_milestones    :: Dict{Symbol, VerificationMilestoneRecord}
    manifest_queues            :: Dict{Symbol, Vector{Tuple{Float64, Any}}}
    # SC1.1 + SC1.2: Scoped event context & modular domain extensions
    event_ctx                  :: EventContext
    extensions                 :: Dict{DataType, AbstractWorldExtension}
    # Hot-path runtime caches (internal)
    _configs_synced_ref        :: Any
    _shared_entity_ids         :: Bool
    _fast_loop_ready           :: Bool
end

"""
    SimWorld(; seed::Integer = 42, use_zone_rngs::Bool = false, use_partitioned_entity_ids::Bool = false) -> SimWorld

Create an empty simulation world with no entities.
"""
function SimWorld(; seed::Integer = 42, use_zone_rngs::Bool = false, use_partitioned_entity_ids::Bool = false)
    SimWorld(
        Threads.Atomic{UInt64}(0),
        DirectEntityTable{DESAgent}(),
        Dict{Int, ZoneState}(),
        SimStats(),
        Dict{Int, SimStats}(),
        DirectEntityTable{Float64}(),
        Dict{UInt64, Tuple{Int,Int,Float64}}(),
        Dict{UInt64, UInt64}(),
        0.0,
        Dict{UInt64, Dict{String, Any}}(),
        Dict{UInt64, Dict{String, Any}}(),
        Dict{UInt64, Int}(),
        Dict{Int, Dict{String, Any}}(),
        Dict{UInt64, EntityKinematics}(),
        PortDirectory(),
        UserTelemetryStore(),
        Dict{EntityHandle, EntityHandle}(),
        Dict{EntityHandle, Vector{EntityHandle}}(),
        Dict{Tuple{Int, Symbol}, Any}(),
        Dict{Int, Dict{String, Any}}(),
        Dict{Int, Tuple{Bool, Int}}(),
        Dict{Tuple{Int, UInt64}, Float64}(),
        Dict{Tuple{Int, UInt64}, Float64}(),
        Dict{Int, Set{UInt64}}(),
        Dict{Symbol, Dict{String, Any}}(),
        Dict{UInt64, Vector{UInt64}}(),
        Dict{UInt64, UInt64}(),
        Dict{UInt64, String}(),
        Dict{UInt64, Tuple{UInt64, Int, Float64}}(),
        UInt64(seed),
        use_zone_rngs,
        Dict{Int, Xoshiro}(),
        Dict{Int, UInt64}(),
        Dict{Int, UInt64}(),
        use_partitioned_entity_ids,
        Union{Nothing, ZoneState}[],
        Union{Nothing, SimStats}[],
        nothing,
        nothing,
        Union{Nothing, Xoshiro}[],
        UInt64[],
        UInt64[],
        false,
        0,
        FluidCommand[],
        nothing,
        Dict{UInt64, Int}(),
        Dict{UInt64, Int}(),
        HookCommand[],
        HookCommand[],
        Dict{String, Any}[],
        nothing,
        nothing,
        Dict{String, SimTable}(),
        Dict{Symbol, Any}(),
        Dict{Symbol, Xoshiro}(),
        Dict{Symbol, ResourcePool}(),
        Dict{Symbol, ShiftSchedule}(),
        Dict{Symbol, VerificationInvariantRecord}(),
        Dict{Symbol, VerificationMilestoneRecord}(),
        Dict{Symbol, Vector{Tuple{Float64, Any}}}(),
        EventContext(),
        Dict{DataType, AbstractWorldExtension}(),
        nothing,
        false,
        false,
    )
end

@inline function _legacy_store_or_nothing(w::SimWorld)::Union{Nothing, _LegacyDomainStore}
    exts = getfield(w, :extensions)
    isempty(exts) && return nothing
    return get(exts, _LegacyDomainStore, nothing)
end

@inline function _legacy_store!(w::SimWorld)::_LegacyDomainStore
    exts = getfield(w, :extensions)
    ext = get(exts, _LegacyDomainStore, nothing)
    ext !== nothing && return ext::_LegacyDomainStore
    store = _LegacyDomainStore()
    exts[_LegacyDomainStore] = store
    return store
end

"""
    set_extension!(world::SimWorld, ext::AbstractWorldExtension) -> ext

Attach or replace a typed domain extension `ext` on `world`.
"""
function set_extension!(w::SimWorld, ext::T)::T where {T<:AbstractWorldExtension}
    getfield(w, :extensions)[T] = ext
    return ext
end

"""
    get_extension(world::SimWorld, ::Type{T}) -> Union{T, Nothing}

Retrieve extension `T` from `world`, or `nothing` if not attached.
"""
@inline function get_extension(w::SimWorld, ::Type{T})::Union{T, Nothing} where {T<:AbstractWorldExtension}
    exts = getfield(w, :extensions)
    isempty(exts) && return nothing
    ext = get(exts, T, nothing)
    return ext === nothing ? nothing : ext::T
end

"""
    get_extension!(ctor, world::SimWorld, ::Type{T}) -> T

Retrieve extension `T` from `world`, constructing and storing `ctor()` on first access.
"""
@inline function get_extension!(ctor::F, w::SimWorld, ::Type{T})::T where {F, T<:AbstractWorldExtension}
    exts = getfield(w, :extensions)
    ext = get(exts, T, nothing)
    ext !== nothing && return ext::T
    val = ctor()::T
    exts[T] = val
    return val
end

"""
    has_extension(world::SimWorld, ::Type{T}) -> Bool

Return `true` if `world` currently has an attached extension of type `T`.
"""
@inline has_extension(w::SimWorld, ::Type{T}) where {T<:AbstractWorldExtension} =
    haskey(getfield(w, :extensions), T)

"""
    delete_extension!(world::SimWorld, ::Type{T}) -> Bool

Remove extension `T` from `world` if present, returning `true` if deleted.
"""
function delete_extension!(w::SimWorld, ::Type{T})::Bool where {T<:AbstractWorldExtension}
    exts = getfield(w, :extensions)
    haskey(exts, T) || return false
    delete!(exts, T)
    return true
end

@inline function Base.getproperty(w::SimWorld, s::Symbol)
    if s === :crowd_agents
        return _legacy_store!(w).crowd_agents
    elseif s === :fluid_particles
        return _legacy_store!(w).fluid_particles
    elseif s === :obstacles
        return _legacy_store!(w).obstacles
    end
    return getfield(w, s)
end

@inline Base.setproperty!(w::SimWorld, s::Symbol, val) = setfield!(w, s, val)
Base.propertynames(w::SimWorld) = (fieldnames(SimWorld)..., :crowd_agents, :fluid_particles, :obstacles)

# Scoped EventContext forwarders on SimWorld
@inline next_event_id!(w::SimWorld) = next_event_id!(w.event_ctx)
@inline cancel!(w::SimWorld, id::UInt64) = cancel!(w.event_ctx, id)
@inline is_cancelled(w::SimWorld, id::UInt64) = is_cancelled(w.event_ctx, id)

@inline function _ensure_zone_vec_capacity!(world::SimWorld, zone_id::Int)
    zone_id > 0 || return nothing
    old_len = length(world.zone_states_vec)
    zone_id <= old_len && return nothing
    new_len = max(zone_id, max(16, old_len * 2))
    resize!(world.zone_states_vec, new_len)
    resize!(world.zone_stats_vec, new_len)
    resize!(world.zone_rngs_vec, new_len)
    resize!(world.zone_event_seqs_vec, new_len)
    resize!(world.zone_entity_seqs_vec, new_len)
    @inbounds for i in (old_len + 1):new_len
        world.zone_states_vec[i] = nothing
        world.zone_stats_vec[i] = nothing
        world.zone_rngs_vec[i] = nothing
        world.zone_event_seqs_vec[i] = UInt64(0)
        world.zone_entity_seqs_vec[i] = UInt64(0)
    end
    return nothing
end

# ── Entity ID & Per-Zone RNG / Sequence Management ────────────────────────────

@inline function _atomic_inc_unshared!(a::Threads.Atomic{UInt64})::UInt64
    @static if VERSION >= v"1.13.0-DEV"
        v = (@atomic :monotonic a.value) + UInt64(1)
        @atomic :monotonic a.value = v
        return v
    else
        v = a.value + UInt64(1)
        a.value = v
        return v
    end
end

"""
    new_entity_id!(world, zone_id = 0) -> UInt64

Generate and return a new unique entity ID.
When `world.use_partitioned_entity_ids == true` and `zone_id > 0`, generates a
partition-local deterministic ID `((zone_id & 0x03FF) << 20) | (seq & 0x000FFFFF)`
that fits inside positive `Int32` (`EntityHandle` compatible) and is 100% invariant
to thread scheduling across SubModels.
"""
@inline function new_entity_id!(world::SimWorld, zone_id::Int = 0)::UInt64
    if world.use_partitioned_entity_ids && zone_id > 0
        if zone_id <= length(world.zone_entity_seqs_vec)
            seq = (@inbounds world.zone_entity_seqs_vec[zone_id]) + UInt64(1)
            @inbounds world.zone_entity_seqs_vec[zone_id] = seq
            return ((UInt64(zone_id & 0x03FF)) << 20) | (seq & UInt64(0x000FFFFF))
        end
        _ensure_zone_vec_capacity!(world, zone_id)
        seq = get(world.zone_entity_seqs, zone_id, UInt64(0)) + UInt64(1)
        world.zone_entity_seqs[zone_id] = seq
        @inbounds world.zone_entity_seqs_vec[zone_id] = seq
        return ((UInt64(zone_id & 0x03FF)) << 20) | (seq & UInt64(0x000FFFFF))
    end
    if !world._shared_entity_ids
        return _atomic_inc_unshared!(world._next_entity_id)
    end
    return Threads.atomic_add!(world._next_entity_id, UInt64(1)) + UInt64(1)
end

"""
    enable_zone_rngs!(world::SimWorld; seed::Integer = world.master_seed, partitioned_entity_ids::Bool = false) -> SimWorld

Enable deterministic per-zone `Xoshiro` RNG streams seeded by `hash(UInt64(seed), UInt64(zone_id))`.
Re-seeds all currently registered zones and clears per-zone sequence counters.
"""
function enable_zone_rngs!(world::SimWorld; seed::Integer = world.master_seed, partitioned_entity_ids::Bool = false)
    world.master_seed = UInt64(seed)
    world.use_zone_rngs = true
    world.use_partitioned_entity_ids = partitioned_entity_ids
    empty!(world.zone_rngs)
    empty!(world.zone_event_seqs)
    empty!(world.zone_entity_seqs)
    fill!(world.zone_rngs_vec, nothing)
    fill!(world.zone_event_seqs_vec, UInt64(0))
    fill!(world.zone_entity_seqs_vec, UInt64(0))
    for zid in keys(world.zone_states)
        rng = Xoshiro(hash(world.master_seed, UInt64(zid)))
        world.zone_rngs[zid] = rng
        world.zone_event_seqs[zid] = UInt64(0)
        world.zone_entity_seqs[zid] = UInt64(0)
        if zid > 0
            _ensure_zone_vec_capacity!(world, zid)
            @inbounds world.zone_rngs_vec[zid] = rng
            @inbounds world.zone_event_seqs_vec[zid] = UInt64(0)
            @inbounds world.zone_entity_seqs_vec[zid] = UInt64(0)
        end
    end
    return world
end

"""
    disable_zone_rngs!(world::SimWorld) -> SimWorld

Disable per-zone RNG override so callers fall back to their passed-in `rng`.
"""
function disable_zone_rngs!(world::SimWorld)
    world.use_zone_rngs = false
    world.use_partitioned_entity_ids = false
    return world
end

"""
    get_zone_rng(world::SimWorld, zone_id::Int, fallback_rng::AbstractRNG) -> AbstractRNG
    get_zone_rng(world::SimWorld, zone_id::Int) -> Xoshiro

Return the deterministic `Xoshiro` RNG stream for `zone_id` when `world.use_zone_rngs == true`
and `zone_id > 0`, or `fallback_rng` otherwise.
"""
@inline function get_zone_rng(world::SimWorld, zone_id::Int, fallback_rng::AbstractRNG)::AbstractRNG
    if world.use_zone_rngs && zone_id > 0
        if zone_id <= length(world.zone_rngs_vec)
            r = @inbounds world.zone_rngs_vec[zone_id]
            r !== nothing && return r
        end
        r = get!(world.zone_rngs, zone_id) do
            Xoshiro(hash(world.master_seed, UInt64(zone_id)))
        end
        _ensure_zone_vec_capacity!(world, zone_id)
        @inbounds world.zone_rngs_vec[zone_id] = r
        return r
    end
    return fallback_rng
end

@inline function get_zone_rng(world::SimWorld, zone_id::Int)::Xoshiro
    if zone_id > 0 && zone_id <= length(world.zone_rngs_vec)
        r = @inbounds world.zone_rngs_vec[zone_id]
        r !== nothing && return r
    end
    r = get!(world.zone_rngs, zone_id) do
        Xoshiro(hash(world.master_seed, UInt64(zone_id)))
    end
    if zone_id > 0
        _ensure_zone_vec_capacity!(world, zone_id)
        @inbounds world.zone_rngs_vec[zone_id] = r
    end
    return r
end

"""
    next_zone_event_seq!(world::SimWorld, zone_id::Int) -> UInt64

Increment and return the monotonic event sequence counter for `zone_id`.
"""
@inline function next_zone_event_seq!(world::SimWorld, zone_id::Int)::UInt64
    if zone_id > 0 && zone_id <= length(world.zone_event_seqs_vec)
        seq = (@inbounds world.zone_event_seqs_vec[zone_id]) + UInt64(1)
        @inbounds world.zone_event_seqs_vec[zone_id] = seq
        return seq
    end
    seq = get(world.zone_event_seqs, zone_id, UInt64(0)) + UInt64(1)
    world.zone_event_seqs[zone_id] = seq
    if zone_id > 0
        _ensure_zone_vec_capacity!(world, zone_id)
        @inbounds world.zone_event_seqs_vec[zone_id] = seq
    end
    return seq
end

# ── Entity add / remove ────────────────────────────────────────────────────────

"""
    add_des_agent!(world, id, agent) -> world

Add a DES agent (customer/package/patient) to the world.
"""
@inline function add_des_agent!(world::SimWorld, id::UInt64, agent::DESAgent)
    world.des_agents[id] = agent
    return world
end

"""
    add_crowd_agent!(world, agent) -> UInt64

Add a crowd agent to the world, auto-assigning a new entity ID.
Returns the assigned ID.
"""
function add_crowd_agent!(world::SimWorld, agent::CrowdAgent)
    id = new_entity_id!(world)
    world.crowd_agents[id] = agent
    return id
end

"""
    add_crowd_agent!(world, id, agent) -> world

Add a crowd agent with an explicit entity ID.
"""
function add_crowd_agent!(world::SimWorld, id::UInt64, agent::CrowdAgent)
    world.crowd_agents[id] = agent
    return world
end

"""
    add_fluid_particle!(world, particle) -> UInt64

Add a fluid particle to the world, auto-assigning a new entity ID.
"""
function add_fluid_particle!(world::SimWorld, particle::FluidParticle)
    id = new_entity_id!(world)
    world.fluid_particles[id] = particle
    return id
end

"""
    add_obstacle!(world, obstacle) -> UInt64

Add a wall/obstacle to the world, auto-assigning a new entity ID.
"""
function add_obstacle!(world::SimWorld, obstacle::CrowdObstacle)
    id = new_entity_id!(world)
    world.obstacles[id] = obstacle
    return id
end

"""
    remove_des_agent!(world, id)

Remove a DES agent (customer/package/patient) from the world.
Use this on the simulation hot path — it touches only the `des_agents` dict
(25.8ns), unlike `remove_entity!` which deletes from all four entity dicts
(103.8ns, 78ns wasted on empty crowd/fluid/obstacle dicts).
"""
@inline function remove_des_agent!(world::SimWorld, id::UInt64)
    delete!(world.des_agents, id)
    !isempty(world.entity_attributes)      && delete!(world.entity_attributes, id)
    !isempty(world.entity_visuals)         && delete!(world.entity_visuals, id)
    !isempty(world.entity_route_overrides) && delete!(world.entity_route_overrides, id)
    !isempty(world.entity_kinematics)      && delete!(world.entity_kinematics, id)
    return world
end

"""
    remove_crowd_agent!(world, id)

Remove a crowd agent from the world. Use this instead of `remove_entity!`
when only crowd agents are being removed.
"""
function remove_crowd_agent!(world::SimWorld, id::UInt64)
    st = _legacy_store_or_nothing(world)
    st !== nothing && delete!(st.crowd_agents, id)
    return world
end

"""
    remove_entity!(world, id)

Remove an entity of any type from the world by ID.
Searches all active entity stores. On the DES hot path, prefer `remove_des_agent!`.
"""
function remove_entity!(world::SimWorld, id::UInt64)
    delete!(world.des_agents, id)
    st = _legacy_store_or_nothing(world)
    if st !== nothing
        delete!(st.crowd_agents, id)
        delete!(st.fluid_particles, id)
        delete!(st.obstacles, id)
    end
    !isempty(world.entity_attributes)      && delete!(world.entity_attributes, id)
    !isempty(world.entity_visuals)         && delete!(world.entity_visuals, id)
    !isempty(world.entity_route_overrides) && delete!(world.entity_route_overrides, id)
    !isempty(world.entity_kinematics)      && delete!(world.entity_kinematics, id)
    return world
end

# ── Component accessors ────────────────────────────────────────────────────────

"""
    get_des_agent(world, id) -> Union{DESAgent, Nothing}
"""
@inline get_des_agent(world::SimWorld, id::UInt64) = get(world.des_agents, id, nothing)

"""
    get_crowd_agent(world, id) -> Union{CrowdAgent, Nothing}
"""
function get_crowd_agent(world::SimWorld, id::UInt64)
    st = _legacy_store_or_nothing(world)
    st === nothing && return nothing
    return get(st.crowd_agents, id, nothing)
end

"""
    update_crowd_agent!(world, id, agent)

Replace the crowd agent component for `id` with a new `agent` struct.
Used by the Social Force integration step.
"""
function update_crowd_agent!(world::SimWorld, id::UInt64, agent::CrowdAgent)
    world.crowd_agents[id] = agent
    return world
end

# ── Zone management ────────────────────────────────────────────────────────────

"""
    add_zone!(world, zone_id; capacity, num_servers) -> world

Register a zone with the given ID and initial state.
Must be called before any events reference this zone.
"""
function add_zone!(world::SimWorld, zone_id::Int;
                   capacity::Int    = typemax(Int),
                   num_servers::Int = 1)
    z = ZoneState(; capacity, num_servers)
    world.zone_states[zone_id] = z
    if zone_id > 0
        _ensure_zone_vec_capacity!(world, zone_id)
        @inbounds world.zone_states_vec[zone_id] = z
    end
    if world.use_zone_rngs && !haskey(world.zone_rngs, zone_id)
        rng = Xoshiro(hash(world.master_seed, UInt64(zone_id)))
        world.zone_rngs[zone_id] = rng
        world.zone_event_seqs[zone_id] = UInt64(0)
        world.zone_entity_seqs[zone_id] = UInt64(0)
        if zone_id > 0
            @inbounds world.zone_rngs_vec[zone_id] = rng
            @inbounds world.zone_event_seqs_vec[zone_id] = UInt64(0)
            @inbounds world.zone_entity_seqs_vec[zone_id] = UInt64(0)
        end
    end
    return world
end

"""
    get_zone(world, zone_id) -> ZoneState

Retrieve mutable zone state via O(1) dense array lookup (`@inbounds`) when `zone_id > 0`.
Throws `KeyError` if zone not registered.
"""
@inline function get_zone(world::SimWorld, zone_id::Int)::ZoneState
    if zone_id > 0 && zone_id <= length(world.zone_states_vec)
        z = @inbounds world.zone_states_vec[zone_id]
        z !== nothing && return z
    end
    z = world.zone_states[zone_id]
    if zone_id > 0
        _ensure_zone_vec_capacity!(world, zone_id)
        @inbounds world.zone_states_vec[zone_id] = z
    end
    return z
end

"""
    get_zone_or_nothing(world, zone_id) -> Union{Nothing, ZoneState}

Retrieve mutable zone state or `nothing` without hashing on `zone_id > 0`.
"""
@inline function get_zone_or_nothing(world::SimWorld, zone_id::Int)::Union{Nothing, ZoneState}
    if zone_id > 0 && zone_id <= length(world.zone_states_vec)
        z = @inbounds world.zone_states_vec[zone_id]
        z !== nothing && return z
    end
    z = get(world.zone_states, zone_id, nothing)
    if z !== nothing && zone_id > 0
        _ensure_zone_vec_capacity!(world, zone_id)
        @inbounds world.zone_states_vec[zone_id] = z
    end
    return z
end

"""
    get_zone_stats_fast(world, zone_id) -> Union{Nothing, SimStats}

Retrieve per-zone `SimStats` via dense array lookup when `zone_id > 0`.
"""
@inline function get_zone_stats_fast(world::SimWorld, zone_id::Int)::Union{Nothing, SimStats}
    if zone_id > 0 && zone_id <= length(world.zone_stats_vec)
        s = @inbounds world.zone_stats_vec[zone_id]
        s !== nothing && return s
    end
    isempty(world.zone_stats) && return nothing
    s = get(world.zone_stats, zone_id, nothing)
    if s !== nothing && zone_id > 0
        _ensure_zone_vec_capacity!(world, zone_id)
        @inbounds world.zone_stats_vec[zone_id] = s
    end
    return s
end

"""
    get_system_zone_stats_fast(world) -> Union{Nothing, SimStats}

Retrieve system-wide `zone_stats[0]` accumulator without Dict hashing on the hot path.
"""
@inline function get_system_zone_stats_fast(world::SimWorld)::Union{Nothing, SimStats}
    s = world.system_zone_stats
    s !== nothing && return s
    isempty(world.zone_stats) && return nothing
    s = get(world.zone_stats, 0, nothing)
    s !== nothing && (world.system_zone_stats = s)
    return s
end

# ── World summary ──────────────────────────────────────────────────────────────

"""
    entity_count(world) -> NamedTuple

Return counts of all entity types in the world.
"""
function entity_count(world::SimWorld)
    st = _legacy_store_or_nothing(world)
    (
        des_agents      = length(world.des_agents),
        crowd_agents    = st === nothing ? 0 : length(st.crowd_agents),
        fluid_particles = st === nothing ? 0 : length(st.fluid_particles),
        obstacles       = st === nothing ? 0 : length(st.obstacles),
        zones           = length(world.zone_states),
    )
end

# ── Entity Attributes, Visual Overrides, and EntityStateView (I-1..I-4, M-1) ──

const _EMPTY_ATTR_DICT = Dict{String, Any}()

"""
    get_entity_attributes(world::SimWorld, id::Integer; create::Bool=false) -> Dict{String, Any}

Return the dynamic attribute dictionary for entity `id`.
"""
function get_entity_attributes(world::SimWorld, id::Integer; create::Bool=false)::Dict{String, Any}
    uid = UInt64(id)
    if create
        return get!(world.entity_attributes, uid) do
            Dict{String, Any}()
        end
    else
        return get(world.entity_attributes, uid, _EMPTY_ATTR_DICT)
    end
end

"""
    get_entity_attribute(world::SimWorld, id::Integer, key::Union{String, Symbol}, default=nothing)

Read a single attribute `key` from entity `id`.
"""
function get_entity_attribute(world::SimWorld, id::Integer, key::Union{String, Symbol}, default=nothing)
    uid = UInt64(id)
    bag = get(world.entity_attributes, uid, nothing)
    bag === nothing && return default
    return get(bag, string(key), default)
end

"""
    set_entity_attribute!(world::SimWorld, id::Integer, key::Union{String, Symbol}, value)

Write a single attribute `key => value` onto entity `id`.
"""
function set_entity_attribute!(world::SimWorld, id::Integer, key::Union{String, Symbol}, value)
    bag = get_entity_attributes(world, id; create=true)
    bag[string(key)] = value
    return value
end

"""
    get_zone_attributes(world::SimWorld, zone_id::Int; create::Bool=false) -> Dict{String, Any}
"""
function get_zone_attributes(world::SimWorld, zone_id::Int; create::Bool=false)::Dict{String, Any}
    if create
        return get!(world.zone_attributes, zone_id) do
            Dict{String, Any}()
        end
    else
        return get(world.zone_attributes, zone_id, _EMPTY_ATTR_DICT)
    end
end

function _sync_zone_state_attr!(world::SimWorld, zone_id::Int, skey::String, value)
    z = get_zone_or_nothing(world, zone_id)
    z === nothing && return nothing
    if skey == "_is_conveyor"
        z.is_conveyor = Bool(value)
        world.has_conveyor_zones |= z.is_conveyor
    elseif skey == "_conveyor_mode"
        z.conveyor_mode = value::Symbol
        world.has_conveyor_zones |= (z.conveyor_mode !== :free_flow)
    elseif skey == "_process_mode"
        z.process_mode = value::Symbol
    elseif skey == "_intake_mode"
        z.intake_mode = value::Symbol
    elseif skey == "_path_length"
        z.path_length = Float64(value)
    elseif skey == "_nominal_speed"
        z.nominal_speed = Float64(value)
    elseif skey == "_conveyor_pitch"
        z.conveyor_pitch = Float64(value)
    elseif skey == "_conveyor_gap"
        z.conveyor_gap = Float64(value)
    elseif skey == "_conveyor_index_interval"
        z.conveyor_index_interval = Float64(value)
    elseif skey == "_infeed_held"
        z.infeed_held = Bool(value)
    elseif skey == "_index_pulse_active"
        z.index_pulse_active = Bool(value)
    elseif skey == "_feeder_retry_at"
        z.feeder_retry_at = Float64(value)
    elseif skey == "_accum_check_at"
        z.accum_check_at = Float64(value)
    elseif skey == "_pending_arrivals" && value isa Set{UInt64}
        z.pending_arrivals = value
    elseif skey == "_parked" && value isa Vector{UInt64}
        z.parked = value
    elseif skey == "_feeder_wait" && value isa Vector{EntityArrival}
        z.feeder_wait = value
    elseif startswith(skey, "_wire_delay_to_")
        dst = tryparse(Int, SubString(skey, 16))
        if dst !== nothing
            delay = max(0.0, Float64(value))
            z.wire_delays[dst] = delay
            if z.single_wire_to == 0 || z.single_wire_to == dst
                z.single_wire_to = dst
                z.single_wire_delay = delay
                z.single_wire_delay_ps = to_picoseconds(delay)
            else
                z.single_wire_to = -1
            end
        end
    end
    return nothing
end

function _get_cached_zone_attr(z::ZoneState, skey::String, default)
    skey == "_is_conveyor" && return z.is_conveyor
    skey == "_conveyor_mode" && return z.conveyor_mode
    skey == "_process_mode" && return z.process_mode
    skey == "_intake_mode" && return z.intake_mode
    skey == "_path_length" && return z.path_length
    skey == "_nominal_speed" && return z.nominal_speed
    skey == "_conveyor_pitch" && return z.conveyor_pitch
    skey == "_conveyor_gap" && return z.conveyor_gap
    skey == "_conveyor_index_interval" && return z.conveyor_index_interval
    skey == "_infeed_held" && return z.infeed_held
    skey == "_index_pulse_active" && return z.index_pulse_active
    skey == "_feeder_retry_at" && return z.feeder_retry_at
    skey == "_accum_check_at" && return z.accum_check_at
    if skey == "_pending_arrivals"
        isempty(z.pending_arrivals) && return default
        return z.pending_arrivals
    elseif skey == "_parked"
        isempty(z.parked) && return default
        return z.parked
    elseif skey == "_feeder_wait"
        isempty(z.feeder_wait) && return default
        return z.feeder_wait
    end
    return default
end

"""
    get_zone_attribute(world::SimWorld, zone_id::Int, key, default=nothing)

Look up custom metadata attribute `key` on `zone_id`, returning `default` if unset.
"""
function get_zone_attribute(world::SimWorld, zone_id::Int, key::Union{String, Symbol}, default=nothing)
    skey = string(key)
    bag = get(world.zone_attributes, zone_id, nothing)
    if bag !== nothing && haskey(bag, skey)
        return bag[skey]
    end
    z = get_zone_or_nothing(world, zone_id)
    z !== nothing && return _get_cached_zone_attr(z, skey, default)
    return default
end

"""
    set_zone_attribute!(world::SimWorld, zone_id::Int, key, value)

Set custom metadata attribute `key => value` on `zone_id` and sync cached runtime flags.
"""
function set_zone_attribute!(world::SimWorld, zone_id::Int, key::Union{String, Symbol}, value)
    skey = string(key)
    bag = get_zone_attributes(world, zone_id; create=true)
    bag[skey] = value
    _sync_zone_state_attr!(world, zone_id, skey, value)
    return value
end

"""
    get_entity_visuals(world::SimWorld, id::Integer; create::Bool=false) -> Dict{String, Any}
"""
function get_entity_visuals(world::SimWorld, id::Integer; create::Bool=false)::Dict{String, Any}
    uid = UInt64(id)
    if create
        return get!(world.entity_visuals, uid) do
            Dict{String, Any}()
        end
    else
        return get(world.entity_visuals, uid, _EMPTY_ATTR_DICT)
    end
end

"""
    set_entity_visual!(world::SimWorld, id::Integer, key::Union{String, Symbol}, value)
"""
function set_entity_visual!(world::SimWorld, id::Integer, key::Union{String, Symbol}, value)
    vis = get_entity_visuals(world, id; create=true)
    vis[string(key)] = value
    return value
end

"""
    EntityStateView

Lightweight read-only view of an entity passed to custom queue discipline comparators
`(a, b) -> ...` and predicate selectors (`pull_from_port_where!`, `dequeue_where!`).
Supports dot-property lookup (`a.due_date`, `a.priority`, `a.arrival_time`, `a.wait_time`,
`a.slack`, `a.critical_ratio`, `a.handle`) as well as `get_attribute(a, key, default)`.
"""
struct EntityStateView
    id           :: Int
    priority     :: Int
    arrival_time :: Float64
    current_zone :: Int
    sim_time     :: Float64
    attributes   :: Dict{String, Any}
end

function Base.getproperty(v::EntityStateView, sym::Symbol)
    if sym === :id
        return getfield(v, :id)
    elseif sym === :priority
        return getfield(v, :priority)
    elseif sym === :arrival_time
        return getfield(v, :arrival_time)
    elseif sym === :current_zone
        return getfield(v, :current_zone)
    elseif sym === :sim_time
        return getfield(v, :sim_time)
    elseif sym === :attributes
        return getfield(v, :attributes)
    elseif sym === :handle
        return EntityHandle(Int32(getfield(v, :id)), UInt8(2))
    elseif sym === :wait_time
        return max(0.0, getfield(v, :sim_time) - getfield(v, :arrival_time))
    elseif sym === :due_date
        attrs = getfield(v, :attributes)
        val = get(attrs, "due_date", Inf)
        return val isa Real ? Float64(val) : Inf
    elseif sym === :service_time || sym === :estimated_service
        attrs = getfield(v, :attributes)
        val = get(attrs, "estimated_service", get(attrs, "service_time", 1.0))
        return val isa Real ? Float64(val) : 1.0
    elseif sym === :slack
        dd = v.due_date
        st = v.service_time
        return dd - getfield(v, :sim_time) - st
    elseif sym === :critical_ratio
        dd = v.due_date
        st = max(1e-6, v.service_time)
        return (dd - getfield(v, :sim_time)) / st
    else
        attrs = getfield(v, :attributes)
        return get(attrs, string(sym), nothing)
    end
end

get_entity_attribute(v::EntityStateView, key::Union{String, Symbol}, default=nothing) =
    get(getfield(v, :attributes), string(key), default)

"""
    get_entity_state(world::SimWorld, id::Integer) -> EntityStateView
"""
function get_entity_state(world::SimWorld, id::Integer)::EntityStateView
    uid = UInt64(id)
    ag = get_des_agent(world, uid)
    prio = ag !== nothing ? ag.priority : 0
    arr_t = ag !== nothing ? ag.arrival_time : get(world.entry_times, uid, world.time)
    cz = ag !== nothing ? ag.current_zone : 0
    attrs = get_entity_attributes(world, uid; create=false)
    return EntityStateView(Int(uid), prio, arr_t, cz, world.time, attrs)
end

