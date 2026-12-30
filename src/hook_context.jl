"""
    hook_context.jl — Kernel Hook Execution Context & PortDirectory Registration

Low-level execution plumbing shared by `SimCore` and external scripting/runtime
packages: `PortCandidate`, `HookContext`, Task-local active-context stack
(`with_hook_context`, `current_ctx`), and `PortDirectory` topology registration.
"""

# ── PortCandidate (Multi-Queue Pull Inspection) ──────────────────────────────

"""
    PortCandidate

Lightweight candidate record returned by multi-port intake queries (`port_head_items` /
`port_all_items`) and passed to custom pull selectors.
"""
struct PortCandidate
    item        :: EntityHandle
    source      :: EntityHandle
    slot        :: Int
    queue_pos   :: Int
    entity_view :: EntityStateView
end

function Base.getproperty(c::PortCandidate, sym::Symbol)
    if sym in (:item, :source, :slot, :queue_pos, :entity_view)
        return getfield(c, sym)
    else
        return getproperty(getfield(c, :entity_view), sym)
    end
end

# ── HookContext ──────────────────────────────────────────────────────────────

"""
    HookContext

Execution context passed to lifecycle hooks (`on_entry`, `on_service_start`,
`on_service_complete`, `on_exit`, `on_event`, `on_pull`).

Provides identity metadata (`entity_id`, `zone_id`, `element_id`), simulated time
`t`, RNG handle, event metadata, and buffered structural `HookCommand`s.
"""
mutable struct HookContext
    world            :: SimWorld
    entity_id        :: UInt64          # flowing item ID (0 if station-only event)
    zone_id          :: Int             # integer zone ID of hook owner
    element_id       :: String          # string element ID of hook owner
    t                :: Float64         # current simulated time
    rng              :: Any
    element_to_zone  :: Dict{String, Int}
    zone_to_element  :: Dict{Int, String}
    fel              :: Any             # FutureEventList or nothing
    configs          :: Any             # Dict{Int, ZoneConfig} or nothing
    event_tag        :: Symbol          # tag when fired from on_event (:none otherwise)
    event_payload    :: Any             # payload when fired from on_event
    route_override   :: Union{Nothing, Int, Symbol}
    priority_override:: Union{Nothing, Int}
    commands         :: Vector{HookCommand}
end

function HookContext(
    world::SimWorld,
    entity_id::Integer,
    zone_id::Integer,
    element_id::AbstractString,
    t::Real;
    rng::Any = nothing,
    element_to_zone::Dict{String, Int} = Dict{String, Int}(),
    zone_to_element::Dict{Int, String} = Dict{Int, String}(),
    fel::Any = nothing,
    configs::Any = nothing,
    event_tag::Symbol = :none,
    event_payload::Any = nothing
)
    return HookContext(
        world,
        UInt64(max(0, entity_id)),
        Int(zone_id),
        String(element_id),
        Float64(t),
        rng,
        element_to_zone,
        zone_to_element,
        fel,
        configs,
        event_tag,
        event_payload,
        nothing,
        nothing,
        HookCommand[]
    )
end

# Active HookContext key stored per-Task for thread-safe zero-argument convenience calls inside hooks
const _HOOK_CTX_TLS_KEY = :_hermes_active_hook_ctx

"""
    current_ctx() -> HookContext

Retrieve the active task-local [`HookContext`](@ref) established by [`with_hook_context`](@ref).
Throws an error if called outside an active hook scope.
"""
@inline function current_ctx()::HookContext
    c = get(task_local_storage(), _HOOK_CTX_TLS_KEY, nothing)
    c === nothing && error("Zero-argument hook helper called outside an active hook context; pass `ctx` explicitly.")
    return c::HookContext
end

"""
    with_hook_context(f::Function, ctx::HookContext)

Execute `f(ctx)` with `ctx` bound as the task-local [`current_ctx`](@ref), restoring any
outer context on exit (nesting- and thread-safe).
"""
@inline function with_hook_context(f::Function, ctx::HookContext)
    tls = task_local_storage()
    prev = get(tls, _HOOK_CTX_TLS_KEY, nothing)
    tls[_HOOK_CTX_TLS_KEY] = ctx
    try
        return f(ctx)
    finally
        if prev === nothing
            delete!(tls, _HOOK_CTX_TLS_KEY)
        else
            tls[_HOOK_CTX_TLS_KEY] = prev
        end
    end
end

# ── PortDirectory Registration Helpers ───────────────────────────────────────

"""
    register_entity_handle!(world, name, kind_sym; zone_id=0, is_container=false, groups=Symbol[]) -> EntityHandle

Register a named scene entity (Server, Queue, Conveyor, Source, Sink, Resource, or Container)
in `world.port_directory` and return its `EntityHandle`.
"""
function register_entity_handle!(
    world::SimWorld,
    name::Union{AbstractString, Symbol},
    kind_sym::Symbol;
    zone_id::Int = 0,
    is_container::Bool = false,
    groups::Vector{Symbol} = Symbol[]
)::EntityHandle
    pd = world.port_directory
    sname = string(name)
    if haskey(pd.name_to_handle, sname)
        h = pd.name_to_handle[sname]
        if zone_id > 0
            pd.handle_to_zone[h] = zone_id
            pd.zone_to_handle[zone_id] = h
        end
        return h
    end
    hk = is_container ? UInt8(3) : UInt8(1)
    hid = Int32(length(pd.name_to_handle) + 1)
    h = EntityHandle(hid, hk)
    pd.name_to_handle[sname] = h
    pd.handle_to_name[h] = sname
    pd.handle_to_kind[h] = kind_sym
    if zone_id > 0
        pd.handle_to_zone[h] = zone_id
        if !haskey(pd.zone_to_handle, zone_id) || kind_sym in (:server, :conveyor, :queue)
            pd.zone_to_handle[zone_id] = h
        end
    end
    kvec = get!(pd.by_kind, kind_sym, EntityHandle[])
    h in kvec || push!(kvec, h)
    for g in groups
        gvec = get!(pd.by_group, g, EntityHandle[])
        h in gvec || push!(gvec, h)
    end
    return h
end

"""
    register_port!(world, owner_handle, port_name, direction; domain=:flow, cardinality=:multi)
"""
function register_port!(
    world::SimWorld,
    owner::EntityHandle,
    port_name::Union{String, Symbol},
    direction::Symbol;
    domain::Symbol = :flow,
    cardinality::Symbol = :multi
)
    dir = direction in (:in, :input) ? :in : :out
    pvec = get!(world.port_directory.ports, owner, PortDescriptor[])
    psym = Symbol(port_name)
    if !any(p -> p.name == psym, pvec)
        push!(pvec, PortDescriptor(psym, dir, domain, cardinality))
    end
    return nothing
end

"""
    register_port_wire!(world, src_handle, src_port, dst_handle, dst_port; wire_id="", weight=1.0)
"""
function register_port_wire!(
    world::SimWorld,
    src_handle::EntityHandle,
    src_port::Union{String, Symbol},
    dst_handle::EntityHandle,
    dst_port::Union{String, Symbol};
    wire_id::String = "",
    weight::Float64 = 1.0
)
    pd = world.port_directory
    sp = Symbol(src_port)
    dp = Symbol(dst_port)
    register_port!(world, src_handle, sp, :out)
    register_port!(world, dst_handle, dp, :in)

    out_vec = get!(pd.wires, (src_handle, sp), PortWireLink[])
    slot_out = length(out_vec) + 1
    push!(out_vec, PortWireLink(slot_out, dst_handle, dp, wire_id, weight))

    in_vec = get!(pd.wires, (dst_handle, dp), PortWireLink[])
    slot_in = length(in_vec) + 1
    push!(in_vec, PortWireLink(slot_in, src_handle, sp, wire_id, weight))
    return nothing
end
