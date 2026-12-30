# control_network.jl — Composable &CTRL-Style PLC Engine & Typed Fluid Command Queue (Sub-Phase 4C)
#
# Provides:
# - HookOpCode enum (moved here so FluidCommand and SimWorld are concretely typed with acyclic DAG)
# - AbstractControlNode strategy hierarchy: LogicControlNode (:ANY, :ALL, :AT_LEAST, :ONLY, :NOT),
#   TimeDelayNode, DeadbandNode (hysteresis)
# - Topologically sorted ControlNetwork with exact next_pending_delay_time for FEL event driving
# - ActuatorBinding and FluidCommand types for targeted DES -> fluid actuation

# ── Hook Command Opcodes ──────────────────────────────────────────────────────

"""
    HookOpCode

Enum of command opcodes emitted by user hooks and [`ControlNetwork`](@ref) actuators
via [`HookCommand`](@ref) (routing, service overrides, conveyor control, gate latching,
crowd evacuation, fire suppression, and viewport signals).
"""
@enum HookOpCode::UInt8 begin
    OP_NONE               = 0
    OP_ROUTE_TO_ZONE      = 1
    OP_ROUTE_TO_PORT      = 2
    OP_EXIT_SYSTEM        = 3
    OP_HOLD_ENTITY        = 4
    OP_RELEASE_ENTITY     = 5
    OP_PREEMPT_SERVER     = 6
    OP_CLONE_ENTITY       = 7
    OP_SET_SERVICE_TIME   = 8
    OP_ADD_SETUP_TIME     = 9
    OP_START_SERVICE      = 10
    OP_COMPLETE_SERVICE   = 11
    OP_SEIZE_CAPACITY     = 12
    OP_RELEASE_CAPACITY   = 13
    OP_SET_PROCESS_MODE   = 14
    OP_SCHEDULE_EVENT     = 15
    OP_CANCEL_EVENT       = 16
    OP_CANCEL_ALL_EVENTS  = 17
    OP_FORWARD_ENTITY     = 18
    OP_SET_CONVEYOR_MODE  = 19
    OP_SET_SPEED          = 20
    OP_SET_DISTANCE       = 21
    OP_STEP_DISTANCE      = 22
    OP_SPAWN_TO_PORT      = 23
    OP_DESTROY_ENTITY     = 24
    OP_TRIGGER_FAILURE    = 25
    OP_TRIGGER_REPAIR     = 26
    OP_FLUSH_QUEUE        = 27
    OP_LOAD_ITEM          = 28
    OP_UNLOAD_ITEM        = 29
    OP_DIVERT_ITEM        = 30
    OP_PAUSE_CONVEYOR     = 31
    OP_RESUME_CONVEYOR    = 32
    # Category 15: ABM & Crowd
    OP_SET_AGENT_GOAL     = 33
    OP_SET_AGENT_SPEED    = 34
    OP_TRIGGER_EVACUATION = 35
    OP_RELEASE_FROM_QUEUE = 36
    # Category 16: Fire & Fluids
    OP_SET_FIRE_HRR       = 37
    OP_EXTINGUISH_FIRE    = 38
    OP_SET_VENT_FLOW      = 39
    OP_OPEN_VENT          = 40
    OP_CLOSE_VENT         = 41
    OP_ACTIVATE_SUPPRESSION = 42
    # Category 17: Dynamic Visuals & Viewport
    OP_SHOW_AGENT_BUBBLE  = 43
    OP_SHOW_AGENT_PATH    = 44
    OP_SET_FLUID_COLORMAP = 45
    OP_SET_SMOKE_OPACITY  = 46
    OP_TOGGLE_FLUID_SLICE = 47
    OP_FLASH_ALARM_BEACON = 48
    OP_FOCUS_CAMERA_ON    = 49
    OP_SET_HUD_BANNER     = 50
    OP_UNLATCH_GATE       = 51
    OP_LATCH_GATE         = 52
    OP_SET_FLOW_OVERRIDE  = 53
    OP_TRIGGER_BOUNDARY_EVENT = 54
    OP_SET_AGENT_FLAG     = 55
    OP_SET_AGENT_TRAIT    = 56
    OP_SIGNAL_PULSE       = 57
end

# ── Hook Command Struct (colocated with HookOpCode so SimWorld is concretely typed) ──

"""
    HookCommand(op::HookOpCode; target_id=0, int_arg=0, float_arg=0.0, float_arg2=0.0,
                sym_arg=:none, str_arg="", any_arg=nothing)

Typed deferred command emitted by a hook or [`ControlNetwork`](@ref) actuator and applied
by the simulation engine after handler evaluation.
"""
struct HookCommand
    op        :: HookOpCode
    target_id :: Int64
    int_arg   :: Int64
    float_arg :: Float64
    float_arg2:: Float64
    sym_arg   :: Symbol
    str_arg   :: String
    any_arg   :: Any
end

HookCommand(op::HookOpCode;
            target_id::Integer = 0,
            int_arg::Integer = 0,
            float_arg::Real = 0.0,
            float_arg2::Real = 0.0,
            sym_arg::Symbol = :none,
            str_arg::String = "",
            any_arg::Any = nothing) =
    HookCommand(op, Int64(target_id), Int64(int_arg), Float64(float_arg), Float64(float_arg2), sym_arg, str_arg, any_arg)

# ── Control Network Node Hierarchy ────────────────────────────────────────────

"""
    AbstractControlNode

Supertype for FDS `&CTRL`-style control logic nodes evaluated by `ControlNetwork`.
"""
abstract type AbstractControlNode end

"""
    ControlInputState

Mutable input signal state registered in a `ControlNetwork` (e.g., from a detector trip
or zone probe).
"""
mutable struct ControlInputState
    id          :: Symbol
    state       :: Bool
    value       :: Float64
    change_time :: Float64
end

ControlInputState(id::Symbol; state::Bool=false, value::Real=0.0, change_time::Real=0.0) =
    ControlInputState(id, state, Float64(value), Float64(change_time))

"""
    LogicControlNode <: AbstractControlNode

Boolean logic gate supporting `:ANY`, `:ALL`, `:AT_LEAST`, `:ONLY`, and `:NOT`,
with optional latching once tripped (`latch=true`).
"""
mutable struct LogicControlNode <: AbstractControlNode
    id            :: Symbol
    kind          :: Symbol
    inputs        :: Vector{Symbol}
    n_required    :: Int
    latch         :: Bool
    initial_state :: Bool
    state         :: Bool
    trip_time     :: Float64
end

const _VALID_LOGIC_KINDS = (:ANY, :ALL, :AT_LEAST, :ONLY, :NOT)

function LogicControlNode(id::Symbol, kind::Symbol, inputs::AbstractVector{Symbol};
                          n_required::Integer=1, latch::Bool=false, initial_state::Bool=false)
    kind in _VALID_LOGIC_KINDS ||
        throw(ArgumentError("Unsupported LogicControlNode kind :$kind (expected one of $_VALID_LOGIC_KINDS)"))
    n_req = Int(n_required)
    n_req >= 1 || throw(ArgumentError("n_required must be >= 1, got $n_req"))
    init_t = initial_state ? 0.0 : -1.0
    return LogicControlNode(id, kind, Symbol[inputs...], n_req, latch, initial_state, initial_state, init_t)
end

"""
    TimeDelayNode <: AbstractControlNode

Delays a rising edge on `input` by `delay_sec` seconds before asserting `state = true`.
Arms on `pending_since` when upstream becomes true, resets if upstream drops while unlatched,
and works cleanly with `next_pending_delay_time(net)` for zero-polling FEL scheduling.
"""
mutable struct TimeDelayNode <: AbstractControlNode
    id            :: Symbol
    input         :: Symbol
    delay_sec     :: Float64
    latch         :: Bool
    state         :: Bool
    pending_since :: Float64
    trip_time     :: Float64
end

function TimeDelayNode(id::Symbol, input::Symbol, delay_sec::Real;
                       latch::Bool=false, initial_state::Bool=false)
    d = Float64(delay_sec)
    d >= 0.0 || throw(ArgumentError("delay_sec must be >= 0, got $delay_sec"))
    return TimeDelayNode(id, input, d, latch, initial_state, Inf, initial_state ? 0.0 : -1.0)
end

"""
    DeadbandNode <: AbstractControlNode

Hysteresis setpoint comparator over scalar input value (`ControlInputState.value`):
- `on_bound === :upper`: turns ON when `value >= high_setpoint`, OFF when `value <= low_setpoint`.
- `on_bound === :lower`: turns ON when `value <= low_setpoint`, OFF when `value >= high_setpoint`.
"""
mutable struct DeadbandNode <: AbstractControlNode
    id            :: Symbol
    input         :: Symbol
    low_setpoint  :: Float64
    high_setpoint :: Float64
    on_bound      :: Symbol
    state         :: Bool
    trip_time     :: Float64
end

function DeadbandNode(id::Symbol, input::Symbol, low_setpoint::Real, high_setpoint::Real;
                      on_bound::Symbol=:upper, initial_state::Bool=false)
    lo = Float64(low_setpoint)
    hi = Float64(high_setpoint)
    lo <= hi || throw(ArgumentError("low_setpoint ($lo) must be <= high_setpoint ($hi)"))
    on_bound in (:upper, :lower) ||
        throw(ArgumentError("Unsupported DeadbandNode on_bound :$on_bound (expected :upper or :lower)"))
    return DeadbandNode(id, input, lo, hi, on_bound, initial_state, initial_state ? 0.0 : -1.0)
end

# ── Actuator Bindings & Fluid Commands ────────────────────────────────────────

"""
    ActuatorBinding

Connects a `ControlNetwork` node or input signal `ctrl_id` to a physical actuator `target_id`.
Supported actions: `:start_fan`, `:stop_fan`, `:open_vent`, `:close_vent`, `:set_vent_flow`,
`:open_door`, `:close_door`, `:unlatch_gate`, `:latch_gate`, `:activate_suppression`,
`:extinguish_fire`, `:set_fire_hrr`.
"""
struct ActuatorBinding
    ctrl_id        :: Symbol
    target_id      :: Symbol
    action         :: Symbol
    float_arg      :: Float64
    delay_sec      :: Float64
    rearm_on_reset :: Bool
end

function ActuatorBinding(ctrl_id::Symbol, target_id::Symbol, action::Symbol,
                         float_arg::Float64, delay_sec::Float64)
    return ActuatorBinding(ctrl_id, target_id, action, float_arg, delay_sec, false)
end

function ActuatorBinding(ctrl_id::Symbol, target_id::Symbol, action::Symbol;
                         float_arg::Real=0.0, delay_sec::Real=0.0, rearm_on_reset::Bool=false)
    delay_sec >= 0 || throw(ArgumentError("ActuatorBinding delay_sec must be >= 0, got $delay_sec"))
    return ActuatorBinding(ctrl_id, target_id, action, Float64(float_arg), Float64(delay_sec), rearm_on_reset)
end

"""
    FluidCommand

Typed fluid-solver command enqueued on `SimWorld.fluid_commands` by `SimDES` and drained
by a coupled fluid solver or runtime coordinator.
"""
struct FluidCommand
    op         :: HookOpCode
    target_sym :: Symbol
    target_id  :: Int
    float_arg  :: Float64
    time       :: Float64
end

"""
    actuator_action_to_opcode(action::Symbol) -> Union{Nothing, HookOpCode}

Maps an `ActuatorBinding.action` symbol to the corresponding Category-16 `HookOpCode`.
"""
@inline function actuator_action_to_opcode(action::Symbol)::Union{Nothing, HookOpCode}
    if action === :start_fan || action === :set_vent_flow || action === :activate_fan || action === :stop_fan
        return OP_SET_VENT_FLOW
    elseif action === :open_vent || action === :open_damper || action === :open_door
        return OP_OPEN_VENT
    elseif action === :close_vent || action === :close_damper || action === :close_door
        return OP_CLOSE_VENT
    elseif action === :unlatch_gate
        return OP_UNLATCH_GATE
    elseif action === :latch_gate
        return OP_LATCH_GATE
    elseif action === :activate_suppression
        return OP_ACTIVATE_SUPPRESSION
    elseif action === :extinguish_fire
        return OP_EXTINGUISH_FIRE
    elseif action === :set_fire_hrr
        return OP_SET_FIRE_HRR
    end
    return nothing
end

# ── Control Network Container & Topological Scheduler ─────────────────────────

"""
    ControlNetwork

Topologically ordered `&CTRL`-style control graph mapping detector inputs through composable
boolean logic, time-delay, and deadband nodes to targeted `ActuatorBinding` actions.
"""
mutable struct ControlNetwork
    inputs           :: Dict{Symbol, ControlInputState}
    nodes            :: Vector{AbstractControlNode}
    node_index       :: Dict{Symbol, Int}
    bindings         :: Vector{ActuatorBinding}
    fired_bindings   :: BitVector
    delayed_bindings :: Vector{Tuple{Float64, ActuatorBinding}}
end

@inline _node_deps(n::LogicControlNode) = n.inputs
@inline _node_deps(n::TimeDelayNode) = (n.input,)
@inline _node_deps(n::DeadbandNode) = (n.input,)

function _toposort_nodes(raw_nodes::Vector{AbstractControlNode})
    n = length(raw_nodes)
    id_map = Dict{Symbol, Int}()
    sizehint!(id_map, n)
    for (i, node) in enumerate(raw_nodes)
        haskey(id_map, node.id) && throw(ArgumentError("Duplicate ControlNetwork node ID :$(node.id)"))
        id_map[node.id] = i
    end

    adj = [Int[] for _ in 1:n]
    indeg = zeros(Int, n)
    for (i, node) in enumerate(raw_nodes)
        seen = Set{Int}()
        for dep_sym in _node_deps(node)
            if haskey(id_map, dep_sym)
                d_idx = id_map[dep_sym]
                d_idx == i && throw(ArgumentError("Self-dependency cycle in ControlNetwork node :$(node.id)"))
                if !(d_idx in seen)
                    push!(seen, d_idx)
                    push!(adj[d_idx], i)
                    indeg[i] += 1
                end
            end
        end
    end

    queue = Int[i for i in 1:n if indeg[i] == 0]
    sorted = Vector{AbstractControlNode}(undef, n)
    sorted_idx = Dict{Symbol, Int}()
    sizehint!(sorted_idx, n)
    pos = 0
    q_head = 1
    while q_head <= length(queue)
        u = queue[q_head]
        q_head += 1
        pos += 1
        node = raw_nodes[u]
        sorted[pos] = node
        sorted_idx[node.id] = pos
        for v in adj[u]
            indeg[v] -= 1
            if indeg[v] == 0
                push!(queue, v)
            end
        end
    end
    pos == n || throw(ArgumentError("Cycle detected in ControlNetwork node graph"))
    return sorted, sorted_idx
end

function ControlNetwork(nodes::AbstractVector{<:AbstractControlNode} = AbstractControlNode[],
                        bindings::AbstractVector{ActuatorBinding} = ActuatorBinding[])
    raw = AbstractControlNode[nodes...]
    sorted, idx = _toposort_nodes(raw)
    bvec = ActuatorBinding[bindings...]
    return ControlNetwork(
        Dict{Symbol, ControlInputState}(),
        sorted,
        idx,
        bvec,
        falses(length(bvec)),
        Tuple{Float64, ActuatorBinding}[]
    )
end

"""
    rebuild_control_topology!(net::ControlNetwork) -> ControlNetwork

Topologically sort all nodes in `net` so downstream logic, delay, and deadband blocks
evaluate strictly after their upstream inputs.
"""
function rebuild_control_topology!(net::ControlNetwork)
    sorted, idx = _toposort_nodes(net.nodes)
    net.nodes = sorted
    net.node_index = idx
    return net
end

"""
    add_control_node!(net::ControlNetwork, node::AbstractControlNode) -> ControlNetwork

Register a new control node (`LogicControlNode`, `TimeDelayNode`, or `DeadbandNode`) on
`net` and rebuild its topological evaluation order.
"""
function add_control_node!(net::ControlNetwork, node::AbstractControlNode)
    push!(net.nodes, node)
    return rebuild_control_topology!(net)
end

"""
    add_actuator_binding!(net::ControlNetwork, binding::ActuatorBinding) -> ControlNetwork

Attach an [`ActuatorBinding`](@ref) that fires a [`HookCommand`](@ref) or [`FluidCommand`](@ref)
when its watched control node transitions state.
"""
function add_actuator_binding!(net::ControlNetwork, binding::ActuatorBinding)
    push!(net.bindings, binding)
    push!(net.fired_bindings, false)
    return net
end

"""
    set_control_input!(net::ControlNetwork, id::Symbol, state::Bool, t::Real; value::Real = state ? 1.0 : 0.0)

Updates or inserts an input signal `id` at simulation time `t`.
"""
function set_control_input!(net::ControlNetwork, id::Symbol, state::Bool, t::Real;
                            value::Real = (state ? 1.0 : 0.0))
    t_f = Float64(t)
    val_f = Float64(value)
    if haskey(net.inputs, id)
        inp = net.inputs[id]
        inp.state = state
        inp.value = val_f
        inp.change_time = t_f
    else
        net.inputs[id] = ControlInputState(id, state, val_f, t_f)
    end
    return net.inputs[id]
end

@inline function _resolve_control_bool(net::ControlNetwork, sym::Symbol)::Bool
    idx = get(net.node_index, sym, 0)
    if idx > 0
        return net.nodes[idx].state
    end
    inp = get(net.inputs, sym, nothing)
    return inp !== nothing ? inp.state : false
end

@inline function _resolve_control_scalar(net::ControlNetwork, sym::Symbol)::Float64
    idx = get(net.node_index, sym, 0)
    if idx > 0
        return net.nodes[idx].state ? 1.0 : 0.0
    end
    inp = get(net.inputs, sym, nothing)
    return inp !== nothing ? inp.value : 0.0
end

function _eval_node!(net::ControlNetwork, node::LogicControlNode, t::Float64)
    if node.latch && node.state
        return true
    end
    n_true = 0
    for s in node.inputs
        if _resolve_control_bool(net, s)
            n_true += 1
        end
    end
    n_tot = length(node.inputs)
    new_state = if node.kind === :ANY
        n_true >= 1
    elseif node.kind === :ALL
        n_tot > 0 && n_true == n_tot
    elseif node.kind === :AT_LEAST
        n_true >= node.n_required
    elseif node.kind === :ONLY
        n_true == 1
    else # :NOT
        n_true == 0
    end
    if new_state && !node.state
        node.trip_time = t
    end
    node.state = node.latch ? (node.state || new_state) : new_state
    return node.state
end

function _eval_node!(net::ControlNetwork, node::TimeDelayNode, t::Float64)
    if node.latch && node.state
        return true
    end
    in_sig = _resolve_control_bool(net, node.input)
    if in_sig
        if !isfinite(node.pending_since)
            node.pending_since = t
        end
        if (t - node.pending_since) >= node.delay_sec - 1.0e-12
            if !node.state
                node.trip_time = t
            end
            node.state = true
        end
    else
        node.pending_since = Inf
        node.state = false
    end
    return node.state
end

function _eval_node!(net::ControlNetwork, node::DeadbandNode, t::Float64)
    val = _resolve_control_scalar(net, node.input)
    if node.on_bound === :upper
        if !node.state && val >= node.high_setpoint
            node.state = true
            node.trip_time = t
        elseif node.state && val <= node.low_setpoint
            node.state = false
        end
    else # :lower
        if !node.state && val <= node.low_setpoint
            node.state = true
            node.trip_time = t
        elseif node.state && val >= node.high_setpoint
            node.state = false
        end
    end
    return node.state
end

"""
    evaluate_control_network!(net::ControlNetwork, t::Real) -> Vector{ActuatorBinding}

Evaluates all nodes in a single topological pass at time `t`, queues any bindings with
`delay_sec > 0`, and returns newly triggered immediate bindings (plus any previously
delayed bindings whose fire time `<= t`).
"""
function evaluate_control_network!(net::ControlNetwork, t::Real)::Vector{ActuatorBinding}
    t_f = Float64(t)
    for node in net.nodes
        _eval_node!(net, node, t_f)
    end

    triggered = ActuatorBinding[]
    for (i, b) in enumerate(net.bindings)
        ctrl_active = _resolve_control_bool(net, b.ctrl_id)
        if !ctrl_active
            if net.fired_bindings[i]
                n_idx = get(net.node_index, b.ctrl_id, 0)
                is_deadband = n_idx > 0 && net.nodes[n_idx] isa DeadbandNode
                if b.rearm_on_reset || is_deadband
                    net.fired_bindings[i] = false
                end
            end
        elseif !net.fired_bindings[i]
            net.fired_bindings[i] = true
            if b.delay_sec > 1.0e-12
                push!(net.delayed_bindings, (t_f + b.delay_sec, b))
            else
                push!(triggered, b)
            end
        end
    end

    if !isempty(net.delayed_bindings)
        keep_idx = 1
        for k in eachindex(net.delayed_bindings)
            fire_t, b = net.delayed_bindings[k]
            if fire_t <= t_f + 1.0e-12
                push!(triggered, b)
            else
                net.delayed_bindings[keep_idx] = (fire_t, b)
                keep_idx += 1
            end
        end
        resize!(net.delayed_bindings, keep_idx - 1)
    end
    return triggered
end

"""
    next_pending_delay_time(net::ControlNetwork) -> Float64

Returns the earliest future timestamp at which an armed `TimeDelayNode` or delayed
`ActuatorBinding` will mature, or `Inf` if none are pending. Enables zero-polling FEL
event scheduling.
"""
function next_pending_delay_time(net::ControlNetwork)::Float64
    t_min = Inf
    for node in net.nodes
        if node isa TimeDelayNode && !node.state && isfinite(node.pending_since)
            t_min = min(t_min, node.pending_since + node.delay_sec)
        end
    end
    for (fire_t, _) in net.delayed_bindings
        t_min = min(t_min, fire_t)
    end
    return t_min
end
