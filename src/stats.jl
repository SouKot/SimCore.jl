"""
    stats.jl — Simulation statistics accumulator

`SimStats` collects per-run statistics for DES validation:
  - Queue length samples (for mean L and Lq)
  - Wait/sojourn time samples (for mean W and Wq)
  - Server utilisation
  - Event and entity counts

Statistics are collected only after warm-up (Welch method trigger or
fixed warm-up period). The caller controls when sampling begins.

Design ref: Validation test cases DES-S-01..09
"""

"""
    SimStats

Accumulates simulation output statistics.
All mutable fields — updated in the simulation hot path.

# Fields
- `total_events::Int`: total events processed (including warmup)
- `total_arrivals::Int`: total entity arrivals (system-wide)
- `total_departures::Int`: total entity departures (system-wide)
- `blocked_count::Int`: entities rejected due to finite buffer (M/M/1/K)
- `queue_length_sum::Float64`: area-under-L(t) for mean L computation
- `queue_length_samples::Int`: number of L samples
- `wait_time_sum::Float64`: sum of individual wait times (for mean Wq)
- `wait_time_samples::Int`: number of Wq samples
- `sojourn_time_sum::Float64`: sum of individual sojourn times (for mean W)
- `sojourn_time_samples::Int`: number of W samples
- `busy_time::Float64`: total server busy time (for utilisation ρ)
- `uptime::Float64`: total machine uptime (> 0 when servers available; for availability A)
- `elapsed_sim_time::Float64`: total simulated time of this stats window
- `warmup_complete::Bool`: flag — only record after warmup
- `recent_service_samples::Vector{Float64}`: buffer of recent individual service time observations
- `recent_wait_samples::Vector{Float64}`: buffer of recent individual queue wait time observations
"""
@enum StationState::UInt8 begin
    STATE_OFF_SHIFT        = 1
    STATE_FAILED           = 2
    STATE_PAUSED           = 3
    STATE_BLOCKED          = 4
    STATE_SETUP            = 5
    STATE_WORKING          = 6
    STATE_WAITING_RESOURCE = 7
    STATE_STARVED          = 8
end

"""
    InterruptionPolicy

Enum controlling how an active job is handled when a failure or off-shift boundary interrupts a station:
- `INTERRUPT_FINISH_CURRENT`: complete the active job before pausing/repairing.
- `INTERRUPT_PREEMPT_RESUME`: suspend immediately and resume remaining service time later.
- `INTERRUPT_PREEMPT_RESTART`: abort and restart service from scratch when available.
- `INTERRUPT_PREEMPT_SCRAP`: abort and discard the interrupted item (`scrapped_count += 1`).
"""
@enum InterruptionPolicy::UInt8 begin
    INTERRUPT_FINISH_CURRENT  = 1
    INTERRUPT_PREEMPT_RESUME  = 2
    INTERRUPT_PREEMPT_RESTART = 3
    INTERRUPT_PREEMPT_SCRAP   = 4
end

"""
    ZoneStateResidency

Zero-allocation mutually-exclusive 7-state (+ paused) station time accumulator
and active-period bottleneck tracker (SEMI E10 / Roser-Nakano-Tanaka compliant).
"""
mutable struct ZoneStateResidency
    off_shift_time        :: Float64
    failed_time           :: Float64
    paused_time           :: Float64
    blocked_time          :: Float64
    setup_time            :: Float64
    working_time          :: Float64
    waiting_resource_time :: Float64
    starved_time          :: Float64
    elapsed_time          :: Float64
    last_state            :: StationState
    active_streak_start   :: Float64
    active_time           :: Float64
    longest_active_streak :: Float64
    bottleneck_time       :: Float64
    max_queue_len         :: Int
    scrapped_count        :: Int
end

ZoneStateResidency() = ZoneStateResidency(
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    STATE_STARVED, NaN, 0.0, 0.0, 0.0, 0, 0,
)

"""
    reset_residency!(r::ZoneStateResidency, t::Float64 = 0.0) -> ZoneStateResidency

Zero all 8 state residency accumulators and active-streak counters on `r` (for example,
at warm-up completion or model reset).
"""
@inline function reset_residency!(r::ZoneStateResidency, t::Float64 = 0.0)
    r.off_shift_time        = 0.0
    r.failed_time           = 0.0
    r.paused_time           = 0.0
    r.blocked_time          = 0.0
    r.setup_time            = 0.0
    r.working_time          = 0.0
    r.waiting_resource_time = 0.0
    r.starved_time          = 0.0
    r.elapsed_time          = 0.0
    r.active_streak_start   = isnan(r.active_streak_start) ? NaN : t
    r.active_time           = 0.0
    r.longest_active_streak = 0.0
    r.bottleneck_time       = 0.0
    r.max_queue_len         = 0
    r.scrapped_count        = 0
    return r
end

@inline function _is_active_bottleneck_state(st::StationState)::Bool
    return st === STATE_WORKING || st === STATE_SETUP ||
           st === STATE_FAILED || st === STATE_WAITING_RESOURCE
end

"""
    record_residency!(r::ZoneStateResidency, dt, f_off, f_fail, f_pause, f_block,
                      f_setup, f_work, f_wres, f_starve, dom_state, t) -> ZoneStateResidency

Accumulate fractional mutually-exclusive 8-state slot residency over `[t - dt, t]` and
update Roser-Nakano-Tanaka uninterrupted active-period streaks.
"""
@inline function record_residency!(
    r::ZoneStateResidency,
    dt::Float64,
    f_off::Float64,
    f_fail::Float64,
    f_pause::Float64,
    f_block::Float64,
    f_setup::Float64,
    f_work::Float64,
    f_wres::Float64,
    f_starve::Float64,
    dom_state::StationState,
    t::Float64,
)
    dt <= 0.0 && return r
    r.off_shift_time        += f_off * dt
    r.failed_time           += f_fail * dt
    r.paused_time           += f_pause * dt
    r.blocked_time          += f_block * dt
    r.setup_time            += f_setup * dt
    r.working_time          += f_work * dt
    r.waiting_resource_time += f_wres * dt
    r.starved_time          += f_starve * dt
    r.elapsed_time          += dt

    active_frac = f_work + f_setup + f_fail + f_wres
    if active_frac > 0.0
        r.active_time += active_frac * dt
        if isnan(r.active_streak_start)
            r.active_streak_start = t - dt
        end
        streak = t - r.active_streak_start
        if streak > r.longest_active_streak
            r.longest_active_streak = streak
        end
    else
        r.active_streak_start = NaN
    end
    r.last_state = dom_state
    return r
end

"""
    record_simple_residency!(r::ZoneStateResidency, dt, f_work, f_starve, t, qlen) -> ZoneStateResidency

Fast-path specialization of [`record_residency!`](@ref) when only working and starved
slots are non-zero (`off_shift = failed = paused = blocked = setup = waiting_resource = 0`).
Produces bit-exact identical state accumulators and active-period streaks with minimal work.
"""
@inline function record_simple_residency!(
    r::ZoneStateResidency,
    dt::Float64,
    f_work::Float64,
    f_starve::Float64,
    t::Float64,
    qlen::Int,
)
    r.elapsed_time += dt
    qlen > r.max_queue_len && (r.max_queue_len = qlen)
    if f_work > 0.0
        wdt = f_work == 1.0 ? dt : (f_work * dt)
        r.working_time += wdt
        f_starve > 0.0 && (r.starved_time += f_starve * dt)
        r.active_time += wdt
        if isnan(r.active_streak_start)
            r.active_streak_start = t - dt
        end
        streak = t - r.active_streak_start
        streak > r.longest_active_streak && (r.longest_active_streak = streak)
        r.last_state = STATE_WORKING
    else
        r.starved_time += f_starve == 1.0 ? dt : (f_starve * dt)
        r.active_streak_start = NaN
        r.last_state = STATE_STARVED
    end
    return r
end

"""
    state_percentages(r::ZoneStateResidency) -> NamedTuple

Return percentage breakdowns (`0.0..100.0`) across all 8 residency buckets:
`working_pct`, `setup_pct`, `starved_pct`, `blocked_pct`, `waiting_resource_pct`,
`failed_pct`, `off_shift_pct`, and `paused_pct`.
"""
@inline function state_percentages(r::ZoneStateResidency)
    tot = r.elapsed_time
    if tot <= 0.0
        return (
            working_pct = 0.0,
            setup_pct = 0.0,
            starved_pct = 0.0,
            blocked_pct = 0.0,
            waiting_resource_pct = 0.0,
            failed_pct = 0.0,
            off_shift_pct = 0.0,
            paused_pct = 0.0,
        )
    end
    inv = 100.0 / tot
    return (
        working_pct          = r.working_time * inv,
        setup_pct            = r.setup_time * inv,
        starved_pct          = r.starved_time * inv,
        blocked_pct          = r.blocked_time * inv,
        waiting_resource_pct = r.waiting_resource_time * inv,
        failed_pct           = r.failed_time * inv,
        off_shift_pct        = r.off_shift_time * inv,
        paused_pct           = r.paused_time * inv,
    )
end

"""
    scheduled_utilization(r::ZoneStateResidency) -> Float64

Return productive working utilization over scheduled open time:
`working_time / (elapsed_time - off_shift_time - paused_time)` clamped to `[0.0, 1.0]`.
"""
@inline function scheduled_utilization(r::ZoneStateResidency)::Float64
    sched = r.elapsed_time - r.off_shift_time - r.paused_time
    return sched > 0.0 ? clamp(r.working_time / sched, 0.0, 1.0) : 0.0
end

"""
    calendar_utilization(r::ZoneStateResidency) -> Float64

Return productive working utilization over total calendar time:
`working_time / elapsed_time` clamped to `[0.0, 1.0]`.
"""
@inline function calendar_utilization(r::ZoneStateResidency)::Float64
    return r.elapsed_time > 0.0 ? clamp(r.working_time / r.elapsed_time, 0.0, 1.0) : 0.0
end

mutable struct SimStats
    total_events           :: Int
    total_arrivals         :: Int
    total_departures       :: Int
    blocked_count          :: Int
    queue_length_sum       :: Float64
    queue_length_samples   :: Int
    wait_time_sum          :: Float64
    wait_time_samples      :: Int
    sojourn_time_sum       :: Float64
    sojourn_time_samples   :: Int
    busy_time              :: Float64
    uptime                 :: Float64   # machine uptime: Σ dt where num_servers > 0
    elapsed_sim_time       :: Float64
    warmup_complete        :: Bool
    recent_service_samples :: Vector{Float64}
    recent_wait_samples    :: Vector{Float64}
    recent_sample_cursor   :: Int
    recent_sample_limit    :: Int
    residency              :: ZoneStateResidency
end

"""
    SimStats(; recent_sample_limit::Int = 0) -> SimStats

Create a fresh statistics accumulator (all zeros, warmup incomplete).
Set `recent_sample_limit > 0` (e.g. `20_000`) to enable per-departure circular buffers
in `recent_service_samples` and `recent_wait_samples` for live histogram telemetry.
"""
SimStats(; recent_sample_limit::Int = 0) = SimStats(0, 0, 0, 0,
                      0.0, 0, 0.0, 0, 0.0, 0,
                      0.0, 0.0, 0.0, false,
                      Float64[], Float64[], 0, max(0, recent_sample_limit),
                      ZoneStateResidency())

SimStats(total_events::Int, total_arrivals::Int, total_departures::Int, blocked_count::Int,
         queue_length_sum::Float64, queue_length_samples::Int, wait_time_sum::Float64, wait_time_samples::Int,
         sojourn_time_sum::Float64, sojourn_time_samples::Int, busy_time::Float64, uptime::Float64,
         elapsed_sim_time::Float64, warmup_complete::Bool) =
    SimStats(total_events, total_arrivals, total_departures, blocked_count,
             queue_length_sum, queue_length_samples, wait_time_sum, wait_time_samples,
             sojourn_time_sum, sojourn_time_samples, busy_time, uptime, elapsed_sim_time, warmup_complete,
             Float64[], Float64[], 0, 0, ZoneStateResidency())

SimStats(total_events::Int, total_arrivals::Int, total_departures::Int, blocked_count::Int,
         queue_length_sum::Float64, queue_length_samples::Int, wait_time_sum::Float64, wait_time_samples::Int,
         sojourn_time_sum::Float64, sojourn_time_samples::Int, busy_time::Float64, uptime::Float64,
         elapsed_sim_time::Float64, warmup_complete::Bool,
         recent_service_samples::Vector{Float64}, recent_wait_samples::Vector{Float64}) =
    SimStats(total_events, total_arrivals, total_departures, blocked_count,
             queue_length_sum, queue_length_samples, wait_time_sum, wait_time_samples,
             sojourn_time_sum, sojourn_time_samples, busy_time, uptime, elapsed_sim_time, warmup_complete,
             recent_service_samples, recent_wait_samples, 0, 20_000, ZoneStateResidency())

"""
    reset_stats!(stats)

Reset all counters to zero and mark warmup as incomplete.
"""
function reset_stats!(stats::SimStats)
    stats.total_events         = 0
    stats.total_arrivals       = 0
    stats.total_departures     = 0
    stats.blocked_count        = 0
    stats.queue_length_sum     = 0.0
    stats.queue_length_samples = 0
    stats.wait_time_sum        = 0.0
    stats.wait_time_samples    = 0
    stats.sojourn_time_sum     = 0.0
    stats.sojourn_time_samples = 0
    stats.busy_time            = 0.0
    stats.uptime               = 0.0
    stats.elapsed_sim_time     = 0.0
    stats.warmup_complete      = false
    empty!(stats.recent_service_samples)
    empty!(stats.recent_wait_samples)
    stats.recent_sample_cursor = 0
    reset_residency!(stats.residency)
    return stats
end

# ── Recording functions (called from SimDES event handlers) ───────────────────

"""
    record_arrival!(stats)

Increment arrival count. Call when an entity enters the system.
"""
@inline function record_arrival!(stats::SimStats)
    stats.total_events   += 1
    stats.total_arrivals += 1
    return stats
end

"""
    record_departure!(stats, wait_time, sojourn_time)

Record a departing entity's wait time (Wq) and sojourn time (W).
Only records if warmup is complete.
"""
@inline function record_departure!(stats::SimStats, wait_time::Float64, sojourn_time::Float64)
    stats.total_events    += 1
    stats.total_departures += 1
    lim = stats.recent_sample_limit
    if lim > 0
        srv_time = max(0.0, sojourn_time - wait_time)
        if length(stats.recent_service_samples) < lim
            push!(stats.recent_service_samples, srv_time)
        else
            idx = stats.recent_sample_cursor + 1
            idx > lim && (idx = 1)
            stats.recent_sample_cursor = idx
            @inbounds stats.recent_service_samples[idx] = srv_time
        end
        if length(stats.recent_wait_samples) < lim
            push!(stats.recent_wait_samples, wait_time)
        else
            idx = stats.recent_sample_cursor
            (idx < 1 || idx > lim) && (idx = 1)
            @inbounds stats.recent_wait_samples[idx] = wait_time
        end
    end
    stats.warmup_complete || return stats
    stats.wait_time_sum        += wait_time
    stats.wait_time_samples    += 1
    stats.sojourn_time_sum     += sojourn_time
    stats.sojourn_time_samples += 1
    return stats
end

"""
    record_queue_length!(stats, length, dt)

Record the current queue length `length` observed for a time interval `dt`.
Uses the time-average formula: L̄ = (Σ L·Δt) / total_time.
Only records if warmup is complete.
"""
@inline function record_queue_length!(stats::SimStats, length::Int, dt::Float64)
    stats.warmup_complete || return stats
    stats.queue_length_sum     += length * dt
    stats.queue_length_samples += 1
    stats.elapsed_sim_time     += dt
    return stats
end

"""
    record_utilization!(stats, busy_dt)

Record a time interval `busy_dt` during which the server was busy.
"""
@inline function record_utilization!(stats::SimStats, busy_dt::Float64)
    stats.warmup_complete || return stats
    stats.busy_time += busy_dt
    return stats
end

"""
    record_uptime!(stats, dt)

Record time interval `dt` during which the resource was available (num_servers > 0).
Used to compute machine availability: A = uptime / elapsed_sim_time.
"""
@inline function record_uptime!(stats::SimStats, dt::Float64)
    stats.warmup_complete || return stats
    stats.uptime += dt
    return stats
end

"""
    record_blocked!(stats)

Record one entity rejected due to finite buffer.
"""
@inline function record_blocked!(stats::SimStats)
    stats.total_events   += 1
    stats.total_arrivals += 1   # blocked = arrival attempt that was rejected
    stats.blocked_count  += 1
    return stats
end

# ── Derived metrics ────────────────────────────────────────────────────────────

"""
    mean_queue_length(stats) -> Float64

Time-average mean number of entities in system (L).
Returns `NaN` if no samples collected.
"""
mean_queue_length(stats::SimStats) =
    stats.elapsed_sim_time > 0.0 ?
    stats.queue_length_sum / stats.elapsed_sim_time : NaN

"""
    mean_wait_time(stats) -> Float64

Sample-average mean waiting time in queue (Wq) in simulated seconds.
Returns `NaN` if no samples collected.
"""
mean_wait_time(stats::SimStats) =
    stats.wait_time_samples > 0 ?
    stats.wait_time_sum / stats.wait_time_samples : NaN

"""
    mean_sojourn_time(stats) -> Float64

Sample-average mean time in system (W) in simulated seconds.
Returns `NaN` if no samples collected.
"""
mean_sojourn_time(stats::SimStats) =
    stats.sojourn_time_samples > 0 ?
    stats.sojourn_time_sum / stats.sojourn_time_samples : NaN

"""
    utilization(stats) -> Float64

Server utilisation ρ = busy_time / elapsed_sim_time.
Returns `NaN` if no time has elapsed.
"""
utilization(stats::SimStats) =
    stats.elapsed_sim_time > 0.0 ?
    stats.busy_time / stats.elapsed_sim_time : NaN

"""
    blocking_probability(stats) -> Float64

Fraction of arrivals that were blocked (for M/M/1/K finite buffer).
Returns 0.0 if no arrivals.
"""
blocking_probability(stats::SimStats) =
    stats.total_arrivals > 0 ?
    stats.blocked_count / stats.total_arrivals : 0.0

"""
    sim_summary(stats) -> NamedTuple

Return all derived metrics as a named tuple for easy inspection.
Named `sim_summary` (not `summary`) to avoid shadowing `Base.summary`.

# Example
```julia
sm = sim_summary(stats)
println("L=\$(sm.L)  Wq=\$(sm.Wq)  util=\$(sm.utilization)")
```
"""
function sim_summary(stats::SimStats)
    sp = state_percentages(stats.residency)
    return (
        L                     = mean_queue_length(stats),
        Wq                    = mean_wait_time(stats),
        W                     = mean_sojourn_time(stats),
        utilization           = utilization(stats),
        scheduled_utilization = scheduled_utilization(stats.residency),
        blocking_prob         = blocking_probability(stats),
        total_arrivals        = stats.total_arrivals,
        total_departures      = stats.total_departures,
        blocked_count         = stats.blocked_count,
        total_events          = stats.total_events,
        max_queue_len         = stats.residency.max_queue_len,
        scrapped_count        = stats.residency.scrapped_count,
        working_pct           = sp.working_pct,
        setup_pct             = sp.setup_pct,
        starved_pct           = sp.starved_pct,
        blocked_pct           = sp.blocked_pct,
        waiting_resource_pct  = sp.waiting_resource_pct,
        failed_pct            = sp.failed_pct,
        off_shift_pct         = sp.off_shift_pct,
        paused_pct            = sp.paused_pct,
    )
end

