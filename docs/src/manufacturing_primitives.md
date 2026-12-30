# [Manufacturing & Shift Primitives](@id Manufacturing-and-Shifts)

## 7-State Station Residency & Bottleneck Accounting

`SimCore.jl` provides mutually-exclusive station residency accounting ([`ZoneStateResidency`](@ref), attached to `SimStats.residency`) aligned with SEMI E10 state decomposition and Roser-Nakano-Tanaka active-period bottleneck detection:

- **`StationState` enum**: `STATE_OFF_SHIFT`, `STATE_FAILED`, `STATE_PAUSED`, `STATE_BLOCKED`, `STATE_SETUP`, `STATE_WORKING`, `STATE_WAITING_RESOURCE`, `STATE_STARVED`
- **`InterruptionPolicy` enum**: `INTERRUPT_FINISH_CURRENT`, `INTERRUPT_PREEMPT_RESUME`, `INTERRUPT_PREEMPT_RESTART`, `INTERRUPT_PREEMPT_SCRAP`

### Worked Example: Scheduled vs. Calendar Utilization

Notice how `scheduled_utilization` excludes off-shift breaks (`Working / Scheduled Open Time`), whereas `calendar_utilization` divides by total wall horizon (`Working / Elapsed Time`):

```@example sc_mfg
using SimCore

res = ZoneStateResidency()
# 3h Working, 0.5h Setup, 1h Off-Shift break, 0.5h Blocked, 1h Failed, 2h Starved (8h total)
record_residency!(res, 10_800.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, STATE_WORKING,   10_800.0)
record_residency!(res,  1_800.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, STATE_SETUP,     12_600.0)
record_residency!(res,  3_600.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, STATE_OFF_SHIFT, 16_200.0)
record_residency!(res,  1_800.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, STATE_BLOCKED,   18_000.0)
record_residency!(res,  3_600.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, STATE_FAILED,    21_600.0)
record_residency!(res,  7_200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, STATE_STARVED,   28_800.0)

pcts = state_percentages(res)
println("Working: ", pcts.working_pct, "% | Setup: ", pcts.setup_pct,
        "% | Off-Shift: ", pcts.off_shift_pct, "% | Failed: ", pcts.failed_pct, "%")
println("Calendar utilization:  ", round(100 * calendar_utilization(res); digits = 1), "%")
println("Scheduled utilization: ", round(100 * scheduled_utilization(res); digits = 1), "%")
```

---

## Shift Calendars (`ShiftSchedule` & `evaluate_shift_at`)

[`ShiftSchedule`](@ref) models repeating cyclic (`cycle_length > 0`) or one-shot calendars composed of [`ShiftWindow`](@ref) intervals plus optional `exceptions` for holidays or planned maintenance. Calling [`evaluate_shift_at`](@ref) returns `(active, scale, kind, label, next_change_t)` with zero heap allocations so simulation engines jump directly from shift boundary to shift boundary:

```@example sc_mfg
wins = [
    ShiftWindow(0.0,  4.0; capacity_scale = 1.0, kind = :work,  label = "Morning"),
    ShiftWindow(4.0,  5.0; capacity_scale = 0.0, kind = :break, label = "Lunch"),
    ShiftWindow(5.0,  8.0; capacity_scale = 0.5, kind = :work,  label = "Half-Staff"),
]
sched = ShiftSchedule(:day_8h, 8.0, wins; interruption_policy = INTERRUPT_PREEMPT_RESUME)

let t = 0.0
    while t < 8.0
        active, scale, kind, label, next_t = evaluate_shift_at(sched, t)
        println("  [$t, $next_t) -> $label (active=$active, scale=$scale, kind=:$kind)")
        t = next_t
    end
end
```

See `examples/05_shifts_and_7state_residency.jl` for a full 24-hour multi-shift + planned maintenance exception script.
