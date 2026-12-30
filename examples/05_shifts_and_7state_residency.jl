# 05_shifts_and_7state_residency.jl — Shift Calendars & SEMI E10 7-State Residency
#
# Demonstrates:
#   - Cyclic `ShiftSchedule` with `ShiftWindow` work/break intervals + holiday exceptions
#   - Zero-allocation `evaluate_shift_at` stepping across exact shift boundaries
#   - Mutually-exclusive 8-state `ZoneStateResidency` accounting (`record_residency!`,
#     `state_percentages`, `scheduled_utilization`, `calendar_utilization`, `reset_residency!`)

using SimCore

println("=== SimCore Example 5: Shift Calendars & 7-State Residency ===")

# 1. Define a repeating 24-hour (86,400 s) two-shift schedule with a 1-hour lunch break
#    and a reduced-staffing night shift (50% capacity), plus a 2-hour planned maintenance exception.
const HOUR = 3600.0
windows = [
    ShiftWindow(0.0 * HOUR,  4.0 * HOUR; capacity_scale = 1.0, kind = :work,  label = "Morning Shift A"),
    ShiftWindow(4.0 * HOUR,  5.0 * HOUR; capacity_scale = 0.0, kind = :break, label = "Lunch Break"),
    ShiftWindow(5.0 * HOUR,  9.0 * HOUR; capacity_scale = 1.0, kind = :work,  label = "Morning Shift B"),
    ShiftWindow(9.0 * HOUR, 17.0 * HOUR; capacity_scale = 0.5, kind = :work,  label = "Swing Half-Cap"),
    ShiftWindow(17.0 * HOUR, 24.0 * HOUR; capacity_scale = 0.0, kind = :off,  label = "Overnight Closed"),
]
exceptions = [
    ShiftWindow(6.0 * HOUR, 8.0 * HOUR; capacity_scale = 0.0, kind = :maintenance, label = "Planned PM"),
]
sched = ShiftSchedule(:plant_24h, 24.0 * HOUR, windows;
                      exceptions = exceptions,
                      interruption_policy = INTERRUPT_PREEMPT_RESUME)

println("\n[1] Stepping across exact shift transitions over 24 hours via evaluate_shift_at:")
let t = 0.0, t_end = 24.0 * HOUR, transitions = 0
    while t < t_end
        active, scale, kind, label, next_t = evaluate_shift_at(sched, t)
        seg_end = min(next_t, t_end)
        println("  t = [", lpad(round(t / HOUR; digits = 1), 4), "h, ",
                lpad(round(seg_end / HOUR; digits = 1), 4), "h) -> ",
                rpad(label, 18), " | active=", rpad(string(active), 5),
                " | scale=", scale, " | kind=:", kind)
        t = seg_end
        transitions += 1
        @assert transitions <= 32 "Unexpected infinite shift loop"
    end
end

# 2. Accumulate mutually-exclusive 7-state residency over an 8-hour day (28,800 s)
#    Illustrates why `scheduled_utilization` differs from `calendar_utilization`.
res = ZoneStateResidency()
# 0..10,800s (3h): Working
record_residency!(res, 10_800.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, STATE_WORKING, 10_800.0)
# 10,800..12,600s (0.5h): Setup changeover
record_residency!(res,  1_800.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, STATE_SETUP,   12_600.0)
# 12,600..14,400s (0.5h): Waiting on shared operator pool
record_residency!(res,  1_800.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, STATE_WAITING_RESOURCE, 14_400.0)
# 14,400..18,000s (1.0h): Off-shift lunch break
record_residency!(res,  3_600.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, STATE_OFF_SHIFT, 18_000.0)
# 18,000..21,600s (1.0h): Downstream blocked
record_residency!(res,  3_600.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, STATE_BLOCKED, 21_600.0)
# 21,600..23,400s (0.5h): Failed / under repair
record_residency!(res,  1_800.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, STATE_FAILED,  23_400.0)
# 23,400..28,800s (1.5h): Starved (idle waiting for work)
record_residency!(res,  5_400.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, STATE_STARVED, 28_800.0)

pcts = state_percentages(res)
sched_u = scheduled_utilization(res)
cal_u   = calendar_utilization(res)

println("\n[2] 7-State Residency Breakdown (8-hour horizon):")
println("  Working:          ", round(pcts.working_pct; digits = 2), "%")
println("  Setup:            ", round(pcts.setup_pct; digits = 2), "%")
println("  Waiting Resource: ", round(pcts.waiting_resource_pct; digits = 2), "%")
println("  Blocked:          ", round(pcts.blocked_pct; digits = 2), "%")
println("  Failed:           ", round(pcts.failed_pct; digits = 2), "%")
println("  Starved:          ", round(pcts.starved_pct; digits = 2), "%")
println("  Off-Shift:        ", round(pcts.off_shift_pct; digits = 2), "%")
println("  Calendar Util:    ", round(100 * cal_u; digits = 2), "%  (Working / 8h total)")
println("  Scheduled Util:   ", round(100 * sched_u; digits = 2), "%  (Working / 7h scheduled open)")
println("  Longest Active:   ", round(res.longest_active_streak / HOUR; digits = 2), " h")

tot_pct = pcts.working_pct + pcts.setup_pct + pcts.waiting_resource_pct +
          pcts.blocked_pct + pcts.failed_pct + pcts.starved_pct +
          pcts.off_shift_pct + pcts.paused_pct
@assert isapprox(tot_pct, 100.0; atol = 1e-9)
@assert isapprox(cal_u, 3.0 / 8.0; atol = 1e-9)
@assert isapprox(sched_u, 3.0 / 7.0; atol = 1e-9)
@assert isapprox(res.longest_active_streak, 4.0 * HOUR; atol = 1e-9)

# Reset cleanly (e.g. after warmup)
reset_residency!(res, 28_800.0)
@assert res.elapsed_time == 0.0
println("\nAll shift & residency assertions passed.")
