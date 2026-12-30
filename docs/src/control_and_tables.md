# [Control Networks & Tabular Data](@id Control-and-Tables)

## Event-Driven PLC & Control Logic (`ControlNetwork`)

[`ControlNetwork`](@ref) is a topologically sorted control logic DAG modeled after industrial PLCs and FDS `&CTRL` interlocks:

- **Input Probes ([`ControlInputState`](@ref)):** Sensor boolean/scalar states updated via [`set_control_input!`](@ref).
- **Control Nodes ([`AbstractControlNode`](@ref)):**
  - [`LogicControlNode`](@ref): Combinational gates (`:ANY`, `:ALL`, `:AT_LEAST`, `:ONLY`, `:NOT`) with optional latching.
  - [`TimeDelayNode`](@ref): Rising-edge delay whose exact pending firing time is queried via [`next_pending_delay_time`](@ref) for zero-polling FEL wakeups.
  - [`DeadbandNode`](@ref): Hysteresis comparator (`low_setpoint` / `high_setpoint`) preventing sensor chatter.
- **Actuator Bindings ([`ActuatorBinding`](@ref)):** Emits typed [`FluidCommand`](@ref) actions when [`evaluate_control_network!`](@ref) detects a node transition.

```@example sc_ctrl
using SimCore

net = ControlNetwork()
add_control_node!(net, DeadbandNode(:high_temp, :temp_sensor, 50.0, 65.0; on_bound = :upper))
add_control_node!(net, LogicControlNode(:alarm_or, :ANY, [:high_temp, :smoke_det]))
add_control_node!(net, TimeDelayNode(:damper_delay, :alarm_or, 5.0))
add_actuator_binding!(net, ActuatorBinding(:damper_delay, :exhaust_fan_1, :start_fan;
                                           float_arg = 12.0, rearm_on_reset = true))

# Temperature crosses 68°C at t = 10.0s -> arms 5s delay for exact FEL wakeup at t = 15.0s
set_control_input!(net, :temp_sensor, true, 10.0; value = 68.0)
cmds_10 = evaluate_control_network!(net, 10.0)
wakeup_t = next_pending_delay_time(net)
println("t = 10.0s -> commands = ", length(cmds_10), " | next FEL wakeup = ", wakeup_t, "s")

# Evaluate at exact wakeup timestamp t = 15.0s -> fires exhaust fan actuator binding
cmds_15 = evaluate_control_network!(net, wakeup_t)
println("t = 15.0s -> fired target = :", cmds_15[1].target_id,
        ", action = :", cmds_15[1].action,
        ", op = ", actuator_action_to_opcode(cmds_15[1].action),
        ", flow = ", cmds_15[1].float_arg)
```

---

## Typed Simulation Tables (`SimTable` & `Tables.jl`)

[`SimTable`](@ref) stores typed manifests, arrival schedules, and SKU lookup matrices inside `SimWorld.tables`, supporting $O(1)$ primary-key indexing, predicate queries, CSV round-trips, and full `Tables.jl` conformance:

```@example sc_tbl
using SimCore, Tables

csv_src = """
order_id,release_time,sku,qty
ORD-101,15.0,ALPHA,4
ORD-102,42.5,BETA,2
ORD-103,75.0,ALPHA,6
"""
tbl = parse_csv_table("orders", csv_src; primary_key = :order_id)

# O(1) keyed lookup
row = get_row_by_key(tbl, "ORD-102")
println("Keyed lookup ORD-102: sku = ", row.sku, ", qty = ", row.qty)

# Filtered query + next scheduled release after t = 30.0s
alphas = find_rows(tbl, r -> r.sku == "ALPHA")
nxt    = get_next_scheduled_row(tbl, 30.0; time_col = :release_time)
println("ALPHA count = ", length(alphas), " | Next order after 30s = ", nxt.order_id)

# Standard Tables.jl column access
println("Total qty via Tables.getcolumn = ", sum(Tables.getcolumn(tbl, :qty)))
```

See `examples/06_control_network_interlocks.jl` and `examples/07_simtable_and_tables_interop.jl` for extended scripts.
