# Control Networks & Tabular Data (`ControlNetwork` & `SimTable`)

## Event-Driven PLC & Control Logic (`ControlNetwork`)

`SimCore.jl` includes a topologically sorted control logic DAG (`ControlNetwork`) modeled after FDS `&CTRL` interlocks and industrial PLCs:

- **Input Probes (`ControlInputState`):** Mutable boolean/scalar sensor states driven by detectors or zone thresholds (`set_control_input!`).
- **Strategy Nodes (`AbstractControlNode`):**
  - `LogicControlNode`: Combinational gates (`:ANY`, `:ALL`, `:AT_LEAST`, `:ONLY`, `:NOT`).
  - `TimeDelayNode`: Rising/falling propagation delays whose pending transition timestamps are queried via `next_pending_delay_time` so the Future Event List wakes at exact microsecond/picosecond edges without polling.
  - `DeadbandNode`: Hysteresis comparator (`low` / `high` setpoints) to prevent sensor chatter.
- **Actuator Bindings & Typed Commands:** `ActuatorBinding` emits typed `FluidCommand` records (`HookOpCode` + `target_id` + `float_arg` + `time`) onto `world.fluid_commands` or zone controllers when evaluated via `evaluate_control_network!`.

```julia
using SimCore

net = ControlNetwork()
add_control_node!(net, LogicControlNode(:alarm_or, :ANY, [:smoke_det_1, :heat_det_2]))
add_control_node!(net, TimeDelayNode(:damper_delay, :alarm_or, 5.0))
add_actuator_binding!(net, ActuatorBinding(:damper_delay, 1, :open_vent, 12.0, 0.0, true))
rebuild_control_topology!(net)

set_control_input!(net, :smoke_det_1, true, 120.0, 10.0)
cmds = evaluate_control_network!(net, 10.0)
nxt = next_pending_delay_time(net, 10.0)   # returns 15.0 for exact FEL wakeup
```

---

## Typed Simulation Tables (`SimTable`)

`SimTable` stores schema-validated tabular manifests, timetables, and lookup matrices directly inside `SimWorld.tables`, supporting primary-key $O(1)$ indexing alongside predicate queries and CSV serialization:

- **Inspection:** `nrows`, `ncols`, `get_table`, `get_row`, `get_row_by_key`, `get_col`, `get_cell`, `to_matrix`
- **Queries & Schedules:** `find_rows`, `find_first`, `get_next_scheduled_row`
- **Mutation & I/O:** `set_cell!`, `add_row!`, `rebuild_key_index!`, `parse_csv_table`, `table_to_csv`

```julia
using SimCore

csv_src = """
flight_id,scheduled_time,gate
FL101,30.0,G1
FL202,95.0,G2
"""
tbl = parse_csv_table("flights", csv_src; primary_key = "flight_id")
row = get_row_by_key(tbl, "FL202")
```
