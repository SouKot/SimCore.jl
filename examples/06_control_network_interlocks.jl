# 06_control_network_interlocks.jl — Event-Driven PLC & Safety Interlocks
#
# Demonstrates:
#   - Building a topological `ControlNetwork` DAG with:
#       * `DeadbandNode` (hysteresis temperature comparator preventing chatter)
#       * `LogicControlNode` (`:ANY` / `:ALL` combinational gates)
#       * `TimeDelayNode` (debounce / actuation delay)
#       * `ActuatorBinding` emitting typed `FluidCommand` / `HookOpCode` actions
#   - Exact zero-polling FEL wakeup scheduling via `next_pending_delay_time`

using SimCore

println("=== SimCore Example 6: ControlNetwork PLC Interlocks ===")

net = ControlNetwork()

# 1. Hysteresis sensor comparator: trips ON when temp >= 65°C, clears only below 50°C
add_control_node!(net, DeadbandNode(:high_temp, :temp_sensor, 50.0, 65.0; on_bound = :upper))

# 2. OR-gate combining high temperature OR manual smoke detector trip
add_control_node!(net, LogicControlNode(:hazard_detected, :ANY, [:high_temp, :smoke_det]; latch = false))

# 3. 5-second debounce delay before starting emergency exhaust fan
add_control_node!(net, TimeDelayNode(:fan_delay, :hazard_detected, 5.0; latch = false))

# 4. Bind delayed output to physical exhaust fan actuator (8.5 m³/s)
add_actuator_binding!(net, ActuatorBinding(:fan_delay, :exhaust_fan_1, :start_fan;
                                           float_arg = 8.5, rearm_on_reset = true))

# Step A: Temp rises to 60°C (below high setpoint 65°C) -> no alarm
set_control_input!(net, :temp_sensor, false, 2.0; value = 60.0)
cmds = evaluate_control_network!(net, 2.0)
@assert isempty(cmds)
@assert isinf(next_pending_delay_time(net))
println("  t =  2.0 s | T = 60.0°C -> idle (0 commands)")

# Step B: Temp crosses 68°C at t = 10.0s -> Deadband trips -> Logic trips -> Delay arms for t = 15.0s
set_control_input!(net, :temp_sensor, true, 10.0; value = 68.0)
cmds = evaluate_control_network!(net, 10.0)
nxt  = next_pending_delay_time(net)
@assert isempty(cmds)
@assert isapprox(nxt, 15.0; atol = 1e-9)
println("  t = 10.0 s | T = 68.0°C -> alarm armed, exact FEL wakeup scheduled at t = ", nxt, " s")

# Step C: Temp dips slightly to 55°C at t = 12.0s (still inside deadband [50, 65]) -> stays armed!
set_control_input!(net, :temp_sensor, true, 12.0; value = 55.0)
cmds = evaluate_control_network!(net, 12.0)
@assert isempty(cmds)
@assert isapprox(next_pending_delay_time(net), 15.0; atol = 1e-9)
println("  t = 12.0 s | T = 55.0°C -> deadband holds ON, wakeup remains t = 15.0 s")

# Step D: Wake up at exact t = 15.0s -> TimeDelay fires -> ActuatorBinding triggers!
cmds = evaluate_control_network!(net, 15.0)
@assert length(cmds) == 1
cmd = cmds[1]
op  = actuator_action_to_opcode(cmd.action)
@assert cmd.target_id === :exhaust_fan_1
@assert cmd.action === :start_fan && op !== nothing
@assert isapprox(cmd.float_arg, 8.5; atol = 1e-9)
println("  t = 15.0 s | FIRED -> target=:", cmd.target_id,
        " action=:", cmd.action, " op=", op, " flow=", cmd.float_arg, " m³/s")

# Step E: Temp drops below low setpoint (45°C < 50°C) at t = 30.0s -> Deadband clears
set_control_input!(net, :temp_sensor, false, 30.0; value = 45.0)
evaluate_control_network!(net, 30.0)
@assert !net.nodes[net.node_index[:high_temp]].state
println("  t = 30.0 s | T = 45.0°C -> deadband cleared cleanly")
println("\nAll ControlNetwork assertions passed.")
