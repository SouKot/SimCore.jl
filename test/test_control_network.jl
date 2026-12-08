# test_control_network.jl — Unit Tests for SimCore.ControlNetwork & FluidCommand (Sub-Phase 4C)

using SimCore
using Test

@testset "ControlNetwork & FluidCommand (Sub-Phase 4C)" begin

    @testset "LogicControlNode gates (ANY, ALL, AT_LEAST, ONLY, NOT, LATCH)" begin
        net = ControlNetwork([
            LogicControlNode(:g_any, :ANY, [:d1, :d2]),
            LogicControlNode(:g_all, :ALL, [:d1, :d2]),
            LogicControlNode(:g_kofn, :AT_LEAST, [:d1, :d2, :d3]; n_required=2),
            LogicControlNode(:g_only, :ONLY, [:d1, :d2]),
            LogicControlNode(:g_not, :NOT, [:d1]),
            LogicControlNode(:g_latch, :ANY, [:d2]; latch=true),
        ])

        # All false initially
        evaluate_control_network!(net, 0.0)
        @test !net.nodes[net.node_index[:g_any]].state
        @test !net.nodes[net.node_index[:g_all]].state
        @test !net.nodes[net.node_index[:g_kofn]].state
        @test !net.nodes[net.node_index[:g_only]].state
        @test net.nodes[net.node_index[:g_not]].state
        @test !net.nodes[net.node_index[:g_latch]].state

        # d1 = true
        set_control_input!(net, :d1, true, 1.0)
        evaluate_control_network!(net, 1.0)
        @test net.nodes[net.node_index[:g_any]].state
        @test !net.nodes[net.node_index[:g_all]].state
        @test !net.nodes[net.node_index[:g_kofn]].state
        @test net.nodes[net.node_index[:g_only]].state
        @test !net.nodes[net.node_index[:g_not]].state

        # d2 = true (now d1=true, d2=true) -> ALL & AT_LEAST(2) become true, ONLY becomes false, LATCH latches
        set_control_input!(net, :d2, true, 2.0)
        evaluate_control_network!(net, 2.0)
        @test net.nodes[net.node_index[:g_all]].state
        @test net.nodes[net.node_index[:g_kofn]].state
        @test !net.nodes[net.node_index[:g_only]].state
        @test net.nodes[net.node_index[:g_latch]].state
        @test net.nodes[net.node_index[:g_latch]].trip_time == 2.0

        # d2 = false -> latched node stays true
        set_control_input!(net, :d2, false, 3.0)
        evaluate_control_network!(net, 3.0)
        @test !net.nodes[net.node_index[:g_all]].state
        @test net.nodes[net.node_index[:g_latch]].state
    end

    @testset "TimeDelayNode & next_pending_delay_time FEL scheduling" begin
        net = ControlNetwork(
            [TimeDelayNode(:td1, :s1, 5.0; latch=false)],
            [ActuatorBinding(:td1, :FanA, :start_fan; float_arg=2.5)]
        )
        @test isinf(next_pending_delay_time(net))

        # Arm at t = 1.0
        set_control_input!(net, :s1, true, 1.0)
        fired1 = evaluate_control_network!(net, 1.0)
        @test isempty(fired1)
        @test !net.nodes[1].state
        @test next_pending_delay_time(net) ≈ 6.0

        # If input drops at t = 3.0 while unlatched, timer cancels cleanly
        set_control_input!(net, :s1, false, 3.0)
        evaluate_control_network!(net, 3.0)
        @test isinf(next_pending_delay_time(net))

        # Re-arm at t = 4.0 -> fires cleanly at t = 9.0
        set_control_input!(net, :s1, true, 4.0)
        evaluate_control_network!(net, 4.0)
        @test next_pending_delay_time(net) ≈ 9.0
        fired9 = evaluate_control_network!(net, 9.0)
        @test length(fired9) == 1
        @test fired9[1].target_id === :FanA
        @test fired9[1].float_arg ≈ 2.5
        @test isinf(next_pending_delay_time(net))
    end

    @testset "DeadbandNode hysteresis (:upper and :lower)" begin
        net = ControlNetwork([
            DeadbandNode(:db_hi, :temp, 310.0, 340.0; on_bound=:upper),
            DeadbandNode(:db_lo, :press, 50.0, 100.0; on_bound=:lower),
        ])
        set_control_input!(net, :temp, false, 0.0; value=325.0)
        set_control_input!(net, :press, false, 0.0; value=75.0)
        evaluate_control_network!(net, 0.0)
        @test !net.nodes[net.node_index[:db_hi]].state
        @test !net.nodes[net.node_index[:db_lo]].state

        # Exceed high setpoint (upper) and drop below low setpoint (lower)
        set_control_input!(net, :temp, true, 1.0; value=345.0)
        set_control_input!(net, :press, true, 1.0; value=45.0)
        evaluate_control_network!(net, 1.0)
        @test net.nodes[net.node_index[:db_hi]].state
        @test net.nodes[net.node_index[:db_lo]].state

        # Move back inside deadband -> both remain latched ON due to hysteresis
        set_control_input!(net, :temp, true, 2.0; value=325.0)
        set_control_input!(net, :press, true, 2.0; value=75.0)
        evaluate_control_network!(net, 2.0)
        @test net.nodes[net.node_index[:db_hi]].state
        @test net.nodes[net.node_index[:db_lo]].state

        # Cross reset boundary -> both turn OFF
        set_control_input!(net, :temp, true, 3.0; value=305.0)
        set_control_input!(net, :press, true, 3.0; value=105.0)
        evaluate_control_network!(net, 3.0)
        @test !net.nodes[net.node_index[:db_hi]].state
        @test !net.nodes[net.node_index[:db_lo]].state
    end

    @testset "Multi-stage topological sorting & cycle rejection" begin
        # Deliberately pass nodes in reverse dependency order: stage3 -> stage2 -> stage1
        net = ControlNetwork(
            [
                TimeDelayNode(:stage3, :stage2, 2.0),
                LogicControlNode(:stage2, :NOT, [:stage1]),
                LogicControlNode(:stage1, :ALL, [:d1, :d2]),
            ],
            [ActuatorBinding(:stage3, :Damper1, :close_vent)]
        )
        # Verify topological order: stage1 precedes stage2, stage2 precedes stage3
        @test net.node_index[:stage1] < net.node_index[:stage2] < net.node_index[:stage3]

        # Single-pass downstream propagation: stage1=false -> stage2=true immediately -> stage3 matures at t=2.0
        evaluate_control_network!(net, 0.0)
        @test !net.nodes[net.node_index[:stage1]].state
        @test net.nodes[net.node_index[:stage2]].state
        @test next_pending_delay_time(net) ≈ 2.0
        fired = evaluate_control_network!(net, 2.0)
        @test length(fired) == 1
        @test fired[1].target_id === :Damper1
        @test fired[1].action === :close_vent

        # Cycle detection
        @test_throws ArgumentError ControlNetwork([
            LogicControlNode(:a, :ANY, [:b]),
            LogicControlNode(:b, :ANY, [:a]),
        ])
    end

end
