using Test
using SimCore

@testset "V2.2a: ZoneStateResidency, PackedEvent Tags & ShiftSchedule" begin
    @testset "1. PackedEvent SetupComplete & Lock-Free V2.2 Symbols" begin
        sc = SetupComplete(UInt64(99), 3, 42.5)
        pe = pack_event(sc)
        @test pe.kind === SimCore.EV_SETUP_COMPLETE
        @test unpack_event(pe) === sc
        @test default_event_priority_eps(sc) == Int32(-10)
        @test default_event_zone(sc) == Int32(3)

        for sym in (:ShiftChange, :BatchTimeout, :MaintenanceStart, :MaintenanceEnd,
                    :FailureClockCheck, :TransporterChargeDone)
            sid = intern_event_symbol(sym)
            @test UInt32(11) <= sid <= UInt32(16)
            @test event_symbol(sid) === sym
        end

        alloc_ev = @allocated pack_event(ScheduledChange{:ShiftChange}(2, 100.0))
        @test alloc_ev == 0
    end

    @testset "2. ZoneStateResidency 100% Conservation & Zero Allocation" begin
        r = ZoneStateResidency()
        record_residency!(r, 10.0, 0.0, 0.0, 0.0, 0.0, 2.0/10.0, 5.0/10.0, 0.0, 3.0/10.0, STATE_WORKING, 10.0)
        record_residency!(r, 5.0,  1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, STATE_OFF_SHIFT, 15.0)
        record_residency!(r, 5.0,  0.0, 0.2, 0.0, 0.4, 0.0, 0.4, 0.0, 0.0, STATE_FAILED, 20.0)

        sp = state_percentages(r)
        total_pct = sp.working_pct + sp.setup_pct + sp.starved_pct + sp.blocked_pct +
                    sp.waiting_resource_pct + sp.failed_pct + sp.off_shift_pct + sp.paused_pct
        @test isapprox(total_pct, 100.0; atol=1e-9)
        @test isapprox(sp.working_pct, 35.0; atol=1e-9)    # (5 + 2) / 20
        @test isapprox(sp.off_shift_pct, 25.0; atol=1e-9)  # 5 / 20
        @test isapprox(sp.blocked_pct, 10.0; atol=1e-9)    # 2 / 20
        @test isapprox(calendar_utilization(r), 0.35; atol=1e-9)
        @test isapprox(scheduled_utilization(r), 7.0 / 15.0; atol=1e-9)

        alloc_rec = @allocated record_residency!(r, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, STATE_WORKING, 21.0)
        @test alloc_rec == 0

        reset_residency!(r)
        @test r.elapsed_time == 0.0
    end

    @testset "3. ShiftSchedule Cyclic, Offset, Capacity-Scaling & Exceptions" begin
        wins = [
            ShiftWindow(100.0, 300.0; capacity_scale=1.0, kind=:work, label="Morning"),
            ShiftWindow(300.0, 350.0; capacity_scale=0.0, kind=:break, label="Lunch"),
            ShiftWindow(350.0, 500.0; capacity_scale=0.5, kind=:work, label="Afternoon"),
        ]
        excs = [ShiftWindow(900.0, 960.0; capacity_scale=0.0, kind=:maintenance, label="PM")]
        sched = ShiftSchedule(:day_shift, 1000.0, wins; start_offset_s=0.0, interruption_policy=INTERRUPT_PREEMPT_RESUME, exceptions=excs)

        a0, s0, _, l0, n0 = evaluate_shift_at(sched, 50.0)
        @test !a0 && s0 == 0.0 && l0 == "" && isapprox(n0, 100.0; atol=1e-9)

        a1, s1, _, l1, n1 = evaluate_shift_at(sched, 150.0)
        @test a1 && s1 == 1.0 && l1 == "Morning" && isapprox(n1, 300.0; atol=1e-9)

        a2, s2, k2, l2, n2 = evaluate_shift_at(sched, 310.0)
        @test !a2 && s2 == 0.0 && k2 === :break && l2 == "Lunch" && isapprox(n2, 350.0; atol=1e-9)

        a3, s3, _, l3, n3 = evaluate_shift_at(sched, 400.0)
        @test a3 && s3 == 0.5 && l3 == "Afternoon" && isapprox(n3, 500.0; atol=1e-9)

        a4, s4, k4, l4, n4 = evaluate_shift_at(sched, 920.0)
        @test !a4 && s4 == 0.0 && k4 === :maintenance && l4 == "PM" && isapprox(n4, 960.0; atol=1e-9)

        # Wrap into next cycle (t = 1150 => tc = 150)
        a5, s5, _, l5, n5 = evaluate_shift_at(sched, 1150.0)
        @test a5 && s5 == 1.0 && l5 == "Morning" && isapprox(n5, 1300.0; atol=1e-9)
    end

    @testset "4. V2.2b Port-Tagged EntityArrival Zero-Alloc Packing" begin
        @test sizeof(PackedEvent) == 48
        ev0 = EntityArrival(UInt64(11), 3, 1.25)
        @test ev0.port_idx == UInt16(0)
        ev1 = EntityArrival(UInt64(12), 3, 2.5, 5, false)
        @test ev1.port_idx == UInt16(0)
        ev2 = EntityArrival(UInt64(13), 4, 3.75, 2, false, UInt16(3))
        pe2 = pack_event(ev2)
        up2 = unpack_event(pe2)
        @test up2 isa EntityArrival
        @test up2.entity_id == UInt64(13) && up2.zone_id == 4 && up2.port_idx == UInt16(3)
        @test up2.priority == 2 && !up2.is_external && isapprox(up2.time, 3.75; atol=1e-12)
    end

    @testset "5. Fast-Path Residency, Opt-In Sample Buffers & Picosecond Parity" begin
        # Bit-exact parity between record_simple_residency! and full record_residency!
        r_full = ZoneStateResidency()
        r_fast = ZoneStateResidency()
        steps = [
            (2.5, 1.0, 0.0, 2.5, 3),
            (1.25, 0.0, 1.0, 3.75, 0),
            (0.75, 0.5, 0.5, 4.5, 1),
            (3.0, 1.0, 0.0, 7.5, 5),
        ]
        for (dt, fw, fs, t, ql) in steps
            dom = fw > 0.0 ? STATE_WORKING : STATE_STARVED
            record_residency!(r_full, dt, 0.0, 0.0, 0.0, 0.0, 0.0, fw, 0.0, fs, dom, t)
            r_full.max_queue_len = max(r_full.max_queue_len, ql)
            SimCore.record_simple_residency!(r_fast, dt, fw, fs, t, ql)
        end
        @test r_fast.working_time === r_full.working_time
        @test r_fast.starved_time === r_full.starved_time
        @test r_fast.elapsed_time === r_full.elapsed_time
        @test r_fast.active_time === r_full.active_time
        @test r_fast.longest_active_streak === r_full.longest_active_streak
        @test r_fast.max_queue_len == r_full.max_queue_len
        @test r_fast.last_state === r_full.last_state

        # Opt-in circular recent_service_samples / recent_wait_samples buffers
        s_off = SimStats()
        s_off.warmup_complete = true
        record_departure!(s_off, 1.0, 3.0)
        @test isempty(s_off.recent_service_samples)
        @test isempty(s_off.recent_wait_samples)
        @test s_off.total_departures == 1

        s_on = SimStats(; recent_sample_limit = 3)
        s_on.warmup_complete = true
        for i in 1:5
            record_departure!(s_on, Float64(i), Float64(2 * i))
        end
        @test length(s_on.recent_service_samples) == 3
        @test length(s_on.recent_wait_samples) == 3
        @test Set(s_on.recent_wait_samples) == Set([3.0, 4.0, 5.0])

        # to_picoseconds exact round-to-nearest-even & clamping parity
        for x in (0.0, 0.3, 0.1 + 0.1 + 0.1, 1.5e-12, 2.5e-12, -1.5e-12, 123456.789012345)
            @test to_picoseconds(x) == round(Int64, x * 1.0e12)
        end
        @test to_picoseconds(NaN) == typemax(Int64)
        @test to_picoseconds(Inf) == typemax(Int64)
        @test to_picoseconds(-Inf) == typemin(Int64)
    end
end
