using Test
using SimCore
using Random: rand

@testset "Task 1.3: Exact Student-t, Welch Isolation, Availability & Core Primitives" begin
    @testset "Exact _t_critical(df, alpha) and 0 B allocation" begin
        # Exact analytical / NIST / SciPy reference values
        refs = [
            (1,    0.025, 12.7062047364),
            (2,    0.025,  4.30265272991),
            (3,    0.025,  3.18244630528),
            (5,    0.025,  2.57058183564),
            (10,   0.025,  2.22813885199),
            (11,   0.025,  2.20098516009),
            (12,   0.025,  2.17881282966),
            (15,   0.025,  2.13144954556),
            (20,   0.025,  2.08596344727),
            (29,   0.025,  2.04522964213),
            (30,   0.025,  2.04227245630),
            (120,  0.025,  1.97993040505),
            (1000, 0.025,  1.96233908083),
            (10,   0.05,   1.81246112281),
            (15,   0.005,  2.94671288334),
        ]
        for (df, alpha, expected) in refs
            @test isapprox(SimCore._t_critical(df, alpha), expected; rtol=1e-8)
        end

        # Full grid inversion check across df and alpha (no lookup gaps!)
        for df in [1, 2, 3, 5, 10, 11, 12, 14, 15, 19, 20, 24, 28, 29, 30, 60, 120, 1000]
            for alpha in [0.10, 0.05, 0.025, 0.01, 0.005, 0.0005]
                tval = SimCore._t_critical(df, alpha)
                @test tval > 0.0
                @test isapprox(SimCore._student_t_upper_tail(tval, df), alpha; rtol=1e-9)
            end
        end

        SimCore._t_critical(15, 0.025)
        @test (@allocated SimCore._t_critical(15, 0.025)) == 0
        @test_throws DomainError SimCore._t_critical(0, 0.025)
        @test_throws DomainError SimCore._t_critical(5, 0.0)
        @test_throws DomainError SimCore._t_critical(5, 0.5)
    end

    @testset "WelchDetector non-mixing (warmup_metric=:sojourn)" begin
        p1 = StatsPipeline(warmup=WARMUP_AUTO, warmup_metric=:sojourn, welch_window=20)
        p2 = StatsPipeline(warmup=WARMUP_AUTO, warmup_metric=:sojourn, welch_window=20)
        for step in 1:60
            s = step <= 10 ? 10.0 : 1.0 + 0.01 * sin(step)
            record_departure!(p1, 0.2, s)
            record_departure!(p2, 0.2, s)
            record_queue_length!(p2, 500 + step, 499 + step, 1.0)
            @test p1.warmup.complete == p2.warmup.complete
        end
    end

    @testset "record_uptime! / record_downtime! / merge! / reset_delta!" begin
        p = StatsPipeline(warmup=WARMUP_NONE)
        record_uptime!(p, 90.0)
        record_downtime!(p, 10.0)
        @test isapprox(sim_summary(p).availability, 0.90; atol=1e-12)

        pA = StatsPipeline(warmup=WARMUP_NONE)
        pB = StatsPipeline(warmup=WARMUP_NONE)
        record_uptime!(pA, 80.0); record_downtime!(pA, 20.0)
        record_uptime!(pB, 100.0)
        merge!(pA, pB)
        @test isapprox(sim_summary(pA).availability, 0.90; atol=1e-12)

        reset_delta!(pA)
        @test sim_summary(pA).total_departures == 0
        @test isnan(sim_summary(pA).availability)
        @test sim_summary(pA).warmup_complete == true
    end

    @testset "EventKey, PackedEvent, DirectEntityTable, Zone RNGs" begin
        t_ps = to_picoseconds(12.5)
        @test isapprox(from_picoseconds(t_ps), 12.5; atol=1e-12)
        k1 = EventKey(to_picoseconds(1.0), Int32(0), Int32(1), UInt64(1))
        k2 = EventKey(to_picoseconds(1.0), Int32(0), Int32(2), UInt64(1))
        k3 = EventKey(to_picoseconds(1.0 + 1e-9), Int32(0), Int32(1), UInt64(1))
        @test k1 < k2
        @test k2 < k3

        for ev in (EntityArrival(UInt64(7), 2, 1.5), ProcessComplete(UInt64(9), 3, 2.5),
                   TransferOut(UInt64(11), 4, 3.5), ResourceFailure(6, 1.0f0, 4.5))
            pe = pack_event(ev)
            @test unpack_event(pe) == ev
        end

        tbl = DirectEntityTable{Int}()
        tbl[UInt64(10)] = 100
        tbl[UInt64(5000)] = 200
        @test tbl[UInt64(10)] == 100
        @test tbl[UInt64(5000)] == 200

        w1 = SimWorld(seed=123)
        w2 = SimWorld(seed=123)
        add_zone!(w1, 1); add_zone!(w1, 2)
        add_zone!(w2, 1); add_zone!(w2, 2)
        enable_zone_rngs!(w1; seed=42)
        enable_zone_rngs!(w2; seed=42)
        # Advance zone 1 arbitrarily on w1; zone 2 stream must stay untouched
        for _ in 1:50; rand(get_zone_rng(w1, 1)); end
        @test rand(get_zone_rng(w1, 2)) == rand(get_zone_rng(w2, 2))
    end
end
