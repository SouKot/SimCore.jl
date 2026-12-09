using Test
using SimCore

struct _ArenaCustomEvent <: SimEvent
    seq  :: Int
    tag  :: Symbol
    time :: Float64
end

@noinline function _alloc_check_inline_pack(ev::EntityArrival)
    pe = pack_event(ev)
    release_packed_event!(pe)
    return pe.entity_id
end

@testset "External Event Arena (Dynamic Growth, Generational Reclamation & Thread Safety)" begin
    baseline = SimCore.ext_event_live_count()

    @testset "1. No 131,072-event wrap-around overwrite under high churn" begin
        far_ev = CustomUserEvent(1, "shift_gate", :EndOfShift, 28_800.0; payload=Dict("id" => 999))
        far_pe = pack_event(far_ev)

        # Exceed previous 131,072 fixed ring size while keeping far_ev live
        for i in 1:150_000
            tmp = _ArenaCustomEvent(i, :tick, Float64(i))
            pe = pack_event(tmp)
            @test unpack_event(pe) === tmp
            release_packed_event!(pe)
        end

        @test unpack_event(far_pe) === far_ev
        @test SimCore.ext_event_live_count() == baseline + 1
        release_packed_event!(far_pe)
        @test SimCore.ext_event_live_count() == baseline
    end

    @testset "2. >131,072 simultaneously live external events & slot reuse" begin
        n_live = 140_000
        pes = Vector{PackedEvent}(undef, n_live)
        for i in 1:n_live
            pes[i] = pack_event(_ArenaCustomEvent(i, :live, Float64(i)))
        end
        @test SimCore.ext_event_live_count() == baseline + n_live

        # Verify random and boundary entries remain intact
        for idx in (1, 2, 65_536, 131_072, 131_073, n_live)
            ev = unpack_event(pes[idx])::_ArenaCustomEvent
            @test ev.seq == idx
        end

        for i in 1:n_live
            release_packed_event!(pes[i])
        end
        @test SimCore.ext_event_live_count() == baseline

        # Subsequent allocations reuse free slots without growing capacity
        cap_before = length(SimCore._DEFAULT_EVENT_CTX.ext_arena.slots)
        reused = [pack_event(_ArenaCustomEvent(k, :reuse, 1.0)) for k in 1:1_000]
        @test length(SimCore._DEFAULT_EVENT_CTX.ext_arena.slots) == cap_before
        for pe in reused
            release_packed_event!(pe)
        end
        @test SimCore.ext_event_live_count() == baseline
    end

    @testset "3. Generational use-after-free protection & idempotent release" begin
        ev1 = CustomUserEvent(2, "sensor_7", :Alarm, 10.0; payload=42)
        pe1 = pack_event(ev1)
        @test unpack_event(pe1) === ev1

        release_packed_event!(pe1)
        # Double-release is a safe no-op
        release_packed_event!(pe1)
        @test_throws ErrorException unpack_event(pe1)

        # Re-allocating reuses a freed slot with bumped generation; stale handle still fails
        ev2 = CustomUserEvent(2, "sensor_8", :Reset, 20.0; payload=84)
        pe2 = pack_event(ev2)
        @test unpack_event(pe2) === ev2
        @test_throws ErrorException unpack_event(pe1)

        release_packed_event!(pe2)
        @test SimCore.ext_event_live_count() == baseline
    end

    @testset "4. Thread-safe concurrent pack/unpack/release" begin
        n_tasks = max(4, Threads.nthreads())
        per_task = 2_000
        ok_flags = fill(true, n_tasks)
        Threads.@threads for tid in 1:n_tasks
            local_pes = Vector{PackedEvent}(undef, per_task)
            for k in 1:per_task
                ev = _ArenaCustomEvent(tid * 100_000 + k, :mt, Float64(k))
                local_pes[k] = pack_event(ev)
            end
            for k in 1:per_task
                u = unpack_event(local_pes[k])::_ArenaCustomEvent
                if u.seq != tid * 100_000 + k
                    ok_flags[tid] = false
                end
                release_packed_event!(local_pes[k])
            end
        end
        @test all(ok_flags)
        @test SimCore.ext_event_live_count() == baseline
    end

    @testset "5. Built-in inline events stay zero-alloc & bypass arena" begin
        ev_in = EntityArrival(UInt64(1), 1, 2.5)
        _alloc_check_inline_pack(ev_in)
        allocs = @allocated _alloc_check_inline_pack(ev_in)
        @test allocs == 0
        @test SimCore.ext_event_live_count() == baseline
    end
end
