using Test
using SimCore

@testset "V2.2c Events & PackedEvent Zero-Alloc Round-Trip" begin
    @test sizeof(PackedEvent) == 48
    @test isbitstype(PackedEvent)

    e_res = ResourceGrantedEvent(3, 2, UInt64(101), 7, UInt64(555), UInt8(4), 12.5)
    e_rack = RackReadyEvent(9, UInt64(888), 14, 25.0)
    e_tr = TransporterArriveEvent(2, 1, UInt8(3), 11, UInt64(9001), UInt64(777), 44.25)

    @test isbits(e_res)
    @test isbits(e_rack)
    @test isbits(e_tr)

    p_res = pack_event(e_res)
    p_rack = pack_event(e_rack)
    p_tr = pack_event(e_tr)

    @test p_res.kind === SimCore.EV_RESOURCE_GRANTED
    @test p_rack.kind === SimCore.EV_RACK_READY
    @test p_tr.kind === SimCore.EV_TRANSPORTER_ARRIVE

    @test unpack_event(p_res) === e_res
    @test unpack_event(p_rack) === e_rack
    @test unpack_event(p_tr) === e_tr

    # Zero heap allocations on pack_event (no ext arena boxing)
    alloc_pack(ev) = @allocated pack_event(ev)
    pack_event(e_res)
    pack_event(e_rack)
    pack_event(e_tr)
    @test alloc_pack(e_res) == 0
    @test alloc_pack(e_rack) == 0
    @test alloc_pack(e_tr) == 0
    @test SimCore.ext_event_live_count() == 0

    # Priority ordering & zone extraction
    @test default_event_priority_eps(e_res) == Int32(-20)
    @test default_event_priority_eps(e_rack) == Int32(-10)
    @test default_event_priority_eps(e_tr) == Int32(-10)
    @test default_event_priority_eps(p_res) == Int32(-20)
    @test default_event_priority_eps(p_rack) == Int32(-10)
    @test default_event_priority_eps(p_tr) == Int32(-10)
    @test default_event_zone(e_res) == Int32(7)
    @test default_event_zone(e_rack) == Int32(9)
    @test default_event_zone(e_tr) == Int32(2)
end
