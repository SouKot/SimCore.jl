using Test
using SimCore

@testset "Kernel HookContext & PortDirectory Wiring" begin
    w = SimWorld()
    add_zone!(w, 1; capacity=10, num_servers=1)
    add_zone!(w, 2; capacity=10, num_servers=1)

    h1 = register_entity_handle!(w, "station_1", :server; zone_id=1)
    h2 = register_entity_handle!(w, "station_2", :server; zone_id=2)
    @test isvalid(h1) && isvalid(h2)
    register_port_wire!(w, h1, :out_flow, h2, :in_flow; wire_id="w12", weight=2.0)
    @test haskey(w.port_directory.wires, (h1, :out_flow))
    @test haskey(w.port_directory.wires, (h2, :in_flow))
    @test w.port_directory.wires[(h1, :out_flow)][1].peer_handle == h2
    @test w.port_directory.wires[(h2, :in_flow)][1].weight == 2.0

    # Task-local isolation across concurrent Julia Tasks yielding mid-hook
    results = Vector{Tuple{Int, String}}(undef, 2)
    t1 = @async begin
        ctx1 = HookContext(w, 0, 1, "station_1", 1.0)
        with_hook_context(ctx1) do _
            yield()
            c = current_ctx()
            results[1] = (c.zone_id, c.element_id)
        end
    end
    t2 = @async begin
        ctx2 = HookContext(w, 0, 2, "station_2", 2.0)
        with_hook_context(ctx2) do _
            yield()
            c = current_ctx()
            results[2] = (c.zone_id, c.element_id)
        end
    end
    wait(t1); wait(t2)
    @test results[1] == (1, "station_1")
    @test results[2] == (2, "station_2")
    @test_throws ErrorException current_ctx()
end
