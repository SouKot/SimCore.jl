using Test

@testset "SimCore Standalone Examples (01..08)" begin
    exdir = normpath(joinpath(@__DIR__, "..", "examples"))
    scripts = [
        "01_custom_event_loop.jl",
        "02_welch_warmup_detection.jl",
        "03_littles_law_audit.jl",
        "04_gpu_acceleration_demo.jl",
        "05_shifts_and_7state_residency.jl",
        "06_control_network_interlocks.jl",
        "07_simtable_and_tables_interop.jl",
        "08_replications_and_hardware_planner.jl",
    ]
    for s in scripts
        path = joinpath(exdir, s)
        @test isfile(path)
        @testset "$s" begin
            ok = false
            redirect_stdout(devnull) do
                mod = Module(Symbol("SimCoreExample_", replace(s, r"[^A-Za-z0-9]" => "_")))
                Base.include(mod, path)
                ok = true
            end
            @test ok
        end
    end
end
