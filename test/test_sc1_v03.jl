module _SC1IsolationTests

using Test
using SimCore
using StatsAPI
using Tables

struct _TestWorldExt <: AbstractWorldExtension
    label::String
    count::Base.RefValue{Int}
end

struct _ScopedExtEvent <: SimEvent
    code::Int
    note::String
    time::Float64
end

function run_sc1_tests()
    @testset "SC1.1 & SC1.2: API Hygiene, World Extensions, EventContext & Typed SimTable" begin

        @testset "StatsAPI.fit! & Non-Colliding Exports + @public Namespace Trim" begin
            @test SimCore.fit! === StatsAPI.fit!
            mc = MeanCollector()
            StatsAPI.fit!(mc, 10.0)
            StatsAPI.fit!(mc, 20.0)
            @test collector_value(mc) ≈ 15.0

            wd = WelchDetector(; window_size=3, threshold=0.1)
            for _ in 1:9
                welch_update!(wd, 5.0)
            end
            @test warmup_complete(wd)

            for sym in (:DESAgent, :SimWorld, :AbstractWorldExtension, :EventContext, :SimTable)
                @test Base.isexported(SimCore, sym)
            end

            # Colliding & domain-specific symbols moved from export to public
            for sym in (:width, :height, :center, :CrowdAgent, :FluidParticle, :CrowdObstacle,
                        :CAP_ZONE_HOOKS, :OP_SET_FLOW_OVERRIDE, :VerificationInvariantRecord,
                        :estimate_fluid_step_cost_us, :EV_ENTITY_ARRIVAL)
                @test !Base.isexported(SimCore, sym)
                @test !isdefined(@__MODULE__, sym)
                @test isdefined(SimCore, sym)
                @static if VERSION >= v"1.11.0-DEV.469"
                    @test Base.ispublic(SimCore, sym)
                end
            end
        end

        @testset "SimWorld AbstractWorldExtension & Lazy Domain Stores" begin
            w = SimWorld()
            @test isempty(getfield(w, :extensions))
            @test !has_extension(w, _TestWorldExt)
            @test get_extension(w, _TestWorldExt) === nothing

            # Calling entity_count / remove_entity! on pure DES world stays zero-extension
            ec0 = entity_count(w)
            @test ec0.des_agents == 0 && ec0.crowd_agents == 0
            @test isempty(getfield(w, :extensions))

            ext1 = set_extension!(w, _TestWorldExt("first", Ref(1)))
            @test has_extension(w, _TestWorldExt)
            @test get_extension(w, _TestWorldExt) === ext1
            ext2 = get_extension!(w, _TestWorldExt) do
                _TestWorldExt("should_not_replace", Ref(99))
            end
            @test ext2 === ext1
            @test delete_extension!(w, _TestWorldExt) == true
            @test delete_extension!(w, _TestWorldExt) == false

            # Backward compat: touching w.crowd_agents lazily attaches _LegacyDomainStore
            @test isempty(w.crowd_agents)
            @test has_extension(w, SimCore._LegacyDomainStore)
        end

        @testset "Scoped EventContext Isolation on SimWorld" begin
            w1 = SimWorld(seed=1)
            w2 = SimWorld(seed=2)
            ctx1 = w1.event_ctx
            ctx2 = w2.event_ctx
            @test ctx1 !== ctx2

            # Event IDs start independently per EventContext
            id1 = next_event_id!(w1)
            id2 = next_event_id!(w2)
            @test id1 == id2 == UInt64(1)

            # Cancellations in w1 never leak to w2
            cancel!(w1, id1)
            @test is_cancelled(w1, id1)
            @test !is_cancelled(w2, id2)
            consume_cancelled!(ctx1, id1)
            @test !is_cancelled(w1, id1)

            # External event arenas are isolated per EventContext
            b_global = SimCore.ext_event_live_count()
            ev1 = _ScopedExtEvent(77, "w1", 1.5)
            ev2 = _ScopedExtEvent(88, "w2", 2.5)
            pe1 = pack_event(ctx1, ev1)
            pe2 = pack_event(ctx2, ev2)
            @test SimCore.ext_event_live_count(ctx1) == 1
            @test SimCore.ext_event_live_count(ctx2) == 1
            @test SimCore.ext_event_live_count() == b_global
            @test unpack_event(ctx1, pe1) === ev1
            @test unpack_event(ctx2, pe2) === ev2
            release_packed_event!(ctx1, pe1)
            @test SimCore.ext_event_live_count(ctx1) == 0
            @test SimCore.ext_event_live_count(ctx2) == 1
            release_packed_event!(ctx2, pe2)
            @test SimCore.ext_event_live_count(ctx2) == 0
        end

        @testset "Concrete-Typed SimTable & Tables.jl Interop" begin
            csv_txt = """
            id,rate,count,active,label
            1,2.5,10,true,alpha
            2,3.75,20,false,beta
            """
            tab = parse_csv_table("cfg", csv_txt; primary_key=:id)
            @test tab.data[:id] isa Vector{Int64}
            @test tab.data[:rate] isa Vector{Float64}
            @test tab.data[:count] isa Vector{Int64}
            @test tab.data[:active] isa Vector{Bool}
            @test tab.data[:label] isa Vector{String}

            # Int -> Float promotion on mixed numeric write
            set_cell!(tab, 1, :count, 15.5)
            @test tab.data[:count] isa Vector{Float64}
            @test get_cell(tab, 1, :count) ≈ 15.5
            @test get_cell(tab, 2, :count) ≈ 20.0

            # Tables.jl interface
            @test Tables.istable(SimTable)
            @test Tables.columnaccess(SimTable)
            sch = Tables.schema(tab)
            @test sch.names == (:id, :rate, :count, :active, :label)
            @test sch.types == (Int64, Float64, Float64, Bool, String)
            ct = Tables.columntable(tab)
            @test ct.label == ["alpha", "beta"]
            rt = Tables.rowtable(tab)
            @test length(rt) == 2 && rt[2].rate ≈ 3.75

            # Construct SimTable from any Tables.jl source (e.g. NamedTuple of Vectors)
            tab2 = SimTable("rt", (k=["s1", "s2"], dt=[0.25, 0.5], n=[3, 4]); primary_key=:k)
            @test nrows(tab2) == 2
            @test get_col(tab2, :dt) isa Vector{Float64}
            @test get_col(tab2, :n) isa Vector{Int64}
            @test get_row_by_key(tab2, "s2").dt ≈ 0.5

            # Safe widening to Any when incompatible type is inserted
            add_row!(tab2, ["s3", "dynamic_str", 5])
            @test tab2.data[:dt] isa Vector{Any}
            @test get_cell(tab2, 3, :dt) == "dynamic_str"
        end
    end
end

end # module _SC1IsolationTests

_SC1IsolationTests.run_sc1_tests()
