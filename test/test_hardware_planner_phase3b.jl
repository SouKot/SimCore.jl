using Test
using SimCore

@noinline function _alloc_check_caps(backend::Symbol, wl::WorkloadProfile)
    return backend_supports_workload(backend, wl)
end

@testset "Phase 3B: Capability Traits, Upfront Arbitration & 3D CPU Fluid Cost Model" begin

    @testset "1. EngineCapabilities isbits traits & zero-alloc bitmask checks" begin
        @test isbitstype(EngineCapabilities) == true
        @test isbitstype(WorkloadProfile) == true

        c_ser = engine_capabilities(:serial)
        c_pde = engine_capabilities(:pdes)
        c_ers = engine_capabilities(:ers)
        c_unk = engine_capabilities(:nonexistent)

        @test c_ser.supports_zone_hooks == true
        @test c_ser.supports_hybrid_abm_sync == true
        @test c_ser.supports_control_network == true
        @test c_ser.supports_failures == true
        @test c_ser.supports_fork_join == true
        @test c_ser.supports_non_fifo == true
        @test c_ser.supports_dynamic_routing == true
        @test c_ser.supports_midrun_resize == true

        @test c_pde.supports_zone_hooks == false
        @test c_pde.supports_hybrid_abm_sync == true
        @test c_pde.supports_control_network == true

        @test c_ers.supports_zone_hooks == false
        @test c_ers.supports_hybrid_abm_sync == false
        @test c_ers.supports_failures == false
        @test c_ers.supports_fork_join == false
        @test c_ers.supports_non_fifo == false
        @test c_ers.supports_dynamic_routing == false
        @test c_ers.supports_midrun_resize == false
        @test c_ers.supports_control_network == true
        @test c_unk == EngineCapabilities(false, false, false, false, false, false, false, false)

        wl_clean = WorkloadProfile(
            n_des_zones = 8,
            n_submodels = 4,
            min_cross_promise_s = 0.5,
            est_des_events_per_s = 10_000.0,
        )
        wl_hooks = update_workload_profile(wl_clean; has_des_hooks = true)
        wl_hyb = update_workload_profile(
            wl_clean;
            has_hybrid_abm_sync = true,
            ers_unsupported_mask = CAP_HYBRID_ABM_SYNC,
        )
        wl_ers_unavail = update_workload_profile(
            wl_clean;
            has_unsupported_ers_features = true,
            ers_unsupported_mask = CAP_ERS_RUNTIME_UNAVAILABLE,
        )

        # Warmup and verify zero heap allocations for hot-path capability predicate
        _alloc_check_caps(:serial, wl_clean)
        _alloc_check_caps(:pdes, wl_hooks)
        _alloc_check_caps(:ers, wl_hyb)
        @test (@allocated _alloc_check_caps(:serial, wl_hyb)) == 0
        @test (@allocated _alloc_check_caps(:pdes, wl_clean)) == 0
        @test (@allocated _alloc_check_caps(:pdes, wl_hooks)) == 0
        @test (@allocated _alloc_check_caps(:ers, wl_hyb)) == 0
        @test (@allocated _alloc_check_caps(:ers, wl_ers_unavail)) == 0

        @test backend_supports_workload(:serial, wl_hooks) == true
        @test backend_supports_workload(:serial, wl_hyb) == true
        @test backend_supports_workload(:pdes, wl_clean) == true
        @test backend_supports_workload(:pdes, wl_hooks) == false
        @test backend_supports_workload(:ers, wl_clean) == true
        @test backend_supports_workload(:ers, wl_hooks) == false
        @test backend_supports_workload(:ers, wl_hyb) == false
        @test backend_supports_workload(:ers, wl_ers_unavail) == false

        reasons_hyb = unsupported_capabilities(:ers, wl_hyb)
        @test !isempty(reasons_hyb)
        @test any(r -> occursin("HybridSyncBuffers", r), reasons_hyb)

        reasons_hooks = unsupported_capabilities(:pdes, wl_hooks)
        @test reasons_hooks == ["ZoneHooks closures"]
    end

    @testset "2. Upfront Capability Fallback to Native SimDES & Neutral Wording" begin
        hw_cpu = HardwareProfile(
            cpu_logical_threads = 16,
            cpu_physical_cores  = 16,
            available_cpu_cores = 16,
            cpu_fast_cores      = 6,
            l3_cache_bytes      = Int64(32) * Int64(1024^2),
            cpu_mem_bw_gbps     = 50.0,
            cpu_thread_wake_us  = 8.0,
            julia_threads       = 16,
            total_ram_bytes     = UInt64(32) * UInt64(1024^3),
            free_ram_bytes      = UInt64(24) * UInt64(1024^3),
            has_cuda            = false,
            gpu_name            = "None",
            gpu_sm_count        = 0,
            gpu_total_vram      = UInt64(0),
            gpu_free_vram       = UInt64(0),
            is_interactive_viz  = false,
        )

        # Case A: --des=ers on hybrid ABM-Fluid doorway model -> falls back to native SimDES with warning
        wl_doorway = WorkloadProfile(
            n_des_zones          = 4,
            n_submodels          = 2,
            min_cross_promise_s  = 0.5,
            est_des_events_per_s = 12_000.0,
            n_abm_agents         = 200,
            n_fluid_3d_voxels    = 17_248,
            has_hybrid_abm_sync  = true,
            has_control_network  = true,
            has_unsupported_ers_features = true,
            ers_unsupported_mask = CAP_HYBRID_ABM_SYNC,
        )
        plan_doorway = arbitrate_execution_plan(hw_cpu, wl_doorway, ExecutionOverrides(des_backend = :ers))
        @test plan_doorway.des_backend in (:serial, :pdes)
        @test haskey(plan_doorway.rationale, :des_warning)
        wmsg = plan_doorway.rationale[:des_warning]
        @test occursin("ers", lowercase(wmsg))
        @test occursin("simdes", lowercase(wmsg))
        @test !occursin("downgrad", lowercase(wmsg))
        @test !occursin("downgrad", lowercase(plan_doorway.rationale[:des]))

        # Case B: --des=ers when native ERS library is unavailable
        wl_unavail = WorkloadProfile(
            n_des_zones = 12,
            n_submodels = 4,
            min_cross_promise_s = 0.5,
            est_des_events_per_s = 20_000.0,
            has_unsupported_ers_features = true,
            ers_unsupported_mask = CAP_ERS_RUNTIME_UNAVAILABLE,
        )
        plan_unavail = arbitrate_execution_plan(hw_cpu, wl_unavail, ExecutionOverrides(des_backend = :ers))
        @test plan_unavail.des_backend in (:serial, :pdes)
        @test haskey(plan_unavail.rationale, :des_warning)
        @test occursin("unavailable", lowercase(plan_unavail.rationale[:des_warning]))
        @test !occursin("downgrad", lowercase(plan_unavail.rationale[:des_warning]))

        # Case C: --des=pdes when ZoneHooks are active -> native :serial + des_warning
        wl_hooks = WorkloadProfile(
            n_des_zones = 4,
            n_submodels = 2,
            min_cross_promise_s = 0.5,
            est_des_events_per_s = 5_000.0,
            has_des_hooks = true,
        )
        plan_hooks = arbitrate_execution_plan(hw_cpu, wl_hooks, ExecutionOverrides(des_backend = :pdes))
        @test plan_hooks.des_backend === :serial
        @test plan_hooks.des_threads == 1
        @test haskey(plan_hooks.rationale, :des_warning)

        # Case D: Separate-pool ERS headroom coordination on ERS-capable 3D fluid workload
        wl_ers_fluid = WorkloadProfile(
            n_des_zones = 12,
            n_submodels = 6,
            min_cross_promise_s = 0.5,
            est_des_events_per_s = 12_000.0,
            n_fluid_3d_voxels = 177_408, # 72x56x44 -> 6 threads
            fluid_has_obstacles = true,
            has_control_network = true,
        )
        plan_ers_fluid = arbitrate_execution_plan(
            hw_cpu, wl_ers_fluid, ExecutionOverrides(des_backend = :ers, max_cpu_threads = 8, allow_gpu = false)
        )
        @test plan_ers_fluid.des_backend === :ers
        @test plan_ers_fluid.fluid_threads >= 1
        @test plan_ers_fluid.des_threads >= 1
        @test plan_ers_fluid.des_threads + plan_ers_fluid.fluid_threads <= 8

        # Dict serialization preserves Phase 3B capability flags
        d = execution_plan_to_dict(plan_doorway, hw_cpu, wl_doorway)
        @test d["workload"]["has_hybrid_abm_sync"] == true
        @test d["workload"]["has_control_network"] == true
        @test d["workload"]["has_unsupported_ers_features"] == true
    end

    @testset "3. 3D CPU Fluid Roofline & Thread-Count Selection" begin
        hw_workstation = HardwareProfile(
            cpu_logical_threads = 24,
            cpu_physical_cores  = 16,
            available_cpu_cores = 16,
            cpu_fast_cores      = 8,
            l3_cache_bytes      = Int64(36) * Int64(1024^2),
            cpu_mem_bw_gbps     = 64.0,
            cpu_thread_wake_us  = 8.0,
            julia_threads       = 16,
            total_ram_bytes     = UInt64(64) * UInt64(1024^3),
            free_ram_bytes      = UInt64(48) * UInt64(1024^3),
            has_cuda            = false,
            gpu_name            = "None",
            gpu_sm_count        = 0,
            gpu_total_vram      = UInt64(0),
            gpu_free_vram       = UInt64(0),
            is_interactive_viz  = false,
        )

        # 28x28x22 = 17,248 voxels -> 4,096 voxels/thread floor caps threads at <= 4
        wl_steckler_28 = WorkloadProfile(
            n_fluid_3d_voxels = 28 * 28 * 22,
            n_fluid_sensors = 1,
            fluid_cfl_substeps = 2.0,
            has_control_network = true,
        )
        t_opt_28 = select_optimal_cpu_fluid_threads(hw_workstation, wl_steckler_28, 16)
        @test 1 <= t_opt_28 <= 4
        plan_28 = arbitrate_execution_plan(hw_workstation, wl_steckler_28)
        @test plan_28.fluid_threads == t_opt_28
        @test plan_28.fluid_threads <= 4

        # 72x56x44 = 177,408 voxels -> capped cleanly at cpu_fast_cores (8)
        wl_steckler_72 = WorkloadProfile(
            n_fluid_3d_voxels = 72 * 56 * 44,
            n_fluid_sensors = 1,
            fluid_has_obstacles = true,
            fluid_cfl_substeps = 2.0,
        )
        t_opt_72 = select_optimal_cpu_fluid_threads(hw_workstation, wl_steckler_72, 16)
        @test 2 <= t_opt_72 <= hw_workstation.cpu_fast_cores
    end

    @testset "4. Arbitrate & Probe Latency Gates" begin
        hw = HardwareProfile()
        wl = WorkloadProfile(
            n_des_zones = 12,
            n_submodels = 4,
            min_cross_promise_s = 0.5,
            est_des_events_per_s = 25_000.0,
            n_fluid_3d_voxels = 28 * 28 * 22,
            fluid_has_obstacles = true,
            has_control_network = true,
        )
        ov = ExecutionOverrides()

        # Warmup
        arbitrate_execution_plan(hw, wl, ov)
        probe_unused_cpu_cores()

        t0 = time_ns()
        acc = 0
        for _ in 1:500
            p = arbitrate_execution_plan(hw, wl, ov)
            acc += p.des_threads + p.fluid_threads
        end
        arb_avg_us = (time_ns() - t0) / 500.0 / 1e3
        @test acc >= 500
        is_ci = get(ENV, "CI", "") == "true"
        @info "Phase 3B arbitrate_execution_plan steady-state latency" arb_avg_us
        @test arb_avg_us < (is_ci ? 250.0 : 50.0)

        t1 = time_ns()
        p_sum = 0
        for _ in 1:500
            p_sum += probe_unused_cpu_cores()
        end
        probe_avg_us = (time_ns() - t1) / 500.0 / 1e3
        @test p_sum >= 500
        @info "Phase 3B probe_unused_cpu_cores steady-state latency" probe_avg_us
        @test probe_avg_us < (is_ci ? 150.0 : 20.0)
    end

end
