using Test
using SimCore

@noinline function _alloc_check_probe(prober)
    return probe_unused_cpu_cores(prober)
end

@noinline function _alloc_check_default_probe()
    return probe_unused_cpu_cores()
end

@noinline function _alloc_check_sample(prober)
    return probe_unused_capacity!(prober).available_cpu_cores
end

@testset "Phase 3A: Modular OS Capacity Probing, Lossless Profiles & Precision-Aware Memory" begin

    @testset "1. OSCapacitySample isbits and zero-allocation probers" begin
        @test isbitstype(OSCapacitySample) == true

        fb = FallbackHardwareProber()
        _alloc_check_sample(fb)
        _alloc_check_probe(fb)
        @test (@allocated _alloc_check_sample(fb)) == 0
        @test (@allocated _alloc_check_probe(fb)) == 0

        mk = MockHardwareProber(; effective_physical_cores = 8, external_cpu_load_cores = 2.0)
        _alloc_check_sample(mk)
        _alloc_check_probe(mk)
        @test (@allocated _alloc_check_sample(mk)) == 0
        @test (@allocated _alloc_check_probe(mk)) == 0
        @test _alloc_check_probe(mk) == 6

        if Sys.islinux()
            lp = LinuxProcProber()
            # Warm up once to complete one-time cgroup path discovery & first sample
            c1 = _alloc_check_probe(lp)
            c2 = _alloc_check_probe(lp)
            @test 1 <= c1 <= Sys.CPU_THREADS
            @test 1 <= c2 <= Sys.CPU_THREADS
            alloc_lp = @allocated _alloc_check_probe(lp)
            @test alloc_lp == 0

            # Also check default singleton path
            c_def1 = _alloc_check_default_probe()
            c_def2 = _alloc_check_default_probe()
            @test 1 <= c_def2 <= Sys.CPU_THREADS
            alloc_def = @allocated _alloc_check_default_probe()
            @test alloc_def == 0

            # Latency gate: steady-state OS probe must average < 20 us
            t0 = time_ns()
            s = 0
            for _ in 1:500
                s += _alloc_check_default_probe()
            end
            avg_us = (time_ns() - t0) / 500.0 / 1e3
            @test s >= 500
            @info "Phase 3A LinuxProcProber steady-state performance" avg_us alloc_lp alloc_def cgroup_limit=lp.cached_cgroup_limit affinity=lp.cached_affinity_count
            max_avg_us = get(ENV, "CI", "") == "true" ? 150.0 : 20.0
            @test avg_us < max_avg_us
        end
    end

    @testset "2. Pure Byte Parsers & External-vs-Self CPU Load Subtraction" begin
        # External load math: 16 logical threads, 4 external busy + 4 self busy out of 1600 all jiffies -> 4.0 (NOT 64.0)
        ext = SimCore._compute_external_load_cores(
            UInt64(10_000), UInt64(100_000), UInt64(1_000),
            UInt64(10_800), UInt64(101_600), UInt64(1_400),
            16,
        )
        @test ext ≈ 4.0 atol=1e-9

        # Sub-tick Δtotal_all == 0 returns sentinel < 0
        @test SimCore._compute_external_load_cores(
            UInt64(100), UInt64(500), UInt64(10),
            UInt64(100), UInt64(500), UInt64(10),
            8,
        ) < 0.0

        # Self >= total_busy clamps cleanly at 0.0
        @test SimCore._compute_external_load_cores(
            UInt64(100), UInt64(500), UInt64(10),
            UInt64(120), UInt64(900), UInt64(35),
            8,
        ) == 0.0

        # /proc/stat line with guest + guest_nice (fields 9-10) must NOT double-count
        stat_str = "cpu  100 50 50 800 0 0 0 0 10 5\ncpu0 50 25 25 400 0 0 0 0 5 2\n"
        stat_bytes = Vector{UInt8}(codeunits(stat_str))
        ok_st, busy, all_j = SimCore._parse_proc_stat_bytes(stat_bytes, length(stat_bytes))
        @test ok_st
        @test busy == UInt64(200)
        @test all_j == UInt64(1000)

        # /proc/self/stat with spaces and nested parentheses inside comm
        self_str = "1234 (my (weird) proc) S 1 2 3 4 5 6 7 8 9 10 250 150 0 0 20 0 1 0\n"
        self_bytes = Vector{UInt8}(codeunits(self_str))
        ok_sf, sf_jiff = SimCore._parse_proc_self_stat_bytes(self_bytes, length(self_bytes))
        @test ok_sf
        @test sf_jiff == UInt64(400)

        # Cpus_allowed_list parsing
        for (txt, expected) in (
            ("Name:\tjulia\nCpus_allowed:\tf\nCpus_allowed_list:\t0-3,8-9\n", 6),
            ("Cpus_allowed_list:\t0-23\n", 24),
            ("Cpus_allowed_list:\t5\n", 1),
            ("Name:\tnone\n", 0),
        )
            b = Vector{UInt8}(codeunits(txt))
            @test SimCore._parse_cpuset_list_bytes(b, length(b)) == expected
        end

        # Cgroup v2 cpu.max parsing
        for (txt, expected) in (
            ("200000 100000\n", 2),
            ("max 100000\n", 0),
            ("50000 100000\n", 1),
            ("350000 100000\n", 3),
        )
            b = Vector{UInt8}(codeunits(txt))
            @test SimCore._parse_cgroup_v2_cpu_max_bytes(b, length(b)) == expected
        end

        # Cgroup v1 quota/period parsing
        q1, p1 = Vector{UInt8}(codeunits("300000\n")), Vector{UInt8}(codeunits("100000\n"))
        @test SimCore._parse_cgroup_v1_quota_bytes(q1, length(q1), p1, length(p1)) == 3
        q2 = Vector{UInt8}(codeunits("-1\n"))
        @test SimCore._parse_cgroup_v1_quota_bytes(q2, length(q2), p1, length(p1)) == 0
    end

    @testset "3. End-to-End LinuxProcProber Deterministic File Simulation" begin
        mktempdir() do dir
            p_stat   = joinpath(dir, "stat")
            p_sstat  = joinpath(dir, "self_stat")
            p_status = joinpath(dir, "status")
            p_la     = joinpath(dir, "loadavg")
            p_cg2    = joinpath(dir, "cpu.max")

            # Initial state: affinity 0-7 (8 CPUs), cgroup quota = 6 cores, cold-start loadavg = 3.2, self_threads = 1 -> ext ≈ 2.2
            write(p_status, "Name:\tjulia\nCpus_allowed_list:\t0-7\n")
            write(p_cg2, "600000 100000\n")
            write(p_la, "3.20 1.50 1.00 2/200 1234\n")
            write(p_stat, "cpu  1000 0 0 15000 0 0 0 0\n")
            write(p_sstat, "42 (julia) R 1 2 3 4 5 6 7 8 9 10 200 50 0 0\n")

            lp = LinuxProcProber(;
                proc_stat_path        = p_stat,
                proc_self_stat_path   = p_sstat,
                proc_self_status_path = p_status,
                proc_loadavg_path     = p_la,
                cgroup_v2_paths       = [p_cg2],
                cgroup_resolved       = true,
                limits_refresh_ns     = UInt64(1),
            )
            s1 = probe_unused_capacity!(lp; physical_cores = 12, logical_threads = 16, self_active_threads = 1)
            @test s1.cgroup_cpu_limit == 6
            @test s1.affinity_cpu_count == 8
            @test s1.effective_physical_cores == 6
            @test s1.external_cpu_load_cores ≈ 2.2 atol=1e-6
            @test s1.available_cpu_cores == 4 # clamp(6 - floor(2.2 + 0.5), 1, 6) == 4

            # Second sample: external busy adds +200 jiffies (1600 all jiffies -> 2 external cores on 16 logical CPUs), self adds +100
            write(p_stat, "cpu  1300 0 0 16300 0 0 0 0\n")
            write(p_sstat, "42 (julia) R 1 2 3 4 5 6 7 8 9 10 260 90 0 0\n")
            s2 = probe_unused_capacity!(lp; physical_cores = 12, logical_threads = 16, self_active_threads = 1)
            @test s2.external_cpu_load_cores ≈ 2.0 atol=1e-6
            @test s2.available_cpu_cores == 4

            # Sub-tick duplicate read (d_all == 0) reuses s2.external_cpu_load_cores cleanly
            s3 = probe_unused_capacity!(lp; physical_cores = 12, logical_threads = 16)
            @test s3.external_cpu_load_cores ≈ 2.0 atol=1e-6

            # Tighten cgroup quota + affinity to 3 cores, external contention 1 core -> eff = 3, avail = 2
            write(p_status, "Name:\tjulia\nCpus_allowed_list:\t0-3\n")
            write(p_cg2, "300000 100000\n")
            write(p_stat, "cpu  1450 0 0 17750 0 0 0 0\n")
            write(p_sstat, "42 (julia) R 1 2 3 4 5 6 7 8 9 10 290 110 0 0\n")
            sleep(0.001)
            s4 = probe_unused_capacity!(lp; physical_cores = 12, logical_threads = 16)
            @test s4.cgroup_cpu_limit == 3
            @test s4.affinity_cpu_count == 4
            @test s4.effective_physical_cores == 3
            @test s4.external_cpu_load_cores ≈ 1.0 atol=1e-6
            @test s4.available_cpu_cores == 2
        end
    end

    @testset "4. HardwareProfile Backward Compat & Lossless Updates" begin
        # 11-arg positional constructor
        hw11 = HardwareProfile(16, 8, 8, UInt64(16 * 1024^3), UInt64(12 * 1024^3), false, "none", 0, UInt64(0), UInt64(0), true)
        @test hw11.available_cpu_cores == 8
        @test hw11.cgroup_cpu_limit == 0
        @test hw11.external_cpu_load_cores == 0.0

        # 20-arg positional constructor
        hw20 = HardwareProfile(
            16, 8, 8, UInt64(16 * 1024^3), UInt64(12 * 1024^3), true, "RTX", 46,
            UInt64(8 * 1024^3), UInt64(6 * 1024^3), false,
            6, 48 * 1024, 1536 * 1024, 24 * 1024 * 1024, 3.1, 45.0, 6.2, 448.0, 14.0,
        )
        @test hw20.cpu_fast_cores == 6
        @test hw20.l3_cache_bytes == 24 * 1024 * 1024
        @test hw20.available_cpu_cores == 8

        # Lossless update preserves all calibrated fields
        cap = OSCapacitySample(6, 6, 16, 1.5, 4, UInt64(10 * 1024^3), UInt64(16 * 1024^3), time_ns())
        hw_upd = update_hardware_profile(hw20; capacity_sample = cap, is_interactive_viz = true)
        @test hw_upd.is_interactive_viz == true
        @test hw_upd.available_cpu_cores == 4
        @test hw_upd.external_cpu_load_cores == 1.5
        @test hw_upd.cgroup_cpu_limit == 6
        @test hw_upd.free_ram_bytes == UInt64(10 * 1024^3)
        @test hw_upd.cpu_fast_cores == 6
        @test hw_upd.l1d_cache_bytes == 48 * 1024
        @test hw_upd.l2_cache_bytes == 1536 * 1024
        @test hw_upd.l3_cache_bytes == 24 * 1024 * 1024
        @test hw_upd.cpu_thread_wake_us == 3.1
        @test hw_upd.cpu_mem_bw_gbps == 45.0
        @test hw_upd.gpu_launch_us == 6.2
        @test hw_upd.gpu_mem_bw_gbps == 448.0
        @test hw_upd.pcie_bw_gbps == 14.0
    end

    @testset "5. Hysteresis, Unused-Capacity Arbitration & Precision/Woodbury RAM/VRAM Guardrails" begin
        wl_pdes = WorkloadProfile(;
            n_des_zones = 64,
            n_submodels = 8,
            min_cross_promise_s = 1.0,
            est_des_events_per_s = 20_000.0,
        )
        hw_base = HardwareProfile(;
            cpu_logical_threads = 16,
            cpu_physical_cores  = 8,
            julia_threads       = 8,
            available_cpu_cores = 8,
            has_cuda            = false,
        )
        p0 = arbitrate_execution_plan(hw_base, wl_pdes)
        @test p0.des_backend == :pdes
        @test p0.des_threads == 8

        # 1-core external contention dip (8 -> 7) holds steady due to >= 2-core hysteresis
        hw_dip1 = update_hardware_profile(hw_base; available_cpu_cores = 7, external_cpu_load_cores = 1.0)
        p1 = arbitrate_execution_plan(hw_dip1, wl_pdes; prev_plan = p0, hysteresis_cores = 2)
        @test p1.des_threads == 8

        # >= 2-core external contention drop (8 -> 5) scales workers down cleanly
        hw_dip3 = update_hardware_profile(hw_base; available_cpu_cores = 5, external_cpu_load_cores = 3.0)
        p2 = arbitrate_execution_plan(hw_dip3, wl_pdes; prev_plan = p0, hysteresis_cores = 2)
        @test p2.des_threads == 5

        # Hard cgroup limit drop (even by 1 core: 8 -> 7) must clamp immediately
        hw_cg = update_hardware_profile(hw_base; cgroup_cpu_limit = 7, available_cpu_cores = 7)
        p_cg = arbitrate_execution_plan(hw_cg, wl_pdes; prev_plan = p0, hysteresis_cores = 2)
        @test p_cg.des_threads == 7

        # Explicit max_cpu_threads override bypasses hysteresis
        ov6 = ExecutionOverrides(; max_cpu_threads = 7)
        p_ov = arbitrate_execution_plan(hw_base, wl_pdes, ov6; prev_plan = p0, hysteresis_cores = 2)
        @test p_ov.des_threads == 7

        # Precision-aware GPU VRAM sizing: Float32 fits inside 600 MiB available VRAM while Float64 exceeds it
        # 50x50x40 = 100,000 voxels -> Float32 = ~82 MiB, Float64 = ~99 MiB? Let's test 160x160x100 = 2,560,000 voxels:
        # Float32: 2.56M * 180 + 64 MiB ≈ 503.5 MiB; Float64: 2.56M * 360 + 64 MiB ≈ 943.0 MiB
        hw_gpu_tight = HardwareProfile(;
            cpu_logical_threads = 16,
            cpu_physical_cores  = 8,
            julia_threads       = 8,
            has_cuda            = true,
            gpu_name            = "RTX Tight",
            gpu_sm_count        = 46,
            gpu_total_vram      = UInt64(2048) * UInt64(1024^2),
            gpu_free_vram       = UInt64(2200) * UInt64(1024^2), # - 1.5 GiB interactive = 664 MiB available
            is_interactive_viz  = true,
        )
        wl_f32 = WorkloadProfile(;
            n_des_zones = 2,
            n_fluid_3d_voxels = 2_560_000,
            fluid_bytes_per_float = 4,
        )
        wl_f64 = update_workload_profile(wl_f32; fluid_bytes_per_float = 8)
        @test estimate_fluid_memory_bytes(wl_f64) > estimate_fluid_memory_bytes(wl_f32)
        @test arbitrate_execution_plan(hw_gpu_tight, wl_f32).fluid_backend == :cuda
        @test arbitrate_execution_plan(hw_gpu_tight, wl_f64).fluid_backend == :cpu_threads

        # Woodbury capacitance matrix (M = 12,000 faces -> 12,000^2 * 4 B = 576 MiB; total ~ 643 MiB fits in 800 MiB)
        # Whereas M = 14,000 -> 784 MiB + 64 MiB > 800 MiB -> fallback to CPU
        hw_wb = update_hardware_profile(hw_gpu_tight; gpu_free_vram = UInt64(2336) * UInt64(1024^2)) # 800 MiB left
        wl_wb_ok = WorkloadProfile(; n_fluid_3d_voxels = 24_000, fluid_bytes_per_float = 4, fluid_obstacle_face_count = 10_000)
        wl_wb_big = update_workload_profile(wl_wb_ok; fluid_obstacle_face_count = 14_000)
        @test arbitrate_execution_plan(hw_wb, wl_wb_ok).fluid_backend == :cuda
        @test arbitrate_execution_plan(hw_wb, wl_wb_big).fluid_backend == :cpu_threads

        # Interactive (1.5 GiB reserve) vs headless (256 MiB reserve) VRAM decision on same free_vram
        hw_vz = update_hardware_profile(hw_gpu_tight; gpu_free_vram = UInt64(1500) * UInt64(1024^2), is_interactive_viz = true)
        hw_hl = update_hardware_profile(hw_vz; is_interactive_viz = false)
        wl_mod = WorkloadProfile(; n_fluid_3d_voxels = 100_000, fluid_has_obstacles = true, fluid_bytes_per_float = 4)
        @test arbitrate_execution_plan(hw_vz, wl_mod).fluid_backend == :cpu_threads
        @test arbitrate_execution_plan(hw_hl, wl_mod).fluid_backend == :cuda

        # Host RAM guardrail caps outer replication workers when per-rep memory exceeds free RAM
        wl_reps_heavy = WorkloadProfile(;
            n_des_zones = 32,
            n_submodels = 4,
            n_replications = 8,
            n_fluid_3d_voxels = 1_000_000, # ~235 MiB/rep
            est_des_entities = 50_000,
        )
        per_rep = estimate_host_ram_bytes(wl_reps_heavy; n_workers = 1)
        @test per_rep > UInt64(200) * UInt64(1024^2)
        # Headless with ~780 MiB total -> 524 MiB usable -> at most 2 workers (NOT 8)
        hw_low_ram = HardwareProfile(;
            cpu_logical_threads = 16,
            cpu_physical_cores = 8,
            julia_threads = 8,
            free_ram_bytes = UInt64(780) * UInt64(1024^2),
            total_ram_bytes = UInt64(2048) * UInt64(1024^2),
            is_interactive_viz = false,
        )
        p_ram = arbitrate_execution_plan(hw_low_ram, wl_reps_heavy)
        @test p_ram.replication_mode == :cpu_outer_parallel
        @test p_ram.replication_workers == 2

        d = execution_plan_to_dict(p_ram, hw_low_ram, wl_reps_heavy)
        @test haskey(d, "estimated_ram_bytes")
        @test haskey(d["hardware"], "available_cpu_cores")
        @test haskey(d["hardware"], "cgroup_cpu_limit")
        @test haskey(d["workload"], "fluid_bytes_per_float")
        @test haskey(d["workload"], "est_des_entities")
    end

    @testset "6. Windows & macOS Hardware Prober Pure Math & Cross-OS Safety" begin
        @test SimCore._parse_win32_filetime(UInt32(0x1234_5678), UInt32(0x0000_0001)) == UInt64(0x0000_0001_1234_5678)

        # Windows kernelTime includes idleTime:
        # d_idle = 10_000, d_kernel = 14_000 (kernel busy = 4_000), d_user = 4_000 => total_busy = 8_000, total_all = 18_000... wait:
        # Clean case: d_idle = 800, d_kernel = 1_000 (kernel_busy = 200), d_user = 600 => d_busy = 800, d_all = 1_600
        # d_self = 400 -> ext_busy = 400 out of 1_600 on 16 logical threads => 4.0 external cores
        w_ext = SimCore._compute_windows_external_load_cores(
            UInt64(1_000), UInt64(2_000), UInt64(1_000), UInt64(200),
            UInt64(1_800), UInt64(3_000), UInt64(1_600), UInt64(600),
            16,
        )
        @test w_ext ≈ 4.0 atol=1e-9

        # Zero elapsed time sentinel
        @test SimCore._compute_windows_external_load_cores(
            UInt64(100), UInt64(200), UInt64(50), UInt64(10),
            UInt64(100), UInt64(200), UInt64(50), UInt64(10),
            8,
        ) < 0.0

        # Self >= total_busy clamps to 0.0
        @test SimCore._compute_windows_external_load_cores(
            UInt64(0), UInt64(800), UInt64(200), UInt64(100),
            UInt64(700), UInt64(900), UInt64(300), UInt64(600),
            8,
        ) == 0.0

        wp = WindowsHardwareProber()
        _alloc_check_sample(wp)
        _alloc_check_probe(wp)
        @test 1 <= _alloc_check_probe(wp) <= Sys.CPU_THREADS
        @test (@allocated _alloc_check_probe(wp)) == 0

        mp = MacOSHardwareProber()
        _alloc_check_sample(mp)
        _alloc_check_probe(mp)
        @test 1 <= _alloc_check_probe(mp) <= Sys.CPU_THREADS
        @test (@allocated _alloc_check_probe(mp)) == 0

        if Sys.iswindows()
            @test default_hardware_prober() isa WindowsHardwareProber
            wp_live = default_hardware_prober()
            probe_unused_capacity!(wp_live)
            sleep(0.02)
            s_win = probe_unused_capacity!(wp_live; include_memory = true)
            @test wp_live.has_prev == true
            @test 1 <= s_win.available_cpu_cores <= Sys.CPU_THREADS
            @test 1 <= detect_physical_cores() <= Sys.CPU_THREADS
            @test detect_cpu_cache_hierarchy()[1] >= 16 * 1024
            @test (@allocated _alloc_check_default_probe()) == 0
        elseif Sys.isapple()
            @test default_hardware_prober() isa MacOSHardwareProber
            @test 1 <= detect_physical_cores() <= Sys.CPU_THREADS
            @test detect_cpu_cache_hierarchy()[1] >= 16 * 1024
            @test (@allocated _alloc_check_default_probe()) == 0
        end
    end
end
