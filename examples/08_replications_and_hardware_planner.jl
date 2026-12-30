# 08_replications_and_hardware_planner.jl — Output Analysis & Hardware Execution Planning
#
# Demonstrates:
#   - `batch_means_ci` on a single long run (exact Student-t quantiles)
#   - Independent multi-seed `replicate` vs. multi-threaded `replicate_parallel`
#   - Live host probing (`probe_hardware`) and capability-safe CPU/GPU execution
#     arbitration (`WorkloadProfile`, `ExecutionOverrides`, `arbitrate_execution_plan`)

using SimCore
using Random

println("=== SimCore Example 8: Output Analysis & HardwarePlanner ===")

# Helper: simulate a lightweight synthetic M/M/1-like sojourn sample stream
# True mean μ = 5.0 with slight AR(1) autocorrelation φ = 0.6
function simulate_sojourn_run(seed::Int; n_warmup::Int = 500, n_obs::Int = 3_000)
    rng = Xoshiro(seed)
    p = StatsPipeline(warmup = WARMUP_FIXED, warmup_n = n_warmup, record_samples = true)
    y = 0.0
    for i in 1:(n_warmup + n_obs)
        y = 0.6 * y + 0.4 * (5.0 + 2.0 * randn(rng))
        w = max(0.05, y)
        record_arrival!(p)
        record_queue_length!(p, max(0, round(Int, w * 0.8)), 1.0)
        record_departure!(p, max(0.0, w - 1.0), w)
    end
    return p
end

# 1. Single long run -> Method of Batch Means (decorrelates AR(1) autocorrelation)
p_long = simulate_sojourn_run(42; n_warmup = 500, n_obs = 6_000)
bm = batch_means_ci(p_long._sojourn_samples; k = 30, alpha = 0.05)
println("\n[1] Batch Means 95% CI (k = $(bm.n_batches) batches of $(bm.batch_size)):")
println("    W̄ = $(round(bm.mean; digits=3))  95% CI = [$(round(bm.ci_lo; digits=3)), $(round(bm.ci_hi; digits=3))]")
@assert bm.ci_lo < 5.0 < bm.ci_hi

# 2. Independent replications: sequential vs. thread-parallel (must match bit-for-bit!)
rep_seq = replicate(12; seed_offset = 100) do seed
    sim_summary(simulate_sojourn_run(seed; n_warmup = 300, n_obs = 1_500))
end
rep_par = replicate_parallel(12; seed_offset = 100) do seed
    sim_summary(simulate_sojourn_run(seed; n_warmup = 300, n_obs = 1_500))
end

println("\n[2] Multi-Seed Replications (n = 12, Threads.nthreads() = $(Threads.nthreads())):")
println("    Sequential: W̄ = $(round(rep_seq.W.mean; digits=3)) ± $(round(rep_seq.W.ci_hi - rep_seq.W.mean; digits=3))")
println("    Parallel:   W̄ = $(round(rep_par.W.mean; digits=3)) ± $(round(rep_par.W.ci_hi - rep_par.W.mean; digits=3))")
@assert isapprox(rep_seq.W.mean, rep_par.W.mean; atol = 1e-12)
@assert isapprox(rep_seq.W.ci_hi, rep_par.W.ci_hi; atol = 1e-12)

# 3. Live hardware probing & policy-capped execution planning
hw = probe_hardware()
wl = WorkloadProfile(
    n_des_zones     = 32,
    n_submodels     = 4,
    n_abm_agents    = 5_000,
    n_fluid_3d_voxels = 64^3,
    n_replications  = 12,
)
plan_cpu = arbitrate_execution_plan(hw, wl,
    ExecutionOverrides(allow_gpu = false, max_cpu_threads = 4))
plan_dict = execution_plan_to_dict(plan_cpu, hw, wl)

println("\n[3] HardwarePlanner Arbitration (CPU-Only Policy Cap <= 4 threads):")
println("    Host CPU cores:  ", hw.cpu_physical_cores, " physical / ", hw.cpu_logical_threads, " logical")
println("    DES backend:     ", plan_cpu.des_backend, " (threads = ", plan_cpu.des_threads, ")")
println("    ABM backend:     ", plan_cpu.abm_backend, " (threads = ", plan_cpu.abm_threads, ")")
println("    Fluid backend:   ", plan_cpu.fluid_backend, " (threads = ", plan_cpu.fluid_threads, ")")
@assert plan_cpu.des_threads <= 4 && plan_cpu.abm_threads <= 4 && plan_cpu.fluid_threads <= 4
@assert haskey(plan_dict, "des_backend")
println("\nAll output analysis & hardware planner assertions passed.")
