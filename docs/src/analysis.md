# [Output Analysis & Replications](@id Output-Analysis)

## Mathematical Verification via Little's Law

In steady state, every queueing system satisfies **Little's Law** (Little 1961):

$$L = \lambda_{\text{eff}} \cdot W$$

[`check_littles_law`](@ref) verifies internal consistency on any `sim_summary(pipeline)` output:

```@example sc_out
using SimCore, Random

rng = Xoshiro(42)
p = StatsPipeline(warmup = WARMUP_NONE, record_samples = true)
for _ in 1:4_000
    w = 3.0 + 0.5 * randn(rng)
    record_arrival!(p)
    record_queue_length!(p, 3, 1.0)   # λ = 1/s, W ≈ 3s => L ≈ 3
    record_departure!(p, max(0.0, w - 1.0), max(0.1, w))
end

sm = sim_summary(p)
ok, rel_err = check_littles_law(sm; tol = 0.05)
println("Little's Law pass = $ok (relative discrepancy = $(round(100 * rel_err; digits = 2))%)")
```

---

## Method of Batch Means (`batch_means_ci`)

For a single long run with `StatsPipeline(record_samples = true)`, consecutive departures are autocorrelated. [`batch_means_ci`](@ref) partitions the post-warmup samples into `k` non-overlapping batches and applies exact Student-$t$ quantiles to the batch means:

```@example sc_out
ci = batch_means_ci(p._sojourn_samples; k = 30, alpha = 0.05)
hw = ci.ci_hi - ci.mean
println("Mean W = $(round(ci.mean; digits = 4)) ± $(round(hw; digits = 4)) ",
        "(95% CI: [$(round(ci.ci_lo; digits = 4)), $(round(ci.ci_hi; digits = 4))], ",
        "k = $(ci.n_batches) batches of $(ci.batch_size))")
```

---

## Independent Multi-Seed Replications (`replicate` & `replicate_parallel`)

For strictly i.i.d. confidence intervals across independent seeds (Law & Kelton §9.4), use [`replicate`](@ref) or thread-parallel [`replicate_parallel`](@ref). Both return a `NamedTuple` where each numeric field maps to `(mean, ci_lo, ci_hi, std_dev)`:

```@example sc_out
function run_one_seed(seed::Int)
    r = Xoshiro(seed)
    pl = StatsPipeline(warmup = WARMUP_NONE)
    for _ in 1:1_000
        w = max(0.1, 4.0 + 1.2 * randn(r))
        record_arrival!(pl)
        record_queue_length!(pl, round(Int, w), 1.0)
        record_departure!(pl, max(0.0, w - 1.0), w)
    end
    return sim_summary(pl)
end

rep = replicate_parallel(10; seed_offset = 100) do seed
    run_one_seed(seed)
end
println("Parallel 10-seed W = $(round(rep.W.mean; digits = 3)) ",
        "± $(round(rep.W.ci_hi - rep.W.mean; digits = 3)) (std = $(round(rep.W.std_dev; digits = 3)))")
```

See `examples/08_replications_and_hardware_planner.jl` for a full comparison of `batch_means_ci`, `replicate`, and `replicate_parallel`.
