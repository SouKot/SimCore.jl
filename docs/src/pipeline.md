# [Statistics Pipeline & Streaming Accumulators](@id Statistics-Pipeline)

## Overview

Storing raw arrays of $10^7$ timestamps causes heavy GC pressure and cache thrashing. [`StatsPipeline`](@ref) computes exact means, variances, time-weighted averages, extrema, and streaming quantiles in **$O(1)$ memory** using single-pass numerical accumulators:

| Collector | Metric Tracked | Algorithm | Space Complexity |
| :--- | :--- | :--- | :--- |
| [`MeanCollector`](@ref) | Mean, sample variance, std | Welford (1962) | $O(1)$ |
| [`WeightedMeanCollector`](@ref) | Time-weighted average ($L$, utilization) | West (1979) | $O(1)$ |
| [`ExtremaCollector`](@ref) | Running min and max | Online update | $O(1)$ |
| [`P2QuantileCollector`](@ref) | Streaming quantiles ($P_{50}, P_{95}, P_{99}$) | Jain–Chlamtac $P^2$ (1985) | $O(1)$ (5 markers) |
| [`CounterCollector`](@ref) | Arrivals, departures, blocks | Integer register | $O(1)$ |

---

## Using Individual Collectors Directly

Every collector implements `StatsAPI.fit!` and `collector_value` (or `value`):

```@example sc_pipe
using SimCore, Random

rng = Xoshiro(101)
mc = MeanCollector()
q95 = P2QuantileCollector(0.95)
ext = ExtremaCollector()

for _ in 1:5_000
    x = -log(rand(rng)) * 4.0   # Exp(mean = 4.0), theoretical P95 = -4 * ln(0.05) ≈ 11.98
    fit!(mc, x)
    fit!(q95, x)
    fit!(ext, x)
end

ex = collector_value(ext)
println("Welford mean = ", round(collector_value(mc); digits = 3),
        " | P95 = ", round(collector_value(q95); digits = 2),
        " (theory 11.98) | Extrema = (", round(ex.min; digits = 2), ", ", round(ex.max; digits = 2), ")")
```

---

## Using `StatsPipeline`

Feed arrivals, time-weighted queue durations, and departures directly into [`StatsPipeline`](@ref), then extract a complete summary `NamedTuple` via [`sim_summary`](@ref):

```@example sc_pipe
pipeline = StatsPipeline(warmup = WARMUP_FIXED, warmup_n = 200)

for i in 1:2_200
    w_q = -log(rand(rng)) * 2.0
    s_t = -log(rand(rng)) * 1.0
    record_arrival!(pipeline)
    record_queue_length!(pipeline, 3, 1.0)
    record_utilization!(pipeline, 0.75)
    record_idle!(pipeline, 0.25)
    record_departure!(pipeline, w_q, w_q + s_t)
end

sm = sim_summary(pipeline)
println("L = ", round(sm.L; digits = 2),
        " | W = ", round(sm.W; digits = 3),
        " | W_quantile (P95) = ", round(sm.W_quantile; digits = 2),
        " | Utilization = ", round(100 * sm.utilization; digits = 1), "%",
        " | Throughput = ", round(sm.throughput; digits = 3), "/s")
```

See `examples/03_littles_law_audit.jl` for an end-to-end Riemann Little's Law verification.
