# [Warmup & Transient Detection](@id Warmup-Detection)

## The Initialization Bias Problem

Discrete-event simulations typically start empty and idle ($L(0) = 0$). For steady-state performance estimation, observations collected during the initial transient ramp bias sample means away from their ergodic values.

`SimCore.jl` supports both fixed-departure warmup and online steady-state detection via **Welch's Moving Average Procedure** (Welch 1983).

---

## Online `WelchDetector`

[`WelchDetector`](@ref) groups streaming observations into consecutive windows of length `window_size` and monitors the coefficient of variation across the last 3 completed window means. Once $\text{CV} < \text{threshold}$, [`warmup_complete`](@ref) flips to `true`:

```@example sc_welch
using SimCore, Random

rng = Xoshiro(7)
# Synthetic transient ramp converging from 0 -> 5.0
obs = [5.0 * (1.0 - exp(-i / 60.0)) + 0.25 * randn(rng) for i in 1:600]

detector = WelchDetector(window_size = 50, threshold = 0.05)
cutoff = let c = 0
    for (i, y) in enumerate(obs)
        update!(detector, y)
        if warmup_complete(detector)
            c = i
            break
        end
    end
    c
end
println("Steady state detected at observation i = ", cutoff,
        " (steady-state mean ≈ ", round(sum(obs[cutoff:end]) / length(obs[cutoff:end]); digits = 2), ")")
```

---

## Warmup Modes in `StatsPipeline`

[`WarmupPolicy`](@ref) supports three strategies via [`WarmupMode`](@ref):

1. **`WARMUP_NONE` / `WARMUP_IMMEDIATE`**: Record every observation from $t = 0$ (ideal for terminating shift simulations).
2. **`WARMUP_FIXED`**: Discard the first `warmup_n` departures before feeding collectors.
3. **`WARMUP_AUTO`**: Gate statistics automatically using an internal [`WelchDetector`](@ref).

```@example sc_welch
p_none  = StatsPipeline(warmup = WARMUP_NONE)
p_fixed = StatsPipeline(warmup = WARMUP_FIXED, warmup_n = 500)
p_auto  = StatsPipeline(warmup = WARMUP_AUTO)
println("Modes configured: ", p_none.warmup.mode, ", ", p_fixed.warmup.mode, ", ", p_auto.warmup.mode)
```

See `examples/02_welch_warmup_detection.jl` for a full standalone demonstration.
