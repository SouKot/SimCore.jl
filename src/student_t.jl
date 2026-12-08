"""
    student_t.jl — Exact, zero-dependency, zero-allocation Student-t quantile

Computes `_t_critical(df::Int, alpha::Float64)` where `alpha` is the one-tailed
upper probability P(T_df > t) = alpha (e.g. alpha = 0.025 for a 95% two-tailed CI).

Uses Lanczos log-gamma + modified Lentz regularized incomplete beta I_x(df/2, 1/2)
with Acklam normal quantile + Hill (1970) Cornish-Fisher seed and Newton-Raphson polish.
Achieves < 1e-10 relative accuracy for all df >= 1 and alpha in (1e-6, 0.5) with 0 B alloc.
"""

const _LANCZOS_COEFFS = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)

@inline function _log_gamma(z::Float64)::Float64
    if z < 0.5
        return log(pi / sin(pi * z)) - _log_gamma(1.0 - z)
    end
    zm1 = z - 1.0
    x = _LANCZOS_COEFFS[1] +
        _LANCZOS_COEFFS[2] / (zm1 + 1.0) +
        _LANCZOS_COEFFS[3] / (zm1 + 2.0) +
        _LANCZOS_COEFFS[4] / (zm1 + 3.0) +
        _LANCZOS_COEFFS[5] / (zm1 + 4.0) +
        _LANCZOS_COEFFS[6] / (zm1 + 5.0) +
        _LANCZOS_COEFFS[7] / (zm1 + 6.0) +
        _LANCZOS_COEFFS[8] / (zm1 + 7.0) +
        _LANCZOS_COEFFS[9] / (zm1 + 8.0)
    t = zm1 + 7.5
    return 0.5 * log(2.0 * pi) + (zm1 + 0.5) * log(t) - t + log(x)
end

@inline _log_beta(a::Float64, b::Float64)::Float64 =
    _log_gamma(a) + _log_gamma(b) - _log_gamma(a + b)

function _betacf(a::Float64, b::Float64, x::Float64)::Float64
    max_iter = 200
    eps = 1e-15
    fpmin = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin
        d = fpmin
    end
    d = 1.0 / d
    h = d

    for m in 1:max_iter
        m2 = 2.0 * Float64(m)
        aa = Float64(m) * (b - Float64(m)) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin
            d = fpmin
        end
        c = 1.0 + aa / c
        if abs(c) < fpmin
            c = fpmin
        end
        d = 1.0 / d
        h *= d * c

        aa = -(a + Float64(m)) * (qab + Float64(m)) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin
            d = fpmin
        end
        c = 1.0 + aa / c
        if abs(c) < fpmin
            c = fpmin
        end
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps
            break
        end
    end
    return h
end

function _betainc_reg(a::Float64, b::Float64, x::Float64)::Float64
    x <= 0.0 && return 0.0
    x >= 1.0 && return 1.0
    bt = exp(a * log(x) + b * log(1.0 - x) - _log_beta(a, b))
    if x < (a + 1.0) / (a + b + 2.0)
        return bt * _betacf(a, b, x) / a
    else
        return 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    end
end

function _norm_invcdf_upper(alpha::Float64)::Float64
    # alpha in (0, 0.5) => p = 1 - alpha in (0.5, 1.0)
    if alpha < 0.02425
        q = sqrt(-2.0 * log(alpha))
        num = (((((-7.784894002430293e-03 * q - 3.223964580411365e-01) * q - 2.400758277161838e+00) * q - 2.549732539343734e+00) * q + 4.374664141464968e+00) * q + 2.938163982698783e+00)
        den = ((((7.784695709041462e-03 * q + 3.224671290700398e-01) * q + 2.445134137142996e+00) * q + 3.754408661907416e+00) * q + 1.0)
        return -num / den
    else
        q = (1.0 - alpha) - 0.5
        r = q * q
        num = (((((-3.969683028665376e+01 * r + 2.209460984245205e+02) * r - 2.759285104469687e+02) * r + 1.383577518672690e+02) * r - 3.066479806614716e+01) * r + 2.506628277459239e+00) * q
        den = (((((-5.447609879822406e+01 * r + 1.615858368580409e+02) * r - 1.556989798598866e+02) * r + 6.680131188771972e+01) * r - 1.328068155288572e+01) * r + 1.0)
        return num / den
    end
end

@inline function _student_t_upper_tail(t::Float64, df::Int)::Float64
    t <= 0.0 && return 0.5
    v = Float64(df)
    x = v / (v + t * t)
    return 0.5 * _betainc_reg(0.5 * v, 0.5, x)
end

@inline function _student_t_pdf(t::Float64, df::Int)::Float64
    v = Float64(df)
    log_c = _log_gamma(0.5 * (v + 1.0)) - _log_gamma(0.5 * v) - 0.5 * log(v * pi)
    return exp(log_c - 0.5 * (v + 1.0) * log1p((t * t) / v))
end

"""
    _t_critical(df::Int, alpha::Float64) -> Float64

Exact one-tailed upper critical value `t` such that `P(T_df > t) = alpha`,
with `df >= 1` and `0 < alpha < 0.5` (e.g., `alpha = 0.025` for a 95% two-tailed CI).
"""
function _t_critical(df::Int, alpha::Float64)::Float64
    df >= 1 || throw(DomainError(df, "df must be >= 1"))
    (0.0 < alpha < 0.5) || throw(DomainError(alpha, "one-tailed alpha must be in (0, 0.5)"))

    df == 1 && return tan(pi * (0.5 - alpha))
    df == 2 && return (1.0 - 2.0 * alpha) / sqrt(2.0 * alpha * (1.0 - alpha))

    z = _norm_invcdf_upper(alpha)
    v = Float64(df)
    z2 = z * z
    z3 = z2 * z
    z5 = z3 * z2
    z7 = z5 * z2
    t = z +
        (z3 + z) / (4.0 * v) +
        (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * v * v) +
        (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * v * v * v)

    for _ in 1:10
        err = _student_t_upper_tail(t, df) - alpha
        pdf = _student_t_pdf(t, df)
        t_next = max(1e-12, t + err / pdf)
        if abs(t_next - t) <= 1e-12 * max(1.0, t)
            return t_next
        end
        t = t_next
    end
    return t
end
