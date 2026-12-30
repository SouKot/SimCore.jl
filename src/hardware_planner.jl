# packages/SimCore/src/hardware_planner.jl
#
# Phase 4: Whole-Machine Hardware Assessment & Multi-Paradigm Resource Arbitrator.
# Provides zero-allocation / sub-millisecond hardware probing, scene workload profiling,
# and contention-aware execution planning across DES, ABM, Fluid, Stats, and Replications.

"""
    HardwareProfile

Snapshot of the host machine's compute and memory resources, calibrated topology/cache/roofline
metrics, live unused OS CPU core capacity, external contention load, container quota limits,
and whether an interactive 3D visualization viewport is active on the same machine.
"""
struct HardwareProfile
    cpu_logical_threads     :: Int
    cpu_physical_cores      :: Int
    julia_threads           :: Int
    total_ram_bytes         :: UInt64
    free_ram_bytes          :: UInt64
    has_cuda                :: Bool
    gpu_name                :: String
    gpu_sm_count            :: Int
    gpu_total_vram          :: UInt64
    gpu_free_vram           :: UInt64
    is_interactive_viz      :: Bool
    cpu_fast_cores          :: Int
    l1d_cache_bytes         :: Int
    l2_cache_bytes          :: Int
    l3_cache_bytes          :: Int
    cpu_thread_wake_us      :: Float64
    cpu_mem_bw_gbps         :: Float64
    gpu_launch_us           :: Float64
    gpu_mem_bw_gbps         :: Float64
    pcie_bw_gbps            :: Float64
    available_cpu_cores     :: Int
    external_cpu_load_cores :: Float64
    cgroup_cpu_limit        :: Int
end

# 11-argument positional constructor for backward compatibility
function HardwareProfile(
    cpu_logical_threads :: Int,
    cpu_physical_cores  :: Int,
    julia_threads       :: Int,
    total_ram_bytes     :: UInt64,
    free_ram_bytes      :: UInt64,
    has_cuda            :: Bool,
    gpu_name            :: String,
    gpu_sm_count        :: Int,
    gpu_total_vram      :: UInt64,
    gpu_free_vram       :: UInt64,
    is_interactive_viz  :: Bool,
)
    phys = max(1, cpu_physical_cores)
    return HardwareProfile(
        max(1, cpu_logical_threads),
        phys,
        max(1, julia_threads),
        total_ram_bytes,
        free_ram_bytes,
        has_cuda,
        gpu_name,
        max(0, gpu_sm_count),
        gpu_total_vram,
        gpu_free_vram,
        is_interactive_viz,
        phys,
        32 * 1024,
        1024 * 1024,
        16 * 1024 * 1024,
        5.5,
        24.0,
        has_cuda ? 8.5 : 0.0,
        has_cuda ? 220.0 : 0.0,
        has_cuda ? 11.5 : 0.0,
        phys,
        0.0,
        0,
    )
end

# 20-argument positional constructor for backward compatibility
function HardwareProfile(
    cpu_logical_threads :: Int,
    cpu_physical_cores  :: Int,
    julia_threads       :: Int,
    total_ram_bytes     :: UInt64,
    free_ram_bytes      :: UInt64,
    has_cuda            :: Bool,
    gpu_name            :: String,
    gpu_sm_count        :: Int,
    gpu_total_vram      :: UInt64,
    gpu_free_vram       :: UInt64,
    is_interactive_viz  :: Bool,
    cpu_fast_cores      :: Int,
    l1d_cache_bytes     :: Int,
    l2_cache_bytes      :: Int,
    l3_cache_bytes      :: Int,
    cpu_thread_wake_us  :: Float64,
    cpu_mem_bw_gbps     :: Float64,
    gpu_launch_us       :: Float64,
    gpu_mem_bw_gbps     :: Float64,
    pcie_bw_gbps        :: Float64,
)
    phys = max(1, cpu_physical_cores)
    return HardwareProfile(
        max(1, cpu_logical_threads),
        phys,
        max(1, julia_threads),
        total_ram_bytes,
        free_ram_bytes,
        has_cuda,
        gpu_name,
        max(0, gpu_sm_count),
        gpu_total_vram,
        gpu_free_vram,
        is_interactive_viz,
        clamp(cpu_fast_cores, 1, phys),
        max(16 * 1024, l1d_cache_bytes),
        max(128 * 1024, l2_cache_bytes),
        max(1024 * 1024, l3_cache_bytes),
        max(0.1, cpu_thread_wake_us),
        max(1.0, cpu_mem_bw_gbps),
        max(0.0, gpu_launch_us),
        max(0.0, gpu_mem_bw_gbps),
        max(0.0, pcie_bw_gbps),
        phys,
        0.0,
        0,
    )
end

function HardwareProfile(;
    cpu_logical_threads     :: Int = Sys.CPU_THREADS,
    cpu_physical_cores      :: Int = max(1, Sys.CPU_THREADS ÷ 2),
    julia_threads           :: Int = Threads.nthreads(),
    total_ram_bytes         :: UInt64 = Sys.total_memory(),
    free_ram_bytes          :: UInt64 = Sys.free_memory(),
    has_cuda                :: Bool = false,
    gpu_name                :: String = "none",
    gpu_sm_count            :: Int = 0,
    gpu_total_vram          :: UInt64 = UInt64(0),
    gpu_free_vram           :: UInt64 = UInt64(0),
    is_interactive_viz      :: Bool = false,
    cpu_fast_cores          :: Int = max(1, cpu_physical_cores),
    l1d_cache_bytes         :: Int = 32 * 1024,
    l2_cache_bytes          :: Int = 1024 * 1024,
    l3_cache_bytes          :: Int = 16 * 1024 * 1024,
    cpu_thread_wake_us      :: Float64 = 5.5,
    cpu_mem_bw_gbps         :: Float64 = 24.0,
    gpu_launch_us           :: Float64 = has_cuda ? 8.5 : 0.0,
    gpu_mem_bw_gbps         :: Float64 = has_cuda ? 220.0 : 0.0,
    pcie_bw_gbps            :: Float64 = has_cuda ? 11.5 : 0.0,
    cgroup_cpu_limit        :: Int = 0,
    external_cpu_load_cores :: Float64 = 0.0,
    available_cpu_cores     :: Int = 0,
)
    phys = max(1, cpu_physical_cores)
    cg_limit = max(0, cgroup_cpu_limit)
    eff_phys = cg_limit > 0 ? max(1, min(phys, cg_limit)) : phys
    ext_load = max(0.0, external_cpu_load_cores)
    avail = available_cpu_cores > 0 ?
        clamp(available_cpu_cores, 1, eff_phys) :
        clamp(eff_phys - floor(Int, ext_load + 0.5), 1, eff_phys)
    return HardwareProfile(
        max(1, cpu_logical_threads),
        phys,
        max(1, julia_threads),
        total_ram_bytes,
        free_ram_bytes,
        has_cuda,
        gpu_name,
        max(0, gpu_sm_count),
        gpu_total_vram,
        gpu_free_vram,
        is_interactive_viz,
        clamp(cpu_fast_cores, 1, phys),
        max(16 * 1024, l1d_cache_bytes),
        max(128 * 1024, l2_cache_bytes),
        max(1024 * 1024, l3_cache_bytes),
        max(0.1, cpu_thread_wake_us),
        max(1.0, cpu_mem_bw_gbps),
        max(0.0, gpu_launch_us),
        max(0.0, gpu_mem_bw_gbps),
        max(0.0, pcie_bw_gbps),
        avail,
        ext_load,
        cg_limit,
    )
end

const _CACHED_PHYSICAL_CORES = Ref{Int}(0)
const _CACHED_CACHE_SIZES    = Ref{Tuple{Int, Int, Int}}((0, 0, 0))
const _CACHED_CPU_ROOFLINE   = Ref{Tuple{Float64, Float64}}((0.0, 0.0))

function _parse_sysfs_size_bytes(raw::AbstractString)::Int
    s = uppercase(strip(raw))
    isempty(s) && return 0
    if endswith(s, "K")
        v = tryparse(Int, s[1:end-1])
        return v !== nothing ? v * 1024 : 0
    elseif endswith(s, "M")
        v = tryparse(Int, s[1:end-1])
        return v !== nothing ? v * 1024 * 1024 : 0
    else
        v = tryparse(Int, s)
        return v !== nothing ? v : 0
    end
end

"""
    detect_cpu_cache_hierarchy() -> (l1d_bytes::Int, l2_bytes::Int, l3_bytes::Int)

Read L1d, L2, and shared L3 cache sizes from OS topology files (cached after first call).
"""
function detect_cpu_cache_hierarchy()::Tuple{Int, Int, Int}
    cached = _CACHED_CACHE_SIZES[]
    cached[3] > 0 && return cached
    l1d = 32 * 1024
    l2  = 1024 * 1024
    l3  = 16 * 1024 * 1024
    try
        if Sys.islinux() && isdir("/sys/devices/system/cpu/cpu0/cache")
            for idx in 0:5
                dir = "/sys/devices/system/cpu/cpu0/cache/index$(idx)"
                isdir(dir) || continue
                lvl_file  = joinpath(dir, "level")
                type_file = joinpath(dir, "type")
                size_file = joinpath(dir, "size")
                (isfile(lvl_file) && isfile(size_file)) || continue
                lvl = something(tryparse(Int, strip(read(lvl_file, String))), 0)
                ctype = isfile(type_file) ? lowercase(strip(read(type_file, String))) : ""
                sz = _parse_sysfs_size_bytes(read(size_file, String))
                sz <= 0 && continue
                if lvl == 1 && (ctype == "data" || ctype == "unified")
                    l1d = sz
                elseif lvl == 2
                    l2 = sz
                elseif lvl == 3
                    l3 = sz
                end
            end
        elseif Sys.iswindows()
            len_ref = Ref{UInt32}(0)
            ccall((:GetLogicalProcessorInformationEx, "kernel32"), Int32,
                  (UInt32, Ptr{UInt8}, Ptr{UInt32}), UInt32(2), C_NULL, len_ref)
            if len_ref[] >= 0x18 && len_ref[] <= 0x0010_0000
                buf = Vector{UInt8}(undef, len_ref[])
                ok = ccall((:GetLogicalProcessorInformationEx, "kernel32"), Int32,
                           (UInt32, Ptr{UInt8}, Ptr{UInt32}), UInt32(2), buf, len_ref)
                if ok != 0
                    got_l1 = false
                    got_l2 = false
                    got_l3 = false
                    pos = 1
                    nbytes = Int(len_ref[])
                    @inbounds while pos + 24 <= nbytes
                        rel = GC.@preserve buf unsafe_load(Ptr{UInt32}(pointer(buf, pos)))
                        sz_rec = Int(GC.@preserve buf unsafe_load(Ptr{UInt32}(pointer(buf, pos + 4))))
                        sz_rec < 24 && break
                        if rel == UInt32(2)
                            lvl = buf[pos + 8]
                            csz = Int(GC.@preserve buf unsafe_load(Ptr{UInt32}(pointer(buf, pos + 12))))
                            ctype = GC.@preserve buf unsafe_load(Ptr{UInt32}(pointer(buf, pos + 16)))
                            if csz > 0
                                if lvl == 0x01 && (ctype == UInt32(2) || ctype == UInt32(0)) && !got_l1
                                    l1d = csz; got_l1 = true
                                elseif lvl == 0x02 && !got_l2
                                    l2 = csz; got_l2 = true
                                elseif lvl == 0x03 && !got_l3
                                    l3 = csz; got_l3 = true
                                end
                            end
                        end
                        pos += sz_rec
                    end
                end
            end
        elseif Sys.isapple()
            for (cname, target_idx) in (("hw.l1dcachesize", 1), ("hw.l2cachesize", 2), ("hw.l3cachesize", 3))
                val_ref = Ref{UInt64}(0)
                sz_ref = Ref{Csize_t}(sizeof(UInt64))
                rc = ccall(:sysctlbyname, Cint,
                           (Cstring, Ptr{UInt64}, Ptr{Csize_t}, Ptr{Cvoid}, Csize_t),
                           cname, val_ref, sz_ref, C_NULL, 0)
                if rc == 0 && val_ref[] > 0
                    v = Int(val_ref[])
                    if target_idx == 1
                        l1d = v
                    elseif target_idx == 2
                        l2 = v
                    else
                        l3 = v
                    end
                end
            end
        end
    catch
    end
    res = (l1d, l2, l3)
    _CACHED_CACHE_SIZES[] = res
    return res
end

"""
    calibrate_cpu_roofline() -> (thread_wake_us::Float64, mem_bw_gbps::Float64)

Run a sub-5ms startup micro-benchmark (cached once per Julia session) to measure the host's
actual `Threads.@threads` barrier wake latency and DRAM triad bandwidth.
"""
function calibrate_cpu_roofline()::Tuple{Float64, Float64}
    cached = _CACHED_CPU_ROOFLINE[]
    cached[2] > 0.0 && return cached
    wake_us = 5.5
    bw_gbps = 24.0
    try
        if Threads.nthreads() >= 2
            sink = zeros(Int, Threads.nthreads())
            Threads.@threads :static for i in 1:Threads.nthreads()
                @inbounds sink[i] = i
            end
            t0 = time_ns()
            for _ in 1:32
                Threads.@threads :static for i in 1:Threads.nthreads()
                    @inbounds sink[i] += 1
                end
            end
            wake_us = clamp((time_ns() - t0) / 32.0 / 1e3, 0.5, 50.0)
        end
        n_elem = 262_144 # 1 MiB per vector (3 MiB triad total)
        a = ones(Float32, n_elem)
        b = fill(2.0f0, n_elem)
        c = zeros(Float32, n_elem)
        @inbounds @simd for i in 1:n_elem
            c[i] = a[i] + 0.5f0 * b[i]
        end
        t1 = time_ns()
        for _ in 1:8
            @inbounds @simd for i in 1:n_elem
                c[i] = a[i] + 0.5f0 * b[i]
            end
        end
        dt_s = max(1e-9, (time_ns() - t1) / 8.0 / 1e9)
        bytes_moved = 3.0 * n_elem * sizeof(Float32)
        # Scale single-core streaming bandwidth by min(physical_cores, 4) for multi-channel DRAM saturation
        scale_cores = min(4.0, Float64(max(1, Threads.nthreads())))
        bw_gbps = clamp((bytes_moved / dt_s / 1e9) * max(1.0, 0.65 * scale_cores), 4.0, 400.0)
    catch
    end
    res = (wake_us, bw_gbps)
    _CACHED_CPU_ROOFLINE[] = res
    return res
end

"""
    detect_physical_cores() -> Int

Detect the number of physical CPU cores on the host machine (cached after first call).
Falls back to `max(1, Sys.CPU_THREADS ÷ 2)` if OS topology files are unavailable.
"""
function detect_physical_cores()::Int
    _CACHED_PHYSICAL_CORES[] > 0 && return _CACHED_PHYSICAL_CORES[]
    phys = max(1, Sys.CPU_THREADS ÷ 2)
    try
        if Sys.islinux() && isfile("/proc/cpuinfo")
            pairs = Set{Tuple{Int, Int}}()
            cur_pkg = 0
            cur_core = -1
            for line in eachline("/proc/cpuinfo")
                if startswith(line, "physical id")
                    parts = split(line, ':')
                    length(parts) >= 2 && (cur_pkg = something(tryparse(Int, strip(parts[2])), 0))
                elseif startswith(line, "core id")
                    parts = split(line, ':')
                    if length(parts) >= 2
                        cur_core = something(tryparse(Int, strip(parts[2])), -1)
                        cur_core >= 0 && push!(pairs, (cur_pkg, cur_core))
                    end
                end
            end
            if !isempty(pairs)
                phys = length(pairs)
            end
        elseif Sys.iswindows()
            len_ref = Ref{UInt32}(0)
            ccall((:GetLogicalProcessorInformationEx, "kernel32"), Int32,
                  (UInt32, Ptr{UInt8}, Ptr{UInt32}), UInt32(0), C_NULL, len_ref)
            if len_ref[] >= 0x08 && len_ref[] <= 0x0010_0000
                buf = Vector{UInt8}(undef, len_ref[])
                ok = ccall((:GetLogicalProcessorInformationEx, "kernel32"), Int32,
                           (UInt32, Ptr{UInt8}, Ptr{UInt32}), UInt32(0), buf, len_ref)
                if ok != 0
                    core_count = 0
                    pos = 1
                    nbytes = Int(len_ref[])
                    @inbounds while pos + 7 <= nbytes
                        rel = GC.@preserve buf unsafe_load(Ptr{UInt32}(pointer(buf, pos)))
                        sz_rec = Int(GC.@preserve buf unsafe_load(Ptr{UInt32}(pointer(buf, pos + 4))))
                        sz_rec < 8 && break
                        rel == UInt32(0) && (core_count += 1)
                        pos += sz_rec
                    end
                    core_count > 0 && (phys = core_count)
                end
            end
        elseif Sys.isapple()
            val_ref = Ref{Int32}(0)
            sz_ref = Ref{Csize_t}(sizeof(Int32))
            rc = ccall(:sysctlbyname, Cint,
                       (Cstring, Ptr{Int32}, Ptr{Csize_t}, Ptr{Cvoid}, Csize_t),
                       "hw.physicalcpu", val_ref, sz_ref, C_NULL, 0)
            rc == 0 && val_ref[] > 0 && (phys = Int(val_ref[]))
        end
    catch
    end
    phys = clamp(phys, 1, max(1, Sys.CPU_THREADS))
    _CACHED_PHYSICAL_CORES[] = phys
    return phys
end

"""
    AbstractHardwareProber

Abstract interface for querying host unused compute and memory capacity without
allocating inside runtime monitoring loops.
"""
abstract type AbstractHardwareProber end

"""
    OSCapacitySample

Immutable `isbits` snapshot of current OS CPU headroom, container/affinity caps,
external contention load, and physical RAM availability.
"""
struct OSCapacitySample
    effective_physical_cores :: Int
    cgroup_cpu_limit         :: Int
    affinity_cpu_count       :: Int
    external_cpu_load_cores  :: Float64
    available_cpu_cores      :: Int
    free_ram_bytes           :: UInt64
    total_ram_bytes          :: UInt64
    sample_timestamp_ns      :: UInt64
end

const _CPUS_ALLOWED_PREFIX = UInt8.(codeunits("Cpus_allowed_list:"))

@inline function _skip_hs_bytes(buf::Vector{UInt8}, pos::Int, len::Int)::Int
    @inbounds while pos <= len && (buf[pos] == 0x20 || buf[pos] == 0x09)
        pos += 1
    end
    return pos
end

@inline function _parse_uint64_bytes(buf::Vector{UInt8}, pos::Int, len::Int)::Tuple{Bool, UInt64, Int}
    val = UInt64(0)
    any_digit = false
    @inbounds while pos <= len
        b = buf[pos]
        if 0x30 <= b <= 0x39
            val = val * UInt64(10) + UInt64(b - 0x30)
            any_digit = true
            pos += 1
        else
            break
        end
    end
    return (any_digit, val, pos)
end

@inline function _parse_int_bytes(buf::Vector{UInt8}, pos::Int, len::Int)::Tuple{Bool, Int, Int}
    pos > len && return (false, 0, pos)
    neg = false
    @inbounds begin
        if buf[pos] == 0x2d # '-'
            neg = true
            pos += 1
        elseif buf[pos] == 0x2b # '+'
            pos += 1
        end
    end
    ok, uval, next_pos = _parse_uint64_bytes(buf, pos, len)
    ok || return (false, 0, pos)
    ival = Int(min(uval, UInt64(typemax(Int))))
    return (true, neg ? -ival : ival, next_pos)
end

@inline function _parse_float64_bytes(buf::Vector{UInt8}, pos::Int, len::Int)::Tuple{Bool, Float64, Int}
    ok_int, iv, pos1 = _parse_uint64_bytes(buf, pos, len)
    pos = pos1
    frac = 0.0
    scale = 0.1
    any_frac = false
    @inbounds if pos <= len && buf[pos] == 0x2e # '.'
        pos += 1
        while pos <= len
            b = buf[pos]
            if 0x30 <= b <= 0x39
                frac += Float64(b - 0x30) * scale
                scale *= 0.1
                any_frac = true
                pos += 1
            else
                break
            end
        end
    end
    (ok_int || any_frac) || return (false, 0.0, pos1)
    return (true, Float64(iv) + frac, pos)
end

function _read_file_into_buf!(buf::Vector{UInt8}, path::String)::Int
    isempty(path) && return -1
    @static if Sys.iswindows()
        isfile(path) || return -1
        try
            return open(path, "r") do io
                Int(readbytes!(io, buf, length(buf)))
            end
        catch
            return -1
        end
    else
        fd = ccall(:open, Cint, (Cstring, Cint), path, Cint(0))
        fd < 0 && return -1
        n = GC.@preserve buf ccall(:read, Cssize_t, (Cint, Ptr{UInt8}, Csize_t), fd, pointer(buf), Csize_t(length(buf)))
        ccall(:close, Cint, (Cint,), fd)
        return n < 0 ? -1 : Int(n)
    end
end

function _parse_proc_stat_bytes(buf::Vector{UInt8}, len::Int)::Tuple{Bool, UInt64, UInt64}
    len < 5 && return (false, UInt64(0), UInt64(0))
    @inbounds begin
        (buf[1] == 0x63 && buf[2] == 0x70 && buf[3] == 0x75 &&
         (buf[4] == 0x20 || buf[4] == 0x09)) || return (false, UInt64(0), UInt64(0))
    end
    pos = _skip_hs_bytes(buf, 5, len)
    user = UInt64(0)
    nice = UInt64(0)
    system = UInt64(0)
    idle = UInt64(0)
    iowait = UInt64(0)
    irq = UInt64(0)
    softirq = UInt64(0)
    steal = UInt64(0)
    parsed = 0
    @inbounds for idx in 1:8
        pos = _skip_hs_bytes(buf, pos, len)
        (pos > len || buf[pos] == 0x0a) && break
        ok, v, next_pos = _parse_uint64_bytes(buf, pos, len)
        ok || break
        pos = next_pos
        parsed = idx
        if idx == 1
            user = v
        elseif idx == 2
            nice = v
        elseif idx == 3
            system = v
        elseif idx == 4
            idle = v
        elseif idx == 5
            iowait = v
        elseif idx == 6
            irq = v
        elseif idx == 7
            softirq = v
        elseif idx == 8
            steal = v
        end
    end
    parsed < 4 && return (false, UInt64(0), UInt64(0))
    total_busy = user + nice + system + irq + softirq + steal
    total_all = total_busy + idle + iowait
    return (true, total_busy, total_all)
end

function _parse_proc_self_stat_bytes(buf::Vector{UInt8}, len::Int)::Tuple{Bool, UInt64}
    len <= 0 && return (false, UInt64(0))
    rparen = 0
    @inbounds for i in len:-1:1
        if buf[i] == 0x29 # ')'
            rparen = i
            break
        end
    end
    rparen == 0 && return (false, UInt64(0))
    pos = rparen + 1
    @inbounds for _ in 1:11
        pos = _skip_hs_bytes(buf, pos, len)
        pos > len && return (false, UInt64(0))
        while pos <= len && buf[pos] != 0x20 && buf[pos] != 0x09 && buf[pos] != 0x0a
            pos += 1
        end
    end
    pos = _skip_hs_bytes(buf, pos, len)
    ok1, utime, pos = _parse_uint64_bytes(buf, pos, len)
    ok1 || return (false, UInt64(0))
    pos = _skip_hs_bytes(buf, pos, len)
    ok2, stime, _ = _parse_uint64_bytes(buf, pos, len)
    ok2 || return (false, UInt64(0))
    return (true, utime + stime)
end

function _parse_proc_loadavg_bytes(buf::Vector{UInt8}, len::Int)::Tuple{Bool, Float64}
    pos = _skip_hs_bytes(buf, 1, len)
    ok, v, _ = _parse_float64_bytes(buf, pos, len)
    return (ok, v)
end

function _parse_cpuset_ranges_bytes(buf::Vector{UInt8}, start_pos::Int, len::Int)::Int
    pos = _skip_hs_bytes(buf, start_pos, len)
    count = 0
    @inbounds while pos <= len
        b = buf[pos]
        (b == 0x0a || b == 0x0d) && break
        if b == 0x2c || b == 0x20 || b == 0x09
            pos += 1
            continue
        end
        ok1, lo, pos1 = _parse_int_bytes(buf, pos, len)
        ok1 || break
        pos = pos1
        if pos <= len && buf[pos] == 0x2d # '-'
            ok2, hi, pos2 = _parse_int_bytes(buf, pos + 1, len)
            ok2 || break
            count += hi >= lo ? (hi - lo + 1) : 0
            pos = pos2
        else
            count += 1
        end
    end
    return count
end

function _parse_cpuset_list_bytes(buf::Vector{UInt8}, len::Int)::Int
    key_len = length(_CPUS_ALLOWED_PREFIX)
    len < key_len && return 0
    pos = 1
    @inbounds while pos + key_len - 1 <= len
        matched = true
        for k in 1:key_len
            if buf[pos + k - 1] != _CPUS_ALLOWED_PREFIX[k]
                matched = false
                break
            end
        end
        if matched
            return _parse_cpuset_ranges_bytes(buf, pos + key_len, len)
        end
        while pos <= len && buf[pos] != 0x0a
            pos += 1
        end
        pos += 1
    end
    return 0
end

function _parse_cgroup_v2_cpu_max_bytes(buf::Vector{UInt8}, len::Int)::Int
    pos = _skip_hs_bytes(buf, 1, len)
    pos > len && return 0
    @inbounds if buf[pos] == 0x6d || buf[pos] == 0x4d # 'm' or 'M' ("max")
        return 0
    end
    ok1, quota, pos1 = _parse_int_bytes(buf, pos, len)
    (ok1 && quota > 0) || return 0
    pos2 = _skip_hs_bytes(buf, pos1, len)
    ok2, period, _ = _parse_int_bytes(buf, pos2, len)
    (ok2 && period > 0) || return 0
    return max(1, quota ÷ period)
end

function _parse_cgroup_v1_quota_bytes(
    quota_buf::Vector{UInt8}, qlen::Int,
    period_buf::Vector{UInt8}, plen::Int,
)::Int
    qpos = _skip_hs_bytes(quota_buf, 1, qlen)
    ok1, quota, _ = _parse_int_bytes(quota_buf, qpos, qlen)
    (ok1 && quota > 0) || return 0
    ppos = _skip_hs_bytes(period_buf, 1, plen)
    ok2, period, _ = _parse_int_bytes(period_buf, ppos, plen)
    eff_period = (ok2 && period > 0) ? period : 100_000
    return max(1, quota ÷ eff_period)
end

@inline function _compute_external_load_cores(
    prev_total_busy::UInt64,
    prev_total_all::UInt64,
    prev_self::UInt64,
    cur_total_busy::UInt64,
    cur_total_all::UInt64,
    cur_self::UInt64,
    n_logical::Int,
)::Float64
    d_all = cur_total_all >= prev_total_all ? (cur_total_all - prev_total_all) : UInt64(0)
    d_all == 0 && return -1.0
    d_busy = cur_total_busy >= prev_total_busy ? (cur_total_busy - prev_total_busy) : UInt64(0)
    d_self = cur_self >= prev_self ? (cur_self - prev_self) : UInt64(0)
    ext_busy = d_busy > d_self ? Float64(d_busy - d_self) : 0.0
    n_log = Float64(max(1, n_logical))
    return clamp((ext_busy / Float64(d_all)) * n_log, 0.0, n_log)
end

"""
    LinuxProcProber <: AbstractHardwareProber

Zero-allocation (steady-state) Linux `/proc` & `cgroups` v1/v2 hardware capacity prober.
Maintains consecutive `/proc/stat` and `/proc/self/stat` jiffies to subtract HERMES's own
CPU usage from host CPU contention.
"""
mutable struct LinuxProcProber <: AbstractHardwareProber
    lock                  :: ReentrantLock
    prev_total_busy       :: UInt64
    prev_total_all        :: UInt64
    prev_self_jiff        :: UInt64
    has_prev              :: Bool
    last_limits_ns        :: UInt64
    cached_cgroup_limit   :: Int
    cached_affinity_count :: Int
    cached_total_ram      :: UInt64
    cached_free_ram       :: UInt64
    last_sample           :: OSCapacitySample
    buf                   :: Vector{UInt8}
    buf2                  :: Vector{UInt8}
    proc_stat_path        :: String
    proc_self_stat_path   :: String
    proc_self_status_path :: String
    proc_loadavg_path     :: String
    cgroup_v2_paths       :: Vector{String}
    cgroup_v1_quota_path  :: String
    cgroup_v1_period_path :: String
    cgroup_resolved       :: Bool
    limits_refresh_ns     :: UInt64
end

function LinuxProcProber(;
    proc_stat_path        :: String = "/proc/stat",
    proc_self_stat_path   :: String = "/proc/self/stat",
    proc_self_status_path :: String = "/proc/self/status",
    proc_loadavg_path     :: String = "/proc/loadavg",
    cgroup_v2_paths       :: Vector{String} = String[],
    cgroup_v1_quota_path  :: String = "",
    cgroup_v1_period_path :: String = "",
    cgroup_resolved       :: Bool = false,
    limits_refresh_ns     :: UInt64 = UInt64(2_000_000_000),
)
    init_sample = OSCapacitySample(1, 0, 0, 0.0, 1, UInt64(0), UInt64(0), UInt64(0))
    return LinuxProcProber(
        ReentrantLock(),
        UInt64(0), UInt64(0), UInt64(0), false,
        UInt64(0), 0, 0, UInt64(0), UInt64(0),
        init_sample,
        Vector{UInt8}(undef, 8192),
        Vector{UInt8}(undef, 384),
        proc_stat_path,
        proc_self_stat_path,
        proc_self_status_path,
        proc_loadavg_path,
        cgroup_v2_paths,
        cgroup_v1_quota_path,
        cgroup_v1_period_path,
        cgroup_resolved,
        limits_refresh_ns,
    )
end

function _discover_linux_cgroup_paths!(p::LinuxProcProber)
    p.cgroup_resolved && return nothing
    try
        if Sys.islinux() && isfile("/proc/self/cgroup")
            v2_rel = nothing
            v1_rel = nothing
            v1_ctrl = "cpu"
            for line in eachline("/proc/self/cgroup")
                parts = split(line, ':'; limit=3)
                length(parts) == 3 || continue
                ctrls = parts[2]
                rel = strip(parts[3], '/')
                if parts[1] == "0" && isempty(ctrls)
                    v2_rel = rel
                else
                    for c in split(ctrls, ',')
                        if c == "cpu" || c == "cpuacct"
                            v1_rel = rel
                            v1_ctrl = ctrls
                            break
                        end
                    end
                end
            end
            if v2_rel !== nothing && isdir("/sys/fs/cgroup")
                cur = v2_rel
                while true
                    cand = isempty(cur) ? "/sys/fs/cgroup/cpu.max" : "/sys/fs/cgroup/" * cur * "/cpu.max"
                    isfile(cand) && push!(p.cgroup_v2_paths, cand)
                    isempty(cur) && break
                    slash = findlast('/', cur)
                    cur = slash === nothing ? "" : cur[1:(slash - 1)]
                end
            end
            if isempty(p.cgroup_v2_paths) && v1_rel !== nothing
                for ctrl_dir in (v1_ctrl, "cpu", "cpu,cpuacct")
                    base = isempty(v1_rel) ? "/sys/fs/cgroup/" * ctrl_dir : "/sys/fs/cgroup/" * ctrl_dir * "/" * v1_rel
                    qf = base * "/cpu.cfs_quota_us"
                    pf = base * "/cpu.cfs_period_us"
                    if isfile(qf) && isfile(pf)
                        p.cgroup_v1_quota_path = qf
                        p.cgroup_v1_period_path = pf
                        break
                    end
                end
            end
        end
    catch
    end
    p.cgroup_resolved = true
    return nothing
end

function _refresh_linux_limits!(p::LinuxProcProber, now_ns::UInt64)
    p.cgroup_resolved || _discover_linux_cgroup_paths!(p)
    n_status = _read_file_into_buf!(p.buf, p.proc_self_status_path)
    p.cached_affinity_count = n_status > 0 ? _parse_cpuset_list_bytes(p.buf, n_status) : 0

    min_cg = 0
    nv2 = length(p.cgroup_v2_paths)
    @inbounds for i in 1:nv2
        n_v2 = _read_file_into_buf!(p.buf2, p.cgroup_v2_paths[i])
        if n_v2 > 0
            lim = _parse_cgroup_v2_cpu_max_bytes(p.buf2, n_v2)
            if lim > 0 && (min_cg == 0 || lim < min_cg)
                min_cg = lim
            end
        end
    end
    if min_cg == 0 && !isempty(p.cgroup_v1_quota_path)
        nq = _read_file_into_buf!(p.buf, p.cgroup_v1_quota_path)
        np = _read_file_into_buf!(p.buf2, p.cgroup_v1_period_path)
        if nq > 0 && np > 0
            min_cg = _parse_cgroup_v1_quota_bytes(p.buf, nq, p.buf2, np)
        end
    end
    p.cached_cgroup_limit = min_cg
    p.cached_total_ram == 0 && (p.cached_total_ram = Sys.total_memory())
    p.cached_free_ram = Sys.free_memory()
    p.last_limits_ns = now_ns
    return nothing
end

"""
    probe_unused_capacity!(prober::AbstractHardwareProber; kwargs...) -> OSCapacitySample

Sample live OS CPU utilization, cgroup/quota limits, and optional free RAM via `prober`
to estimate immediately available physical cores for [`arbitrate_execution_plan`](@ref).
"""
function probe_unused_capacity!(
    p::LinuxProcProber;
    physical_cores::Int = detect_physical_cores(),
    logical_threads::Int = max(1, Sys.CPU_THREADS),
    self_active_threads::Int = 1,
    refresh_limits::Bool = false,
    include_memory::Bool = false,
)::OSCapacitySample
    lock(p.lock)
    try
        now_ns = time_ns()
        refreshed_limits = false
        if !p.cgroup_resolved || refresh_limits || p.last_limits_ns == 0 ||
           (now_ns >= p.last_limits_ns && (now_ns - p.last_limits_ns) >= p.limits_refresh_ns)
            _refresh_linux_limits!(p, now_ns)
            refreshed_limits = true
        end

        n_stat = _read_file_into_buf!(p.buf2, p.proc_stat_path)
        ok_stat, cur_busy, cur_all = n_stat > 0 ? _parse_proc_stat_bytes(p.buf2, n_stat) : (false, UInt64(0), UInt64(0))
        n_self = _read_file_into_buf!(p.buf2, p.proc_self_stat_path)
        ok_self, cur_self = n_self > 0 ? _parse_proc_self_stat_bytes(p.buf2, n_self) : (false, UInt64(0))

        ext_load = 0.0
        if p.has_prev && ok_stat && ok_self
            delta_load = _compute_external_load_cores(
                p.prev_total_busy, p.prev_total_all, p.prev_self_jiff,
                cur_busy, cur_all, cur_self, logical_threads,
            )
            ext_load = delta_load < 0.0 ? p.last_sample.external_cpu_load_cores : delta_load
        else
            n_la = _read_file_into_buf!(p.buf2, p.proc_loadavg_path)
            ok_la, load1 = n_la > 0 ? _parse_proc_loadavg_bytes(p.buf2, n_la) : (false, 0.0)
            if ok_la
                raw_ext = max(0.0, load1 - Float64(max(0, self_active_threads)))
                ext_load = clamp(raw_ext, 0.0, Float64(max(1, logical_threads)))
            end
        end

        if ok_stat && ok_self
            p.prev_total_busy = cur_busy
            p.prev_total_all  = cur_all
            p.prev_self_jiff  = cur_self
            p.has_prev        = true
        end

        if include_memory && !refreshed_limits
            p.cached_total_ram == 0 && (p.cached_total_ram = Sys.total_memory())
            p.cached_free_ram = Sys.free_memory()
        end

        eff_phys = max(1, physical_cores)
        p.cached_affinity_count > 0 && (eff_phys = min(eff_phys, p.cached_affinity_count))
        p.cached_cgroup_limit > 0 && (eff_phys = min(eff_phys, p.cached_cgroup_limit))
        eff_phys = max(1, eff_phys)

        avail = clamp(eff_phys - floor(Int, ext_load + 0.5), 1, eff_phys)
        sample = OSCapacitySample(
            eff_phys,
            p.cached_cgroup_limit,
            p.cached_affinity_count,
            ext_load,
            avail,
            p.cached_free_ram,
            p.cached_total_ram,
            now_ns,
        )
        p.last_sample = sample
        return sample
    finally
        unlock(p.lock)
    end
end

@inline _parse_win32_filetime(lo::UInt32, hi::UInt32)::UInt64 =
    (UInt64(hi) << 32) | UInt64(lo)

@inline function _compute_windows_external_load_cores(
    prev_idle::UInt64,
    prev_kernel::UInt64,
    prev_user::UInt64,
    prev_self::UInt64,
    cur_idle::UInt64,
    cur_kernel::UInt64,
    cur_user::UInt64,
    cur_self::UInt64,
    n_logical::Int,
)::Float64
    d_idle   = cur_idle   >= prev_idle   ? (cur_idle - prev_idle)     : UInt64(0)
    d_kernel = cur_kernel >= prev_kernel ? (cur_kernel - prev_kernel) : UInt64(0)
    d_user   = cur_user   >= prev_user   ? (cur_user - prev_user)     : UInt64(0)
    d_all    = d_kernel + d_user
    d_all == 0 && return -1.0
    # Windows GetSystemTimes kernelTime already includes idleTime.
    d_kernel_busy = d_kernel >= d_idle ? (d_kernel - d_idle) : UInt64(0)
    d_busy   = d_kernel_busy + d_user
    d_self   = cur_self >= prev_self ? (cur_self - prev_self) : UInt64(0)
    ext_busy = d_busy > d_self ? Float64(d_busy - d_self) : 0.0
    n_log = Float64(max(1, n_logical))
    return clamp((ext_busy / Float64(d_all)) * n_log, 0.0, n_log)
end

"""
    WindowsHardwareProber <: AbstractHardwareProber

Zero-allocation (steady-state) Windows `kernel32` hardware capacity prober using
`GetSystemTimes`, `GetProcessTimes`, and `Sys.*_memory()`.
"""
mutable struct WindowsHardwareProber <: AbstractHardwareProber
    lock             :: ReentrantLock
    prev_idle        :: UInt64
    prev_kernel      :: UInt64
    prev_user        :: UInt64
    prev_self        :: UInt64
    has_prev         :: Bool
    cached_total_ram :: UInt64
    cached_free_ram  :: UInt64
    last_sample      :: OSCapacitySample
    ft_buf           :: Vector{UInt32}
end

function WindowsHardwareProber()
    init_sample = OSCapacitySample(1, 0, max(1, Sys.CPU_THREADS), 0.0, 1, UInt64(0), UInt64(0), UInt64(0))
    return WindowsHardwareProber(
        ReentrantLock(),
        UInt64(0), UInt64(0), UInt64(0), UInt64(0), false,
        UInt64(0), UInt64(0),
        init_sample,
        zeros(UInt32, 14), # [1..6]: sys idle/kernel/user; [7..14]: proc create/exit/kernel/user
    )
end

function probe_unused_capacity!(
    p::WindowsHardwareProber;
    physical_cores::Int = detect_physical_cores(),
    logical_threads::Int = max(1, Sys.CPU_THREADS),
    self_active_threads::Int = 1,
    refresh_limits::Bool = false,
    include_memory::Bool = false,
)::OSCapacitySample
    lock(p.lock)
    try
        now_ns = time_ns()
        eff_phys = max(1, physical_cores)
        n_log = max(1, logical_threads)
        ext_load = 0.0

        if Sys.iswindows()
            try
                ft_buf = p.ft_buf
                ok_sys = GC.@preserve ft_buf begin
                    ptr = pointer(ft_buf)
                    ccall((:GetSystemTimes, "kernel32"), Int32,
                          (Ptr{UInt32}, Ptr{UInt32}, Ptr{UInt32}),
                          ptr, ptr + 8, ptr + 16)
                end
                hproc = ccall((:GetCurrentProcess, "kernel32"), Ptr{Cvoid}, ())
                ok_proc = GC.@preserve ft_buf begin
                    ptr = pointer(ft_buf)
                    ccall((:GetProcessTimes, "kernel32"), Int32,
                          (Ptr{Cvoid}, Ptr{UInt32}, Ptr{UInt32}, Ptr{UInt32}, Ptr{UInt32}),
                          hproc, ptr + 24, ptr + 32, ptr + 40, ptr + 48)
                end
                if ok_sys != 0 && ok_proc != 0
                    @inbounds begin
                        cur_idle   = _parse_win32_filetime(p.ft_buf[1], p.ft_buf[2])
                        cur_kernel = _parse_win32_filetime(p.ft_buf[3], p.ft_buf[4])
                        cur_user   = _parse_win32_filetime(p.ft_buf[5], p.ft_buf[6])
                        cur_self   = _parse_win32_filetime(p.ft_buf[11], p.ft_buf[12]) +
                                     _parse_win32_filetime(p.ft_buf[13], p.ft_buf[14])
                    end
                    if p.has_prev
                        delta_load = _compute_windows_external_load_cores(
                            p.prev_idle, p.prev_kernel, p.prev_user, p.prev_self,
                            cur_idle, cur_kernel, cur_user, cur_self, n_log,
                        )
                        ext_load = delta_load < 0.0 ? p.last_sample.external_cpu_load_cores : delta_load
                    end
                    p.prev_idle   = cur_idle
                    p.prev_kernel = cur_kernel
                    p.prev_user   = cur_user
                    p.prev_self   = cur_self
                    p.has_prev    = true
                end
            catch
            end
        end

        if include_memory || refresh_limits || p.cached_total_ram == 0
            p.cached_total_ram = Sys.total_memory()
            p.cached_free_ram = Sys.free_memory()
        end

        avail = clamp(eff_phys - floor(Int, ext_load + 0.5), 1, eff_phys)
        sample = OSCapacitySample(
            eff_phys,
            0,
            n_log,
            ext_load,
            avail,
            p.cached_free_ram,
            p.cached_total_ram,
            now_ns,
        )
        p.last_sample = sample
        return sample
    finally
        unlock(p.lock)
    end
end

"""
    MacOSHardwareProber <: AbstractHardwareProber

Zero-allocation macOS hardware capacity prober using `getloadavg` and `Sys.*_memory()`.
"""
mutable struct MacOSHardwareProber <: AbstractHardwareProber
    lock             :: ReentrantLock
    cached_total_ram :: UInt64
    cached_free_ram  :: UInt64
    loadavg_buf      :: Vector{Float64}
end

function MacOSHardwareProber()
    return MacOSHardwareProber(ReentrantLock(), UInt64(0), UInt64(0), zeros(Float64, 3))
end

function probe_unused_capacity!(
    p::MacOSHardwareProber;
    physical_cores::Int = detect_physical_cores(),
    logical_threads::Int = max(1, Sys.CPU_THREADS),
    self_active_threads::Int = 1,
    refresh_limits::Bool = false,
    include_memory::Bool = false,
)::OSCapacitySample
    lock(p.lock)
    try
        eff_phys = max(1, physical_cores)
        n_log = max(1, logical_threads)
        ext_load = 0.0
        if Sys.isapple()
            try
                la_buf = p.loadavg_buf
                rc = GC.@preserve la_buf ccall(:getloadavg, Cint, (Ptr{Float64}, Cint), pointer(la_buf), Cint(3))
                if rc >= 1
                    load1 = @inbounds p.loadavg_buf[1]
                    ext_load = clamp(max(0.0, load1 - Float64(max(0, self_active_threads))), 0.0, Float64(n_log))
                end
            catch
            end
        end
        if include_memory || refresh_limits || p.cached_total_ram == 0
            p.cached_total_ram = Sys.total_memory()
            p.cached_free_ram = Sys.free_memory()
        end
        avail = clamp(eff_phys - floor(Int, ext_load + 0.5), 1, eff_phys)
        return OSCapacitySample(
            eff_phys,
            0,
            n_log,
            ext_load,
            avail,
            p.cached_free_ram,
            p.cached_total_ram,
            time_ns(),
        )
    finally
        unlock(p.lock)
    end
end

"""
    FallbackHardwareProber <: AbstractHardwareProber

Cross-platform zero-allocation fallback prober for non-Linux hosts.
"""
struct FallbackHardwareProber <: AbstractHardwareProber end

function probe_unused_capacity!(
    ::FallbackHardwareProber;
    physical_cores::Int = detect_physical_cores(),
    logical_threads::Int = max(1, Sys.CPU_THREADS),
    self_active_threads::Int = 1,
    refresh_limits::Bool = false,
    include_memory::Bool = false,
)::OSCapacitySample
    phys = max(1, physical_cores)
    return OSCapacitySample(
        phys,
        0,
        max(1, logical_threads),
        0.0,
        phys,
        include_memory ? Sys.free_memory() : UInt64(0),
        include_memory ? Sys.total_memory() : UInt64(0),
        time_ns(),
    )
end

"""
    MockHardwareProber <: AbstractHardwareProber

Deterministic hardware capacity prober for unit and integration tests.
"""
mutable struct MockHardwareProber <: AbstractHardwareProber
    effective_physical_cores :: Int
    cgroup_cpu_limit         :: Int
    affinity_cpu_count       :: Int
    external_cpu_load_cores  :: Float64
    free_ram_bytes           :: UInt64
    total_ram_bytes          :: UInt64
    samples                  :: Vector{OSCapacitySample}
    sample_idx               :: Int
end

function MockHardwareProber(;
    effective_physical_cores :: Int = 8,
    cgroup_cpu_limit         :: Int = 0,
    affinity_cpu_count       :: Int = 16,
    external_cpu_load_cores  :: Float64 = 0.0,
    free_ram_bytes           :: UInt64 = UInt64(12) * UInt64(1024^3),
    total_ram_bytes          :: UInt64 = UInt64(16) * UInt64(1024^3),
    samples                  :: Vector{OSCapacitySample} = OSCapacitySample[],
    sample_idx               :: Int = 0,
)
    return MockHardwareProber(
        max(1, effective_physical_cores),
        max(0, cgroup_cpu_limit),
        max(0, affinity_cpu_count),
        max(0.0, external_cpu_load_cores),
        free_ram_bytes,
        total_ram_bytes,
        samples,
        max(0, sample_idx),
    )
end

function probe_unused_capacity!(
    p::MockHardwareProber;
    physical_cores::Int = p.effective_physical_cores,
    logical_threads::Int = max(1, p.affinity_cpu_count),
    self_active_threads::Int = 1,
    refresh_limits::Bool = false,
    include_memory::Bool = false,
)::OSCapacitySample
    if !isempty(p.samples)
        p.sample_idx = min(p.sample_idx + 1, length(p.samples))
        return @inbounds p.samples[p.sample_idx]
    end
    eff = max(1, p.effective_physical_cores)
    p.affinity_cpu_count > 0 && (eff = min(eff, p.affinity_cpu_count))
    p.cgroup_cpu_limit > 0 && (eff = min(eff, p.cgroup_cpu_limit))
    eff = max(1, eff)
    ext = max(0.0, p.external_cpu_load_cores)
    avail = clamp(eff - floor(Int, ext + 0.5), 1, eff)
    return OSCapacitySample(
        eff,
        p.cgroup_cpu_limit,
        p.affinity_cpu_count,
        ext,
        avail,
        p.free_ram_bytes,
        p.total_ram_bytes,
        time_ns(),
    )
end

const _DEFAULT_LINUX_PROBER = Ref{Union{Nothing, LinuxProcProber}}(nothing)
const _DEFAULT_WINDOWS_PROBER = Ref{Union{Nothing, WindowsHardwareProber}}(nothing)
const _DEFAULT_MACOS_PROBER = Ref{Union{Nothing, MacOSHardwareProber}}(nothing)
const _DEFAULT_FALLBACK_PROBER = FallbackHardwareProber()

"""
    default_hardware_prober() -> AbstractHardwareProber

Return the cached OS hardware capacity prober (`LinuxProcProber` on Linux,
`WindowsHardwareProber` on Windows, `MacOSHardwareProber` on macOS,
`FallbackHardwareProber` elsewhere).
"""
function default_hardware_prober()::AbstractHardwareProber
    if Sys.islinux()
        lp = _DEFAULT_LINUX_PROBER[]
        if lp === nothing
            lp = LinuxProcProber()
            _DEFAULT_LINUX_PROBER[] = lp
        end
        return lp
    elseif Sys.iswindows()
        wp = _DEFAULT_WINDOWS_PROBER[]
        if wp === nothing
            wp = WindowsHardwareProber()
            _DEFAULT_WINDOWS_PROBER[] = wp
        end
        return wp
    elseif Sys.isapple()
        mp = _DEFAULT_MACOS_PROBER[]
        if mp === nothing
            mp = MacOSHardwareProber()
            _DEFAULT_MACOS_PROBER[] = mp
        end
        return mp
    end
    return _DEFAULT_FALLBACK_PROBER
end

"""
    probe_unused_cpu_cores(prober::AbstractHardwareProber = default_hardware_prober(); ...) -> Int

Probe unused available CPU cores while accounting for container quotas, CPU affinity,
and non-HERMES external CPU contention. Steady-state cost is `< 20 μs` with `0 B` heap
allocations.
"""
function probe_unused_cpu_cores(
    prober::AbstractHardwareProber = default_hardware_prober();
    physical_cores::Int = detect_physical_cores(),
    logical_threads::Int = max(1, Sys.CPU_THREADS),
    self_active_threads::Int = 1,
    refresh_limits::Bool = false,
)::Int
    # Union-split concrete probers so calling via the default abstract binding stays 0-alloc
    if prober isa LinuxProcProber
        return probe_unused_capacity!(
            prober;
            physical_cores = physical_cores,
            logical_threads = logical_threads,
            self_active_threads = self_active_threads,
            refresh_limits = refresh_limits,
        ).available_cpu_cores
    elseif prober isa WindowsHardwareProber
        return probe_unused_capacity!(
            prober;
            physical_cores = physical_cores,
            logical_threads = logical_threads,
            self_active_threads = self_active_threads,
            refresh_limits = refresh_limits,
        ).available_cpu_cores
    elseif prober isa MacOSHardwareProber
        return probe_unused_capacity!(
            prober;
            physical_cores = physical_cores,
            logical_threads = logical_threads,
            self_active_threads = self_active_threads,
            refresh_limits = refresh_limits,
        ).available_cpu_cores
    elseif prober isa FallbackHardwareProber
        return probe_unused_capacity!(
            prober;
            physical_cores = physical_cores,
            logical_threads = logical_threads,
            self_active_threads = self_active_threads,
            refresh_limits = refresh_limits,
        ).available_cpu_cores
    elseif prober isa MockHardwareProber
        return probe_unused_capacity!(
            prober;
            physical_cores = physical_cores,
            logical_threads = logical_threads,
            self_active_threads = self_active_threads,
            refresh_limits = refresh_limits,
        ).available_cpu_cores
    end
    return probe_unused_capacity!(
        prober;
        physical_cores = physical_cores,
        logical_threads = logical_threads,
        self_active_threads = self_active_threads,
        refresh_limits = refresh_limits,
    ).available_cpu_cores
end

"""
    update_hardware_profile(hw::HardwareProfile; ..., capacity_sample=nothing) -> HardwareProfile

Return an updated `HardwareProfile` while losslessly preserving all calibrated CPU/cache/
roofline/GPU fields from `hw`.
"""
function update_hardware_profile(
    hw::HardwareProfile;
    capacity_sample         :: Union{Nothing, OSCapacitySample} = nothing,
    cpu_logical_threads     :: Int = hw.cpu_logical_threads,
    cpu_physical_cores      :: Int = hw.cpu_physical_cores,
    julia_threads           :: Int = hw.julia_threads,
    total_ram_bytes         :: UInt64 = capacity_sample !== nothing && capacity_sample.total_ram_bytes > 0 ? capacity_sample.total_ram_bytes : hw.total_ram_bytes,
    free_ram_bytes          :: UInt64 = capacity_sample !== nothing && capacity_sample.free_ram_bytes > 0 ? capacity_sample.free_ram_bytes : hw.free_ram_bytes,
    has_cuda                :: Bool = hw.has_cuda,
    gpu_name                :: String = hw.gpu_name,
    gpu_sm_count            :: Int = hw.gpu_sm_count,
    gpu_total_vram          :: UInt64 = hw.gpu_total_vram,
    gpu_free_vram           :: UInt64 = hw.gpu_free_vram,
    is_interactive_viz      :: Bool = hw.is_interactive_viz,
    cpu_fast_cores          :: Int = hw.cpu_fast_cores,
    l1d_cache_bytes         :: Int = hw.l1d_cache_bytes,
    l2_cache_bytes          :: Int = hw.l2_cache_bytes,
    l3_cache_bytes          :: Int = hw.l3_cache_bytes,
    cpu_thread_wake_us      :: Float64 = hw.cpu_thread_wake_us,
    cpu_mem_bw_gbps         :: Float64 = hw.cpu_mem_bw_gbps,
    gpu_launch_us           :: Float64 = hw.gpu_launch_us,
    gpu_mem_bw_gbps         :: Float64 = hw.gpu_mem_bw_gbps,
    pcie_bw_gbps            :: Float64 = hw.pcie_bw_gbps,
    cgroup_cpu_limit        :: Int = capacity_sample !== nothing ? capacity_sample.cgroup_cpu_limit : hw.cgroup_cpu_limit,
    external_cpu_load_cores :: Float64 = capacity_sample !== nothing ? capacity_sample.external_cpu_load_cores : hw.external_cpu_load_cores,
    available_cpu_cores     :: Int = capacity_sample !== nothing ? capacity_sample.available_cpu_cores : hw.available_cpu_cores,
)::HardwareProfile
    phys = max(1, cpu_physical_cores)
    cg_limit = max(0, cgroup_cpu_limit)
    eff_phys = cg_limit > 0 ? max(1, min(phys, cg_limit)) : phys
    ext_load = max(0.0, external_cpu_load_cores)
    avail = available_cpu_cores > 0 ?
        clamp(available_cpu_cores, 1, eff_phys) :
        clamp(eff_phys - floor(Int, ext_load + 0.5), 1, eff_phys)
    return HardwareProfile(
        max(1, cpu_logical_threads),
        phys,
        max(1, julia_threads),
        total_ram_bytes,
        free_ram_bytes,
        has_cuda,
        gpu_name,
        max(0, gpu_sm_count),
        gpu_total_vram,
        gpu_free_vram,
        is_interactive_viz,
        clamp(cpu_fast_cores, 1, phys),
        max(16 * 1024, l1d_cache_bytes),
        max(128 * 1024, l2_cache_bytes),
        max(1024 * 1024, l3_cache_bytes),
        max(0.1, cpu_thread_wake_us),
        max(1.0, cpu_mem_bw_gbps),
        max(0.0, gpu_launch_us),
        max(0.0, gpu_mem_bw_gbps),
        max(0.0, pcie_bw_gbps),
        avail,
        ext_load,
        cg_limit,
    )
end

"""
    probe_hardware(;
        is_interactive_viz::Bool = false,
        cuda_probe_fn::Union{Nothing, Function} = nothing,
        prober::AbstractHardwareProber = default_hardware_prober(),
    ) -> HardwareProfile

Probe the host CPU, unused OS capacity, RAM, and optional CUDA GPU device properties.
If `cuda_probe_fn` is provided, it should return a NamedTuple
`(has_cuda, gpu_name, gpu_sm_count, gpu_total_vram, gpu_free_vram)`.
"""
function probe_hardware(;
    is_interactive_viz::Bool = false,
    cuda_probe_fn::Union{Nothing, Function} = nothing,
    prober::AbstractHardwareProber = default_hardware_prober(),
)::HardwareProfile
    logical  = max(1, Sys.CPU_THREADS)
    physical = detect_physical_cores()
    jthreads = max(1, Threads.nthreads())
    cap      = probe_unused_capacity!(prober; physical_cores = physical, logical_threads = logical, include_memory = true)
    tot_ram  = cap.total_ram_bytes > 0 ? cap.total_ram_bytes : Sys.total_memory()
    free_ram = cap.free_ram_bytes > 0 ? cap.free_ram_bytes : Sys.free_memory()

    has_cuda   = false
    gpu_name   = "none"
    sm_count   = 0
    tot_vram   = UInt64(0)
    free_vram  = UInt64(0)

    if cuda_probe_fn !== nothing
        try
            g = cuda_probe_fn()
            has_cuda  = Bool(g.has_cuda)
            gpu_name  = String(g.gpu_name)
            sm_count  = Int(g.gpu_sm_count)
            tot_vram  = UInt64(g.gpu_total_vram)
            free_vram = UInt64(g.gpu_free_vram)
        catch
        end
    end

    l1d, l2, l3 = detect_cpu_cache_hierarchy()
    wake_us, cpu_bw = calibrate_cpu_roofline()
    gpu_bw = has_cuda ? max(120.0, Float64(max(16, sm_count)) * 7.5) : 0.0

    return HardwareProfile(
        logical,
        physical,
        jthreads,
        tot_ram,
        free_ram,
        has_cuda,
        gpu_name,
        sm_count,
        tot_vram,
        free_vram,
        is_interactive_viz,
        physical,
        l1d,
        l2,
        l3,
        wake_us,
        cpu_bw,
        has_cuda ? 8.5 : 0.0,
        gpu_bw,
        has_cuda ? 11.5 : 0.0,
        cap.available_cpu_cores,
        cap.external_cpu_load_cores,
        cap.cgroup_cpu_limit,
    )
end

const CAP_ZONE_HOOKS              = UInt16(1 << 0)
const CAP_HYBRID_ABM_SYNC         = UInt16(1 << 1)
const CAP_FAILURES                = UInt16(1 << 2)
const CAP_FORK_JOIN               = UInt16(1 << 3)
const CAP_NON_FIFO                = UInt16(1 << 4)
const CAP_DYNAMIC_ROUTING         = UInt16(1 << 5)
const CAP_CUSTOM_PROCESS          = UInt16(1 << 6)
const CAP_INDEXING_CONVEYOR       = UInt16(1 << 7)
const CAP_UNSUPPORTED_ARRIVAL     = UInt16(1 << 8)
const CAP_ERS_RUNTIME_UNAVAILABLE = UInt16(1 << 9)

"""
    EngineCapabilities

Declarative capability flags describing which simulation features a DES execution
backend (`:serial`, `:pdes`, `:ers`) supports safely.
"""
struct EngineCapabilities
    supports_zone_hooks      :: Bool
    supports_hybrid_abm_sync :: Bool
    supports_control_network :: Bool
    supports_failures        :: Bool
    supports_fork_join       :: Bool
    supports_non_fifo        :: Bool
    supports_dynamic_routing :: Bool
    supports_midrun_resize   :: Bool
end

"""
    engine_capabilities(backend::Symbol) -> EngineCapabilities

Return the declarative feature-support contract for DES `backend` (`:serial`, `:pdes`, `:ers`).
"""
@inline function engine_capabilities(backend::Symbol)::EngineCapabilities
    if backend === :serial
        return EngineCapabilities(true, true, true, true, true, true, true, true)
    elseif backend === :pdes
        return EngineCapabilities(false, true, true, true, true, true, true, true)
    elseif backend === :ers
        return EngineCapabilities(false, false, true, false, false, false, false, false)
    end
    return EngineCapabilities(false, false, false, false, false, false, false, false)
end

"""
    WorkloadProfile

Extracted computational complexity, capability requirements, and memory footprint metrics of
a compiled simulation model across all active paradigms (DES, ABM, Fluid, Stats, and Outer Replications).
"""
struct WorkloadProfile
    n_des_zones                  :: Int
    n_submodels                  :: Int
    min_cross_promise_s          :: Float64
    est_des_events_per_s         :: Float64
    has_des_hooks                :: Bool
    n_abm_agents                 :: Int
    has_orca                     :: Bool
    n_nav_cells                  :: Int
    n_fluid_2d_cells             :: Int
    n_sph_particles              :: Int
    n_replications               :: Int
    n_fluid_3d_voxels            :: Int
    n_fluid_sensors              :: Int
    fluid_has_obstacles          :: Bool
    fluid_cfl_substeps           :: Float64
    abm_dt                       :: Float64
    fluid_bytes_per_float        :: Int
    fluid_obstacle_face_count    :: Int
    est_des_entities             :: Int
    has_hybrid_abm_sync          :: Bool
    has_control_network          :: Bool
    has_unsupported_ers_features :: Bool
    ers_unsupported_mask         :: UInt16
    n_amr_voxels                 :: Int
end

# 11-argument positional constructor for backward compatibility
function WorkloadProfile(
    n_des_zones         :: Int,
    n_submodels         :: Int,
    min_cross_promise_s :: Float64,
    est_des_events_per_s:: Float64,
    has_des_hooks       :: Bool,
    n_abm_agents        :: Int,
    has_orca            :: Bool,
    n_nav_cells         :: Int,
    n_fluid_2d_cells    :: Int,
    n_sph_particles     :: Int,
    n_replications      :: Int,
)
    return WorkloadProfile(
        max(0, n_des_zones),
        max(1, n_submodels),
        min_cross_promise_s,
        max(0.0, est_des_events_per_s),
        has_des_hooks,
        max(0, n_abm_agents),
        has_orca,
        max(0, n_nav_cells),
        max(0, n_fluid_2d_cells),
        max(0, n_sph_particles),
        max(1, n_replications),
        0,
        0,
        false,
        3.0,
        0.05,
        4,
        0,
        0,
        false,
        false,
        false,
        UInt16(0),
        0,
    )
end

# 16-argument positional constructor for backward compatibility
function WorkloadProfile(
    n_des_zones         :: Int,
    n_submodels         :: Int,
    min_cross_promise_s :: Float64,
    est_des_events_per_s:: Float64,
    has_des_hooks       :: Bool,
    n_abm_agents        :: Int,
    has_orca            :: Bool,
    n_nav_cells         :: Int,
    n_fluid_2d_cells    :: Int,
    n_sph_particles     :: Int,
    n_replications      :: Int,
    n_fluid_3d_voxels   :: Int,
    n_fluid_sensors     :: Int,
    fluid_has_obstacles :: Bool,
    fluid_cfl_substeps  :: Float64,
    abm_dt              :: Float64,
)
    return WorkloadProfile(
        max(0, n_des_zones),
        max(1, n_submodels),
        min_cross_promise_s,
        max(0.0, est_des_events_per_s),
        has_des_hooks,
        max(0, n_abm_agents),
        has_orca,
        max(0, n_nav_cells),
        max(0, n_fluid_2d_cells),
        max(0, n_sph_particles),
        max(1, n_replications),
        max(0, n_fluid_3d_voxels),
        max(0, n_fluid_sensors),
        fluid_has_obstacles,
        max(1.0, fluid_cfl_substeps),
        max(1e-4, abm_dt),
        4,
        0,
        0,
        false,
        false,
        false,
        UInt16(0),
        0,
    )
end

# 19-argument positional constructor for backward compatibility (Phase 3A callers)
function WorkloadProfile(
    n_des_zones               :: Int,
    n_submodels               :: Int,
    min_cross_promise_s       :: Float64,
    est_des_events_per_s      :: Float64,
    has_des_hooks             :: Bool,
    n_abm_agents              :: Int,
    has_orca                  :: Bool,
    n_nav_cells               :: Int,
    n_fluid_2d_cells          :: Int,
    n_sph_particles           :: Int,
    n_replications            :: Int,
    n_fluid_3d_voxels         :: Int,
    n_fluid_sensors           :: Int,
    fluid_has_obstacles       :: Bool,
    fluid_cfl_substeps        :: Float64,
    abm_dt                    :: Float64,
    fluid_bytes_per_float     :: Int,
    fluid_obstacle_face_count :: Int,
    est_des_entities          :: Int,
)
    return WorkloadProfile(
        max(0, n_des_zones),
        max(1, n_submodels),
        min_cross_promise_s,
        max(0.0, est_des_events_per_s),
        has_des_hooks,
        max(0, n_abm_agents),
        has_orca,
        max(0, n_nav_cells),
        max(0, n_fluid_2d_cells),
        max(0, n_sph_particles),
        max(1, n_replications),
        max(0, n_fluid_3d_voxels),
        max(0, n_fluid_sensors),
        fluid_has_obstacles,
        max(1.0, fluid_cfl_substeps),
        max(1e-4, abm_dt),
        fluid_bytes_per_float >= 8 ? 8 : 4,
        max(0, fluid_obstacle_face_count),
        max(0, est_des_entities),
        false,
        false,
        false,
        UInt16(0),
        0,
    )
end

# 23-argument positional constructor for backward compatibility (Phase 3B callers)
function WorkloadProfile(
    n_des_zones                  :: Int,
    n_submodels                  :: Int,
    min_cross_promise_s          :: Float64,
    est_des_events_per_s         :: Float64,
    has_des_hooks                :: Bool,
    n_abm_agents                 :: Int,
    has_orca                     :: Bool,
    n_nav_cells                  :: Int,
    n_fluid_2d_cells             :: Int,
    n_sph_particles              :: Int,
    n_replications               :: Int,
    n_fluid_3d_voxels            :: Int,
    n_fluid_sensors              :: Int,
    fluid_has_obstacles          :: Bool,
    fluid_cfl_substeps           :: Float64,
    abm_dt                       :: Float64,
    fluid_bytes_per_float        :: Int,
    fluid_obstacle_face_count    :: Int,
    est_des_entities             :: Int,
    has_hybrid_abm_sync          :: Bool,
    has_control_network          :: Bool,
    has_unsupported_ers_features :: Bool,
    ers_unsupported_mask         :: UInt16,
)
    return WorkloadProfile(
        max(0, n_des_zones),
        max(1, n_submodels),
        min_cross_promise_s,
        max(0.0, est_des_events_per_s),
        has_des_hooks,
        max(0, n_abm_agents),
        has_orca,
        max(0, n_nav_cells),
        max(0, n_fluid_2d_cells),
        max(0, n_sph_particles),
        max(1, n_replications),
        max(0, n_fluid_3d_voxels),
        max(0, n_fluid_sensors),
        fluid_has_obstacles,
        max(1.0, fluid_cfl_substeps),
        max(1e-4, abm_dt),
        fluid_bytes_per_float >= 8 ? 8 : 4,
        max(0, fluid_obstacle_face_count),
        max(0, est_des_entities),
        has_hybrid_abm_sync,
        has_control_network,
        has_unsupported_ers_features || (ers_unsupported_mask != UInt16(0)),
        ers_unsupported_mask,
        0,
    )
end

function WorkloadProfile(;
    n_des_zones                  :: Int = 0,
    n_submodels                  :: Int = 1,
    min_cross_promise_s          :: Float64 = 0.0,
    est_des_events_per_s         :: Float64 = 0.0,
    has_des_hooks                :: Bool = false,
    n_abm_agents                 :: Int = 0,
    has_orca                     :: Bool = false,
    n_nav_cells                  :: Int = 0,
    n_fluid_2d_cells             :: Int = 0,
    n_sph_particles              :: Int = 0,
    n_replications               :: Int = 1,
    n_fluid_3d_voxels            :: Int = 0,
    n_fluid_sensors              :: Int = 0,
    fluid_has_obstacles          :: Bool = false,
    fluid_cfl_substeps           :: Float64 = 3.0,
    abm_dt                       :: Float64 = 0.05,
    fluid_bytes_per_float        :: Int = 4,
    fluid_obstacle_face_count    :: Int = 0,
    est_des_entities             :: Int = 0,
    has_hybrid_abm_sync          :: Bool = false,
    has_control_network          :: Bool = false,
    has_unsupported_ers_features :: Bool = false,
    ers_unsupported_mask         :: UInt16 = UInt16(0),
    n_amr_voxels                 :: Int = 0,
)
    return WorkloadProfile(
        max(0, n_des_zones),
        max(1, n_submodels),
        min_cross_promise_s,
        max(0.0, est_des_events_per_s),
        has_des_hooks,
        max(0, n_abm_agents),
        has_orca,
        max(0, n_nav_cells),
        max(0, n_fluid_2d_cells),
        max(0, n_sph_particles),
        max(1, n_replications),
        max(0, n_fluid_3d_voxels),
        max(0, n_fluid_sensors),
        fluid_has_obstacles,
        max(1.0, fluid_cfl_substeps),
        max(1e-4, abm_dt),
        fluid_bytes_per_float >= 8 ? 8 : 4,
        max(0, fluid_obstacle_face_count),
        max(0, est_des_entities),
        has_hybrid_abm_sync,
        has_control_network,
        has_unsupported_ers_features || (ers_unsupported_mask != UInt16(0)),
        ers_unsupported_mask,
        max(0, n_amr_voxels),
    )
end

"""
    update_workload_profile(wl::WorkloadProfile; ...) -> WorkloadProfile

Return an updated `WorkloadProfile` while preserving every unchanged complexity,
capability, and memory-footprint field from `wl`.
"""
function update_workload_profile(
    wl::WorkloadProfile;
    n_des_zones                  :: Int = wl.n_des_zones,
    n_submodels                  :: Int = wl.n_submodels,
    min_cross_promise_s          :: Float64 = wl.min_cross_promise_s,
    est_des_events_per_s         :: Float64 = wl.est_des_events_per_s,
    has_des_hooks                :: Bool = wl.has_des_hooks,
    n_abm_agents                 :: Int = wl.n_abm_agents,
    has_orca                     :: Bool = wl.has_orca,
    n_nav_cells                  :: Int = wl.n_nav_cells,
    n_fluid_2d_cells             :: Int = wl.n_fluid_2d_cells,
    n_sph_particles              :: Int = wl.n_sph_particles,
    n_replications               :: Int = wl.n_replications,
    n_fluid_3d_voxels            :: Int = wl.n_fluid_3d_voxels,
    n_fluid_sensors              :: Int = wl.n_fluid_sensors,
    fluid_has_obstacles          :: Bool = wl.fluid_has_obstacles,
    fluid_cfl_substeps           :: Float64 = wl.fluid_cfl_substeps,
    abm_dt                       :: Float64 = wl.abm_dt,
    fluid_bytes_per_float        :: Int = wl.fluid_bytes_per_float,
    fluid_obstacle_face_count    :: Int = wl.fluid_obstacle_face_count,
    est_des_entities             :: Int = wl.est_des_entities,
    has_hybrid_abm_sync          :: Bool = wl.has_hybrid_abm_sync,
    has_control_network          :: Bool = wl.has_control_network,
    has_unsupported_ers_features :: Bool = wl.has_unsupported_ers_features,
    ers_unsupported_mask         :: UInt16 = wl.ers_unsupported_mask,
    n_amr_voxels                 :: Int = wl.n_amr_voxels,
)::WorkloadProfile
    return WorkloadProfile(
        max(0, n_des_zones),
        max(1, n_submodels),
        min_cross_promise_s,
        max(0.0, est_des_events_per_s),
        has_des_hooks,
        max(0, n_abm_agents),
        has_orca,
        max(0, n_nav_cells),
        max(0, n_fluid_2d_cells),
        max(0, n_sph_particles),
        max(1, n_replications),
        max(0, n_fluid_3d_voxels),
        max(0, n_fluid_sensors),
        fluid_has_obstacles,
        max(1.0, fluid_cfl_substeps),
        max(1e-4, abm_dt),
        fluid_bytes_per_float >= 8 ? 8 : 4,
        max(0, fluid_obstacle_face_count),
        max(0, est_des_entities),
        has_hybrid_abm_sync,
        has_control_network,
        has_unsupported_ers_features || (ers_unsupported_mask != UInt16(0)),
        ers_unsupported_mask,
        max(0, n_amr_voxels),
    )
end

"""
    backend_supports_workload(backend::Symbol, wl::WorkloadProfile) -> Bool

Zero-allocation capability predicate checking whether DES `backend` safely supports every
model feature flagged in `wl`.
"""
@inline function backend_supports_workload(backend::Symbol, wl::WorkloadProfile)::Bool
    caps = engine_capabilities(backend)
    backend in (:serial, :pdes, :ers) || return false
    (!caps.supports_zone_hooks && wl.has_des_hooks) && return false
    (!caps.supports_hybrid_abm_sync && wl.has_hybrid_abm_sync) && return false
    (!caps.supports_control_network && wl.has_control_network) && return false
    if backend === :ers
        (wl.has_unsupported_ers_features || wl.ers_unsupported_mask != UInt16(0)) && return false
    end
    return true
end

"""
    unsupported_capabilities(backend::Symbol, wl::WorkloadProfile) -> Vector{String}

Return human-readable descriptions of all model features in `wl` not supported by DES `backend`.
"""
function unsupported_capabilities(backend::Symbol, wl::WorkloadProfile)::Vector{String}
    caps = engine_capabilities(backend)
    reasons = String[]
    if !caps.supports_zone_hooks && wl.has_des_hooks
        push!(reasons, "ZoneHooks closures")
    end
    if !caps.supports_hybrid_abm_sync && wl.has_hybrid_abm_sync
        push!(reasons, "HybridSyncBuffers (ABM-DES portals)")
    end
    if !caps.supports_control_network && wl.has_control_network
        push!(reasons, "ControlNetwork interlocks")
    end
    if backend === :ers
        m = wl.ers_unsupported_mask
        (m & CAP_FAILURES) != 0 && push!(reasons, "machine failures")
        (m & CAP_FORK_JOIN) != 0 && push!(reasons, "fork-join")
        (m & CAP_NON_FIFO) != 0 && push!(reasons, "non-FIFO queue discipline")
        (m & CAP_DYNAMIC_ROUTING) != 0 && push!(reasons, "dynamic/shortest-queue/round-robin routing")
        (m & CAP_CUSTOM_PROCESS) != 0 && push!(reasons, "custom process/intake mode")
        (m & CAP_INDEXING_CONVEYOR) != 0 && push!(reasons, "indexing conveyor mode")
        (m & CAP_UNSUPPORTED_ARRIVAL) != 0 && push!(reasons, "unsupported arrival process")
        (m & CAP_ERS_RUNTIME_UNAVAILABLE) != 0 && push!(reasons, "ERS native runtime unavailable")
        if isempty(reasons) && wl.has_unsupported_ers_features
            push!(reasons, "unsupported ERS feature combination")
        end
    elseif !(backend in (:serial, :pdes, :ers))
        push!(reasons, "unknown DES backend :$backend")
    end
    return reasons
end

@inline function estimate_fluid_memory_bytes(wl::WorkloadProfile)::UInt64
    ft_bytes = UInt64(wl.fluid_bytes_per_float >= 8 ? 8 : 4)
    total_3d = wl.n_fluid_3d_voxels + wl.n_amr_voxels
    if total_3d > 0
        voxel_bytes = UInt64(total_3d) * UInt64(45) * ft_bytes
        woodbury_bytes = wl.fluid_obstacle_face_count > 0 ?
            UInt64(wl.fluid_obstacle_face_count) * UInt64(wl.fluid_obstacle_face_count) * ft_bytes :
            UInt64(0)
        sph_bytes = UInt64(wl.n_sph_particles) * UInt64(32) * ft_bytes
        return voxel_bytes + woodbury_bytes + sph_bytes + UInt64(64 * 1024^2)
    elseif wl.n_fluid_2d_cells > 0 || wl.n_sph_particles > 0
        return UInt64(wl.n_fluid_2d_cells) * UInt64(16) * ft_bytes +
               UInt64(wl.n_sph_particles) * UInt64(32) * ft_bytes +
               UInt64(64 * 1024^2)
    end
    return UInt64(0)
end

@inline function estimate_abm_memory_bytes(wl::WorkloadProfile)::UInt64
    wl.n_abm_agents <= 0 && return UInt64(0)
    return UInt64(wl.n_abm_agents) * UInt64(256) +
           UInt64(wl.n_nav_cells) * UInt64(32) +
           UInt64(64 * 1024^2)
end

@inline function estimate_des_ram_bytes(wl::WorkloadProfile)::UInt64
    (wl.n_des_zones <= 0 && wl.est_des_entities <= 0) && return UInt64(0)
    n_ent = wl.est_des_entities > 0 ?
        wl.est_des_entities :
        max(wl.n_des_zones * 64, round(Int, min(wl.est_des_events_per_s * 2.0, 5_000_000.0)))
    return UInt64(n_ent) * UInt64(128) + UInt64(wl.n_des_zones) * UInt64(4096)
end

@inline function estimate_host_ram_bytes(wl::WorkloadProfile; n_workers::Int = 1)::UInt64
    per_run = estimate_des_ram_bytes(wl) + estimate_fluid_memory_bytes(wl) + estimate_abm_memory_bytes(wl)
    return per_run * UInt64(max(1, n_workers))
end

"""
    estimate_fluid_step_cost_us(hw::HardwareProfile, wl::WorkloadProfile, backend::Symbol, n_threads::Int = 1) -> Float64

Machine-independent Roofline cost estimate (in microseconds per coupled step) for a 3D fluid domain.
Models memory-bandwidth saturation across DRAM channels, compute scaling across P-cores (`cpu_fast_cores`),
thread-count-dependent barrier wake overhead, L2/L3 residency, precision (`Float32` vs. `Float64`),
local AMR patch voxels (`n_amr_voxels`), and GPU kernel launch + PCIe coupling overhead.
"""
function estimate_fluid_step_cost_us(
    hw::HardwareProfile,
    wl::WorkloadProfile,
    backend::Symbol,
    n_threads::Int = 1,
)::Float64
    total_3d = wl.n_fluid_3d_voxels + wl.n_amr_voxels
    voxels = total_3d > 0 ? total_3d : wl.n_fluid_2d_cells
    voxels <= 0 && return 0.0
    substeps = max(1.0, wl.fluid_cfl_substeps)
    precision_scale = wl.fluid_bytes_per_float >= 8 ? 2.0 : 1.0
    working_set_bytes = Float64(voxels) * 180.0 * precision_scale
    # ~2,400 bytes/voxel (Float32) moved across 2-stage Heun conserved transport, NASA EOS, Woodbury FFT Poisson, and FVM radiation
    bytes_per_substep = (Float64(voxels) * 2400.0 + Float64(voxels) * log2(max(2.0, Float64(voxels))) * 32.0) * precision_scale
    if backend === :cuda
        !hw.has_cuda && return Inf
        # 24 kernel launches per substep + device memory traffic + small sensor/agent PCIe sync
        launch_cost_us = 24.0 * hw.gpu_launch_us * substeps
        mem_cost_us    = (bytes_per_substep * substeps) / (max(50.0, hw.gpu_mem_bw_gbps) * 1e3)
        pcie_sync_us   = 35.0 + (Float64(wl.n_abm_agents) * 64.0) / (max(4.0, hw.pcie_bw_gbps) * 1e3)
        return launch_cost_us + mem_cost_us + pcie_sync_us
    else
        T = backend === :cpu_serial ? 1 : max(1, n_threads)
        t_f = Float64(T)
        fast_cores = Float64(max(1, hw.cpu_fast_cores))
        bw_sat = min(fast_cores, 6.0)
        # Effective bandwidth saturates across DRAM channels while compute work (EOS/radiation/FFT) scales up to fast_cores
        cache_boost = (working_set_bytes <= 1.2 * Float64(hw.l3_cache_bytes) && !wl.fluid_has_obstacles && wl.n_fluid_sensors == 0) ? 2.4 : 1.0
        eff_bw_gbps  = hw.cpu_mem_bw_gbps * cache_boost * (min(t_f, bw_sat) / bw_sat)
        comp_bw_gbps = hw.cpu_mem_bw_gbps * cache_boost * (min(t_f, fast_cores) / bw_sat)
        wake_cost_us = (T > 1 ? (14.0 + 4.0 * (t_f - 1.0)) * hw.cpu_thread_wake_us * substeps : 0.0)
        mem_cost_us  = (0.75 * bytes_per_substep * substeps) / (max(4.0, eff_bw_gbps) * 1e3)
        comp_cost_us = (0.25 * bytes_per_substep * substeps) / (max(4.0, comp_bw_gbps) * 1e3)
        return wake_cost_us + mem_cost_us + comp_cost_us
    end
end

"""
    select_optimal_cpu_fluid_threads(hw::HardwareProfile, wl::WorkloadProfile, max_threads::Int) -> Int

Select the CPU thread count `T*` minimizing `estimate_fluid_step_cost_us` for 3D fluid domains
(including local AMR refinement voxels) within `[1, min(max_threads, cpu_fast_cores, total_3d_voxels ÷ 4096)]`,
enforcing a minimum `4,096` voxels/thread floor so small domains (`28×28×22`) do not oversubscribe barriers.
"""
function select_optimal_cpu_fluid_threads(
    hw::HardwareProfile,
    wl::WorkloadProfile,
    max_threads::Int,
)::Int
    t_lim = max(1, max_threads)
    total_3d = wl.n_fluid_3d_voxels + wl.n_amr_voxels
    total_3d <= 0 && return t_lim
    voxel_cap = max(1, total_3d ÷ 4_096)
    t_cap = min(t_lim, max(1, hw.cpu_fast_cores), voxel_cap)
    t_cap <= 1 && return 1
    best_t = 1
    best_cost = estimate_fluid_step_cost_us(hw, wl, :cpu_serial, 1)
    for t in 2:t_cap
        c = estimate_fluid_step_cost_us(hw, wl, :cpu_threads, t)
        if c < best_cost
            best_cost = c
            best_t = t
        end
    end
    return best_t
end

"""
    ExecutionOverrides

Explicit user or environment-variable overrides for individual subsystem backends and
resource caps. Any field left as `:auto` (or `0` for `max_cpu_threads`) is decided
automatically by `arbitrate_execution_plan`.
"""
struct ExecutionOverrides
    des_backend      :: Symbol
    abm_backend      :: Symbol
    fluid_backend    :: Symbol
    stats_backend    :: Symbol
    replication_mode :: Symbol
    max_cpu_threads  :: Int
    allow_gpu        :: Bool
end

function ExecutionOverrides(;
    des_backend      :: Symbol = :auto,
    abm_backend      :: Symbol = :auto,
    fluid_backend    :: Symbol = :auto,
    stats_backend    :: Symbol = :auto,
    replication_mode :: Symbol = :auto,
    max_cpu_threads  :: Int = 0,
    allow_gpu        :: Bool = true,
)
    return ExecutionOverrides(
        des_backend,
        abm_backend,
        fluid_backend,
        stats_backend,
        replication_mode,
        max(0, max_cpu_threads),
        allow_gpu,
    )
end

"""
    ExecutionPlan

Joint hardware resource assignment across Replications, DES, ABM, Fluid, and Stats,
including thread counts, estimated VRAM usage, and human-readable rationale per solver.
"""
struct ExecutionPlan
    replication_mode      :: Symbol
    replication_workers   :: Int
    des_backend           :: Symbol
    des_threads           :: Int
    des_min_window_events :: Int
    abm_backend           :: Symbol
    abm_threads           :: Int
    fluid_backend         :: Symbol
    fluid_threads         :: Int
    stats_backend         :: Symbol
    estimated_vram_bytes  :: UInt64
    rationale             :: Dict{Symbol, String}
end

@inline function _normalize_backend_override(sym::Symbol, allowed::Tuple)::Symbol
    sym in allowed && return sym
    if sym === :gpu
        return :cuda in allowed ? :cuda : (:gpu_ak in allowed ? :gpu_ak : :auto)
    elseif sym === :cpu
        return :cpu_threads in allowed ? :cpu_threads : (:cpu_serial in allowed ? :cpu_serial : (:serial in allowed ? :serial : :auto))
    end
    return :auto
end

"""
    apply_core_hysteresis(
        prev_cores::Int,
        new_cores::Int,
        min_cores::Int,
        max_cores::Int;
        threshold::Int = 2,
    ) -> Int

Dampen minor thread-count oscillations by keeping `prev_cores` (clamped to hard `[min_cores, max_cores]`
bounds) whenever `abs(new_cores - prev_cores) < threshold`.
"""
@inline function apply_core_hysteresis(
    prev_cores::Int,
    new_cores::Int,
    min_cores::Int,
    max_cores::Int;
    threshold::Int = 2,
)::Int
    hi = max(min_cores, max_cores)
    clamped_new = clamp(new_cores, min_cores, hi)
    (prev_cores <= 0 || threshold <= 1) && return clamped_new
    clamped_prev = clamp(prev_cores, min_cores, hi)
    abs(clamped_new - clamped_prev) < threshold && return clamped_prev
    return clamped_new
end

@inline function _select_native_simdes_plan(
    wl::WorkloadProfile,
    t_des_cap::Int,
    hard_des_cap::Int,
    valid_promise::Bool,
    est_win_events::Float64,
    optimal_pdes_workers::Int,
    replication_mode::Symbol,
    t_inner_max::Int,
    use_hyst::Bool,
    prev_plan::Union{Nothing, ExecutionPlan},
    hysteresis_cores::Int,
)
    if wl.n_des_zones == 0
        return (:serial, 1, max(24, 16 * optimal_pdes_workers), "No DES zones in scene")
    elseif replication_mode === :cpu_outer_parallel && t_inner_max == 1
        return (:serial, 1, max(24, 16 * optimal_pdes_workers), "Outer replication parallelism active; inner DES set to :serial (1 thread/rep)")
    elseif !backend_supports_workload(:pdes, wl)
        return (:serial, 1, max(24, 16 * optimal_pdes_workers), "ZoneHooks active; using native SimDES :serial (1 thread) for global hook state safety")
    elseif wl.n_submodels < 2 || !valid_promise
        return (:serial, 1, max(24, 16 * optimal_pdes_workers), "K=$(wl.n_submodels) SubModel after zero-promise contraction; :serial FlatBinaryMinHeap is optimal")
    elseif optimal_pdes_workers < 2
        return (:serial, 1, max(24, 16 * optimal_pdes_workers), "Low window event density (est. $(round(est_win_events, digits=1)) ev/win, $(wl.n_des_zones) zones); :serial avoids thread barrier overhead")
    else
        t_pdes = optimal_pdes_workers
        if use_hyst && prev_plan !== nothing && prev_plan.des_backend === :pdes && min(wl.n_submodels, hard_des_cap) >= 2 && t_pdes >= 2
            t_pdes = apply_core_hysteresis(prev_plan.des_threads, t_pdes, 2, min(wl.n_submodels, hard_des_cap); threshold = hysteresis_cores)
        end
        win = max(24, 16 * t_pdes)
        rat = "Auto-selected :pdes ($t_pdes threads across K=$(wl.n_submodels) SubModels, tau_min=$(round(wl.min_cross_promise_s, digits=3))s, est. $(round(est_win_events, digits=1)) ev/win)"
        return (:pdes, t_pdes, win, rat)
    end
end

"""
    arbitrate_execution_plan(
        hw::HardwareProfile,
        wl::WorkloadProfile,
        overrides::ExecutionOverrides = ExecutionOverrides();
        prev_plan::Union{Nothing, ExecutionPlan} = nothing,
        hysteresis_cores::Int = 2,
    ) -> ExecutionPlan

Compute the optimal, contention-free execution plan across all active simulation paradigms:
1. **Viewport, Container & External Load Headroom:** Bounds CPU threads by `available_cpu_cores`,
   `cgroup_cpu_limit`, and `cpu_physical_cores`, reserving `1.5 GiB` VRAM (`256 MiB` headless)
   and `1` physical core when interactive 3D visualization is active (`hw.is_interactive_viz`).
   Applies core-count hysteresis (`>= hysteresis_cores`) when `prev_plan !== nothing`.
2. **Rule 1 — Outer Replication Dominance & RAM Guardrail:** Assigns CPU cores to outer
   replications (`:cpu_outer_parallel`) bounded by `estimate_host_ram_bytes`, forcing inner
   CPU solvers to `1` thread when outer workers saturate CPU cores.
3. **Rule 2 — GPU Allocation Priority (`Fluid > ABM > Stats`) & Precision/Woodbury Sizing:**
   Computes precision-aware (`Float32` vs. `Float64`) and Woodbury capacitance (`M^2 * sizeof(FT)`)
   VRAM footprints via `estimate_fluid_memory_bytes` / `estimate_abm_memory_bytes`.
4. **Rule 3 — DES `:serial` vs. `:pdes` & Thread Scaling:** Computes expected events per safe
   window `N_win = Lambda_est * tau_min` and scales PDES workers accordingly.
"""
function arbitrate_execution_plan(
    hw::HardwareProfile,
    wl::WorkloadProfile,
    overrides::ExecutionOverrides = ExecutionOverrides();
    prev_plan::Union{Nothing, ExecutionPlan} = nothing,
    hysteresis_cores::Int = 2,
)::ExecutionPlan
    rationale = Dict{Symbol, String}()
    use_hyst = (prev_plan !== nothing && overrides.max_cpu_threads == 0 && hysteresis_cores > 1)

    # ── 0. Compute CPU Thread Budget (Unused OS Capacity + Hard Limits) & RAM/VRAM Headroom ──
    hard_phys = hw.cgroup_cpu_limit > 0 ?
        max(1, min(max(1, hw.cpu_physical_cores), hw.cgroup_cpu_limit)) :
        max(1, hw.cpu_physical_cores)
    eff_avail = clamp(hw.available_cpu_cores, 1, hard_phys)

    viz_thread_reserve = (hw.is_interactive_viz && eff_avail >= 4 && hw.julia_threads >= 4) ? 1 : 0
    hard_viz_reserve = (hw.is_interactive_viz && hard_phys >= 4 && hw.julia_threads >= 4) ? 1 : 0
    hard_sim_cap = max(1, min(hw.julia_threads, hard_phys) - hard_viz_reserve)

    t_sim_max = if overrides.max_cpu_threads > 0
        max(1, min(hw.julia_threads, overrides.max_cpu_threads))
    else
        max(1, min(hw.julia_threads, eff_avail) - viz_thread_reserve)
    end

    ram_headroom = hw.is_interactive_viz ? UInt64(1024) * UInt64(1024^2) : UInt64(256) * UInt64(1024^2)
    ram_avail = hw.free_ram_bytes > ram_headroom ? (hw.free_ram_bytes - ram_headroom) : UInt64(0)
    vram_headroom = hw.is_interactive_viz ? UInt64(1536) * UInt64(1024^2) : UInt64(256) * UInt64(1024^2)
    gpu_usable = hw.has_cuda && overrides.allow_gpu
    vram_avail = (gpu_usable && hw.gpu_free_vram > vram_headroom) ? (hw.gpu_free_vram - vram_headroom) : UInt64(0)
    vram_used  = UInt64(0)

    # ── 1. Rule 1: Outer Replication Arbitration (+ Host RAM Guardrail) ────────
    rep_override = _normalize_backend_override(overrides.replication_mode, (:auto, :serial, :cpu_outer_parallel))
    replication_mode = :serial
    replication_workers = 1
    if rep_override === :serial
        replication_mode = :serial
        replication_workers = 1
        rationale[:replication] = "User override :serial (1 worker)"
    elseif rep_override === :cpu_outer_parallel
        replication_mode = :cpu_outer_parallel
        replication_workers = max(1, min(wl.n_replications, t_sim_max))
        rationale[:replication] = "User override :cpu_outer_parallel ($replication_workers workers)"
    elseif wl.n_replications > 1 && t_sim_max >= 2
        replication_mode = :cpu_outer_parallel
        replication_workers = min(wl.n_replications, t_sim_max)
        rationale[:replication] = "Outer replication parallelism across $replication_workers CPU threads for $(wl.n_replications) replications (zero inner barrier overhead)"
    else
        replication_mode = :serial
        replication_workers = 1
        rationale[:replication] = "Single run (1 outer worker)"
    end

    per_rep_ram = estimate_host_ram_bytes(wl; n_workers = 1)
    ram_worker_cap = if replication_mode === :cpu_outer_parallel && hw.free_ram_bytes > 0 && per_rep_ram > 0
        ram_avail > 0 ? max(1, Int(ram_avail ÷ per_rep_ram)) : 1
    else
        typemax(Int)
    end
    if replication_mode === :cpu_outer_parallel && replication_workers > ram_worker_cap
        if ram_worker_cap <= 1 && rep_override === :auto
            replication_mode = :serial
            replication_workers = 1
            rationale[:replication] = "Host RAM headroom insufficient for parallel replications (per_rep=$(per_rep_ram ÷ 1024^2) MiB); serial outer execution"
        else
            replication_workers = min(replication_workers, ram_worker_cap)
            rationale[:replication] = "Outer replication capped at $replication_workers workers by host RAM guardrail (per_rep=$(per_rep_ram ÷ 1024^2) MiB)"
        end
    end
    if use_hyst && replication_mode === :cpu_outer_parallel && prev_plan.replication_mode === :cpu_outer_parallel && replication_workers >= 2
        rep_hi = min(wl.n_replications, hard_sim_cap, ram_worker_cap)
        if rep_hi >= 2
            replication_workers = apply_core_hysteresis(prev_plan.replication_workers, replication_workers, 2, rep_hi; threshold = hysteresis_cores)
        end
    end

    # Inner per-run CPU thread budget (1 when outer replication pool saturates CPU cores)
    t_inner_max = if replication_mode === :cpu_outer_parallel && wl.n_replications >= max(2, t_sim_max ÷ 2)
        1
    elseif replication_mode === :cpu_outer_parallel
        max(1, t_sim_max ÷ replication_workers)
    else
        t_sim_max
    end
    hard_inner_cap = if replication_mode === :cpu_outer_parallel && wl.n_replications >= max(2, hard_sim_cap ÷ 2)
        1
    elseif replication_mode === :cpu_outer_parallel
        max(1, hard_sim_cap ÷ replication_workers)
    else
        hard_sim_cap
    end

    # ── 2. Rule 2a: Fluid Backend Arbitration (GPU Priority + 3D Roofline + Precision/Woodbury VRAM) ──
    fluid_override = _normalize_backend_override(overrides.fluid_backend, (:auto, :cpu_serial, :cpu_threads, :cuda))
    total_3d_voxels = wl.n_fluid_3d_voxels + wl.n_amr_voxels
    has_fluid_work = (total_3d_voxels > 0 || wl.n_fluid_2d_cells > 0 || wl.n_sph_particles > 0)
    fluid_vram_est = estimate_fluid_memory_bytes(wl)
    t_fluid_opt = total_3d_voxels > 0 ? select_optimal_cpu_fluid_threads(hw, wl, t_inner_max) : max(1, t_inner_max)

    fluid_backend = :cpu_serial
    fluid_threads = 1
    if fluid_override === :cuda
        if gpu_usable
            fluid_backend = :cuda
            fluid_threads = 1
            vram_used += fluid_vram_est
            vram_avail = vram_avail > fluid_vram_est ? (vram_avail - fluid_vram_est) : UInt64(0)
            rationale[:fluid] = "User override :cuda on $(hw.gpu_name)"
        else
            fluid_backend = t_fluid_opt >= 2 ? :cpu_threads : :cpu_serial
            fluid_threads = t_fluid_opt
            rationale[:fluid] = "Requested :cuda unavailable/disabled; fallback to $fluid_backend ($fluid_threads threads)"
        end
    elseif fluid_override in (:cpu_serial, :cpu_threads)
        fluid_backend = fluid_override
        fluid_threads = if fluid_override === :cpu_serial
            1
        elseif overrides.max_cpu_threads > 0
            total_3d_voxels > 0 ? max(1, min(t_inner_max, max(1, total_3d_voxels ÷ 4_096))) : max(1, t_inner_max)
        else
            max(1, t_fluid_opt)
        end
        rationale[:fluid] = "User override $fluid_backend ($fluid_threads threads)"
    elseif !has_fluid_work
        fluid_backend = :cpu_serial
        fluid_threads = 1
        rationale[:fluid] = "No active fluid domain (idle)"
    elseif total_3d_voxels > 0
        # 3D Low-Mach Fire/Fluid Roofline Arbitration:
        # Compare optimal Roofline-selected CPU thread count vs GPU launch + bandwidth cost
        cpu_cost_us = estimate_fluid_step_cost_us(hw, wl, t_fluid_opt >= 2 ? :cpu_threads : :cpu_serial, t_fluid_opt)
        gpu_cost_us = estimate_fluid_step_cost_us(hw, wl, :cuda, 1)
        gpu_3d_eligible = total_3d_voxels >= 20_000 ||
            (total_3d_voxels >= 16_000 && (wl.fluid_has_obstacles || wl.n_fluid_sensors > 0))
        if gpu_3d_eligible && gpu_usable && vram_avail >= fluid_vram_est && gpu_cost_us < cpu_cost_us
            fluid_backend = :cuda
            fluid_threads = 1
            vram_used += fluid_vram_est
            vram_avail -= fluid_vram_est
            rationale[:fluid] = "GPU priority #1 (3D Roofline): voxels=$(wl.n_fluid_3d_voxels) (amr=$(wl.n_amr_voxels), $(round(gpu_cost_us, digits=0))us GPU < $(round(cpu_cost_us, digits=0))us CPU) on $(hw.gpu_name)"
        elseif total_3d_voxels >= 512 && t_fluid_opt >= 2
            fluid_backend = :cpu_threads
            fluid_threads = t_fluid_opt
            rationale[:fluid] = "Multi-threaded CPU 3D stencil/FFT (optimal $fluid_threads threads; voxels=$(wl.n_fluid_3d_voxels), amr=$(wl.n_amr_voxels), cpu_fast_cores=$(hw.cpu_fast_cores))"
        else
            fluid_backend = :cpu_serial
            fluid_threads = 1
            rationale[:fluid] = "Small/serial 3D fluid domain (voxels=$(wl.n_fluid_3d_voxels), amr=$(wl.n_amr_voxels)); 1 thread avoids barrier overhead"
        end
    elseif (wl.n_fluid_2d_cells >= 4_096 || wl.n_sph_particles >= 2_000) && gpu_usable && vram_avail >= fluid_vram_est
        fluid_backend = :cuda
        fluid_threads = 1
        vram_used += fluid_vram_est
        vram_avail -= fluid_vram_est
        rationale[:fluid] = "GPU priority #1: 2D cells=$(wl.n_fluid_2d_cells), SPH=$(wl.n_sph_particles) exceeds GPU crossover on $(hw.gpu_name)"
    elseif (wl.n_fluid_2d_cells >= 512 || wl.n_sph_particles >= 256) && t_inner_max >= 2
        fluid_backend = :cpu_threads
        fluid_threads = t_inner_max
        rationale[:fluid] = "Multi-threaded CPU stencil/SPH ($fluid_threads threads; grid/VRAM below GPU threshold)"
    else
        fluid_backend = :cpu_serial
        fluid_threads = 1
        rationale[:fluid] = "Small fluid domain (2D cells=$(wl.n_fluid_2d_cells), SPH=$(wl.n_sph_particles)); serial CPU avoids launch overhead"
    end
    if use_hyst && fluid_backend === :cpu_threads && prev_plan.fluid_backend === :cpu_threads && hard_inner_cap >= 2
        fluid_hi = total_3d_voxels > 0 ?
            min(hard_inner_cap, max(1, hw.cpu_fast_cores), max(1, total_3d_voxels ÷ 4_096)) :
            hard_inner_cap
        if fluid_hi >= 2
            fluid_threads = apply_core_hysteresis(prev_plan.fluid_threads, fluid_threads, 2, fluid_hi; threshold = hysteresis_cores)
        end
    end

    # ── 3. Rule 2b: ABM Backend Arbitration (Second GPU Priority + Co-Location)
    abm_override = _normalize_backend_override(overrides.abm_backend, (:auto, :cpu_serial, :cpu_threads, :cuda))
    has_abm_work = (wl.n_abm_agents > 0)
    abm_vram_est = estimate_abm_memory_bytes(wl)
    # Co-location rule: lower GPU threshold from 2,500 -> 1,000 when Fluid is already on CUDA
    abm_gpu_thresh = (fluid_backend === :cuda) ? 1_000 : 2_500

    abm_backend = :cpu_serial
    abm_threads = 1
    if abm_override === :cuda
        if gpu_usable
            abm_backend = :cuda
            abm_threads = 1
            vram_used += abm_vram_est
            vram_avail = vram_avail > abm_vram_est ? (vram_avail - abm_vram_est) : UInt64(0)
            rationale[:abm] = "User override :cuda on $(hw.gpu_name)"
        else
            abm_backend = t_inner_max >= 2 ? :cpu_threads : :cpu_serial
            abm_threads = t_inner_max
            rationale[:abm] = "Requested :cuda unavailable/disabled; fallback to $abm_backend ($abm_threads threads)"
        end
    elseif abm_override in (:cpu_serial, :cpu_threads)
        abm_backend = abm_override
        abm_threads = abm_override === :cpu_threads ? max(1, t_inner_max) : 1
        rationale[:abm] = "User override $abm_backend ($abm_threads threads)"
    elseif !has_abm_work
        abm_backend = :cpu_serial
        abm_threads = 1
        rationale[:abm] = "No active ABM crowd agents (idle)"
    elseif wl.n_abm_agents >= abm_gpu_thresh && gpu_usable && vram_avail >= abm_vram_est
        abm_backend = :cuda
        abm_threads = 1
        vram_used += abm_vram_est
        vram_avail -= abm_vram_est
        coloc_note = (fluid_backend === :cuda) ? " (co-located with GPU Fluid)" : ""
        rationale[:abm] = "N_agents=$(wl.n_abm_agents) >= $abm_gpu_thresh threshold$coloc_note on $(hw.gpu_name)"
    elseif wl.n_abm_agents >= 250 && t_inner_max >= 2
        abm_backend = :cpu_threads
        abm_threads = t_inner_max
        if wl.n_abm_agents >= abm_gpu_thresh && gpu_usable && vram_avail < abm_vram_est
            rationale[:abm] = "VRAM headroom insufficient for GPU ABM; fallback to :cpu_threads ($abm_threads threads)"
        else
            rationale[:abm] = "Medium crowd (N_agents=$(wl.n_abm_agents) in 250..$(abm_gpu_thresh-1)); :cpu_threads ($abm_threads threads)"
        end
    else
        abm_backend = :cpu_serial
        abm_threads = 1
        rationale[:abm] = "Small crowd (N_agents=$(wl.n_abm_agents) < 250); :cpu_serial avoids thread/kernel launch overhead"
    end
    if use_hyst && abm_backend === :cpu_threads && prev_plan.abm_backend === :cpu_threads && hard_inner_cap >= 2
        abm_threads = apply_core_hysteresis(prev_plan.abm_threads, abm_threads, 2, hard_inner_cap; threshold = hysteresis_cores)
    end

    # ── 4. Rule 2c: Stats Backend Arbitration ─────────────────────────────────
    stats_override = _normalize_backend_override(overrides.stats_backend, (:auto, :cpu_streaming, :cpu_threads, :gpu_ak))
    stats_backend = if stats_override !== :auto
        stats_override
    else
        :cpu_streaming
    end
    rationale[:stats] = stats_override !== :auto ?
        "User override $stats_backend" :
        "Inline O(1) Welford streaming accumulators (:cpu_streaming)"

    # ── 5. Rule 3: Capability-Safe DES Arbitration (`:serial` / `:pdes` / `:ers`) ──
    # Julia `:pdes`, crowd, and fluid solvers execute sequentially within each coupled step
    # sharing the same Julia thread pool (no halving needed); `:ers` owns a separate C++ worker
    # pool and therefore coordinates core headroom (`ers_workers + fluid_threads <= available_cpu_cores`).
    des_override = _normalize_backend_override(overrides.des_backend, (:auto, :serial, :pdes, :ers))
    t_des_cap = t_inner_max
    hard_des_cap = hard_inner_cap

    valid_promise = isfinite(wl.min_cross_promise_s) && wl.min_cross_promise_s > 0.0
    est_win_events = valid_promise ? (wl.est_des_events_per_s * wl.min_cross_promise_s) : 0.0
    # Each PDES worker thread needs ~24 expected events per window (or >= 8 zones per worker) to amortize barrier overhead
    density_workers = max(
        Int(floor(est_win_events / 24.0)),
        wl.n_des_zones >= 24 ? (wl.n_des_zones ÷ 6) : 1,
    )
    optimal_pdes_workers = clamp(min(wl.n_submodels, t_des_cap, max(1, density_workers)), 1, max(1, t_des_cap))

    des_backend = :serial
    des_threads = 1
    des_min_win = max(24, 16 * optimal_pdes_workers)

    if des_override === :serial
        des_backend = :serial
        des_threads = 1
        rationale[:des] = "User override :serial (1 thread, FlatBinaryMinHeap)"
    elseif des_override === :pdes
        if !backend_supports_workload(:pdes, wl)
            reasons = unsupported_capabilities(:pdes, wl)
            des_backend = :serial
            des_threads = 1
            msg = "Requested DES backend :pdes is unavailable for this model ($(join(reasons, ", ")) require global world state); running native SimDES :serial (1 thread) instead."
            rationale[:des] = msg
            rationale[:des_warning] = msg
        else
            des_backend = :pdes
            des_threads = max(1, min(wl.n_submodels, t_inner_max))
            if use_hyst && prev_plan.des_backend === :pdes && min(wl.n_submodels, hard_inner_cap) >= 2 && des_threads >= 2
                des_threads = apply_core_hysteresis(prev_plan.des_threads, des_threads, 2, min(wl.n_submodels, hard_inner_cap); threshold = hysteresis_cores)
            end
            des_min_win = max(24, 16 * des_threads)
            rationale[:des] = "User override :pdes ($des_threads threads across K=$(wl.n_submodels) SubModels)"
        end
    elseif des_override === :ers
        if !backend_supports_workload(:ers, wl)
            reasons = unsupported_capabilities(:ers, wl)
            des_backend, des_threads, des_min_win, _ = _select_native_simdes_plan(
                wl, t_des_cap, hard_des_cap, valid_promise, est_win_events,
                optimal_pdes_workers, replication_mode, t_inner_max, use_hyst,
                prev_plan, hysteresis_cores,
            )
            msg = "Requested DES backend :ers is unavailable for this model's feature combination ($(join(reasons, ", "))); automatically running native SimDES :$(des_backend) ($(des_threads) $(des_threads == 1 ? "thread" : "threads")) instead."
            rationale[:des] = msg
            rationale[:des_warning] = msg
        else
            # Coordinate ERS's separate C++ thread pool against active CPU Fluid threads
            active_cpu_fluid = (has_fluid_work && fluid_backend !== :cuda) ? fluid_threads : 0
            cpu_budget = overrides.max_cpu_threads > 0 ? t_inner_max : min(eff_avail, t_inner_max)
            if active_cpu_fluid > 1 && (cpu_budget - active_cpu_fluid) < 1
                fluid_threads = max(1, cpu_budget - 1)
                fluid_backend = fluid_threads == 1 ? :cpu_serial : :cpu_threads
                active_cpu_fluid = fluid_threads
                rationale[:fluid] *= " (reduced to $fluid_threads threads to leave headroom for ERS separate pool)"
            end
            ers_headroom = max(1, cpu_budget - active_cpu_fluid)
            des_backend = :ers
            des_threads = max(1, min(wl.n_submodels, ers_headroom))
            des_min_win = 0
            coarsen_note = des_threads < 3 ? "; headroom < 3 coarsens ERS partition to K=1" : ""
            rationale[:des] = "User override :ers ($des_threads workers across K=$(wl.n_submodels) ERS SubModels, cpu_headroom=$ers_headroom$coarsen_note)"
        end
    else
        des_backend, des_threads, des_min_win, rationale[:des] = _select_native_simdes_plan(
            wl, t_des_cap, hard_des_cap, valid_promise, est_win_events,
            optimal_pdes_workers, replication_mode, t_inner_max, use_hyst,
            prev_plan, hysteresis_cores,
        )
    end

    return ExecutionPlan(
        replication_mode,
        replication_workers,
        des_backend,
        des_threads,
        des_min_win,
        abm_backend,
        abm_threads,
        fluid_backend,
        fluid_threads,
        stats_backend,
        vram_used,
        rationale,
    )
end

"""
    execution_plan_to_dict(plan::ExecutionPlan, hw::HardwareProfile, wl::WorkloadProfile) -> Dict{String, Any}

Serialize an `ExecutionPlan`, `HardwareProfile`, and `WorkloadProfile` into a JSON/MsgPack-ready
dictionary for telemetry and UI inspection.
"""
function execution_plan_to_dict(
    plan::ExecutionPlan,
    hw::HardwareProfile,
    wl::WorkloadProfile,
)::Dict{String, Any}
    return Dict{String, Any}(
        "replication_mode"      => String(plan.replication_mode),
        "replication_workers"   => plan.replication_workers,
        "des_backend"           => String(plan.des_backend),
        "des_threads"           => plan.des_threads,
        "des_min_window_events" => plan.des_min_window_events,
        "abm_backend"           => String(plan.abm_backend),
        "abm_threads"           => plan.abm_threads,
        "fluid_backend"         => String(plan.fluid_backend),
        "fluid_threads"         => plan.fluid_threads,
        "stats_backend"         => String(plan.stats_backend),
        "estimated_vram_bytes"  => Int64(plan.estimated_vram_bytes),
        "estimated_ram_bytes"   => Int64(estimate_host_ram_bytes(wl; n_workers = plan.replication_workers)),
        "rationale"             => Dict{String, String}(String(k) => v for (k, v) in plan.rationale),
        "hardware" => Dict{String, Any}(
            "cpu_logical_threads"     => hw.cpu_logical_threads,
            "cpu_physical_cores"      => hw.cpu_physical_cores,
            "available_cpu_cores"     => hw.available_cpu_cores,
            "external_cpu_load_cores" => hw.external_cpu_load_cores,
            "cgroup_cpu_limit"        => hw.cgroup_cpu_limit,
            "cpu_fast_cores"          => hw.cpu_fast_cores,
            "l3_cache_bytes"          => hw.l3_cache_bytes,
            "cpu_mem_bw_gbps"         => hw.cpu_mem_bw_gbps,
            "julia_threads"           => hw.julia_threads,
            "total_ram_bytes"         => Int64(hw.total_ram_bytes),
            "free_ram_bytes"          => Int64(hw.free_ram_bytes),
            "has_cuda"                => hw.has_cuda,
            "gpu_name"                => hw.gpu_name,
            "gpu_sm_count"            => hw.gpu_sm_count,
            "gpu_total_vram"          => Int64(hw.gpu_total_vram),
            "gpu_free_vram"           => Int64(hw.gpu_free_vram),
            "is_interactive_viz"      => hw.is_interactive_viz,
        ),
        "workload" => Dict{String, Any}(
            "n_des_zones"                  => wl.n_des_zones,
            "n_submodels"                  => wl.n_submodels,
            "min_cross_promise_s"          => wl.min_cross_promise_s,
            "est_des_events_per_s"         => wl.est_des_events_per_s,
            "has_des_hooks"                => wl.has_des_hooks,
            "n_abm_agents"                 => wl.n_abm_agents,
            "has_orca"                     => wl.has_orca,
            "n_nav_cells"                  => wl.n_nav_cells,
            "n_fluid_2d_cells"             => wl.n_fluid_2d_cells,
            "n_fluid_3d_voxels"            => wl.n_fluid_3d_voxels,
            "n_amr_voxels"                 => wl.n_amr_voxels,
            "n_sph_particles"              => wl.n_sph_particles,
            "n_replications"               => wl.n_replications,
            "fluid_bytes_per_float"        => wl.fluid_bytes_per_float,
            "fluid_obstacle_face_count"    => wl.fluid_obstacle_face_count,
            "est_des_entities"             => wl.est_des_entities,
            "has_hybrid_abm_sync"          => wl.has_hybrid_abm_sync,
            "has_control_network"          => wl.has_control_network,
            "has_unsupported_ers_features" => wl.has_unsupported_ers_features,
        ),
    )
end
