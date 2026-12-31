# Changelog

All notable changes to `SimCore.jl` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [v0.4.3] - 2026-12-30

### Fixed
- **Julia 1.10–1.12 `Threads.Atomic` Compatibility (`clock.jl`, `world.jl`):** Added version-guarded helpers (`_atomic_load_flag` and `_atomic_inc_unshared!`) so `SimClock` throttling and unshared serial `SimWorld` entity ID generation work cleanly across Julia 1.10, 1.11, 1.12, and 1.13+ without raising `ConcurrencyViolationError`.

## [v0.4.2] - 2026-12-30

### Changed
- **Hot-Path Runtime & Memory Optimizations (`stats.jl`, `world.jl`, `time_key.jl`, `clock.jl`):**
  - Made per-departure circular sample buffers (`recent_service_samples` / `recent_wait_samples`) opt-in via `SimStats(; recent_sample_limit = 0)` (eliminating multi-megabyte allocation churn and cache thrashing in headless simulations while preserving live histogram telemetry when enabled).
  - Added specialized `record_simple_residency!` for standard working/starved stations (bit-exact with full 8-state `record_residency!`) and `@inline` annotations on hot statistics/agent mutators.
  - Eliminated redundant overflow checks in `to_picoseconds`, avoided locked atomic overhead on unshared serial `SimWorld` entity ID generation, and added an inline fast path to `throttle!` for unpaused `Inf`-speed clocks.

## [v0.4.1] - 2026-12-30

### Added
- **Four New Standalone Examples (`examples/05..08`):** Added self-verifying scripts covering repeating shift calendars & SEMI E10 7-state residency (`05_shifts_and_7state_residency.jl`), PLC control networks (`06_control_network_interlocks.jl`), CSV `SimTable` & `Tables.jl` interop (`07_simtable_and_tables_interop.jl`), and `batch_means_ci` / `replicate_parallel` / `HardwarePlanner` arbitration (`08_replications_and_hardware_planner.jl`), plus an automated CI `examples` verification suite (`test/test_examples.jl`).
- **Live Executable Documentation & Kernel Comparison (`docs/`, `README.md`):** Reorganized the Documenter manual with a 5-minute Quickstart, a "Why `SimCore.jl`?" kernel comparison, a "How Do I…?" method-to-example lookup table, an Examples Gallery, and strict live `@example` execution across all guides (`checkdocs = :exports`, zero suppressed warnings).

### Fixed
- **100% Export Docstring Coverage:** Documented all previously undocumented exported symbols across `SimCore.jl` (`237` exports, `0` missing) and aligned `docs/src/api.md`.

## [v0.4.0] - 2026-12-23

### Added
- **7-State Station Residency & Bottleneck Accounting (`stats.jl`, `world.jl`, `events.jl`):** Added mutually exclusive `StationState` & `InterruptionPolicy` enums, `ZoneStateResidency` (attached to `SimStats.residency`, tracking `working_time`, `setup_time`, `starved_time`, `blocked_time`, `waiting_resource_time`, `failed_time`, `off_shift_time`, `paused_time`, active streak / bottleneck windows, `max_queue_len`, `scrapped_count`), `state_percentages`, `scheduled_utilization`, and `calendar_utilization`.
- **Shift Calendars & Lock-Free Setup Events:** Extended `ShiftWindow` and `ShiftSchedule` with `capacity_scale`, `kind`, `label`, `start_offset_s`, `interruption_policy`, `exceptions`, and zero-allocation `evaluate_shift_at`. Added `SetupComplete` (`EV_SETUP_COMPLETE = 12`) and reserved lock-free `PackedEvent` tags (`13..15`) plus pre-interned event symbols `11..16`.
- **Port-Indexed Multi-Infeed Arrivals (`events.jl`):** Added `port_idx::UInt16` to `EntityArrival`, packed into `PackedEvent.reserved` (`1-based` port index, default `1`, preserving the `48`-byte zero-allocation layout).
- **Windows & macOS Live `HardwarePlanner` Probers:** Added `WindowsHardwareProber` and `MacOSHardwareProber` (using zero-allocation OS queries where supported) alongside `LinuxProcProber`, plus live `Sys.iswindows()` / `Sys.isapple()` prober verification coverage in the hardware prober test suite.
- **Policy-Aware Execution Arbitration:** Added `allow_gpu` and `max_cpu_threads` cap controls to `arbitrate_execution_plan` so SKU/license policies constrain solver hardware selection cleanly.
- **Material-Handling Events (`events.jl`, `time_key.jl`):** Added `TransporterArriveEvent` (`EV_TRANSPORTER_ARRIVE=13`), `ResourceGrantedEvent` (`EV_RESOURCE_GRANTED=14`), and `RackReadyEvent` (`EV_RACK_READY=15`) using the reserved `PackedEvent` tags while keeping the 48-byte `isbitstype` zero-allocation layout.

## [v0.3.0]

### Breaking Changes
- **Public API namespace cleanup (`public`):** Moved domain-specific types/helpers (`CrowdAgent`, `FluidParticle`, `CrowdObstacle`, `add_crowd_agent!`, `remove_crowd_agent!`, `add_fluid_particle!`, `add_obstacle!`, `get_crowd_agent`, `update_crowd_agent!`, `FluidSyncConfig`, `validate_fluid_sync_config`, `FluidSyncBuffers`, `reset_fluid_sync_buffers!`, `VerificationInvariantRecord`, `VerificationMilestoneRecord`), colliding geometry verbs (`width`, `height`, `center`), low-level `EV_*` enum tags, `OP_*` hook opcodes, and `CAP_*` / fluid hardware estimator helpers from `export` to non-exported `public` bindings (on Julia ≥ 1.11). They remain accessible via `SimCore.<symbol>` or explicit `using SimCore: <symbol>`.
- **`SimTable` concrete column types:** `SimTable.data` now stores `Dict{Symbol, AbstractVector}` backed by concrete typed vectors (`Vector{Float64}`, `Vector{Int64}`, `Vector{Bool}`, `Vector{String}`) where uniform/declared, automatically promoting (`Int64 -> Float64`) or widening (`Vector{Any}`) on mixed writes; `get_col` now returns `::AbstractVector`.
- **`SimWorld` domain store decoupling:** Moved `crowd_agents`, `fluid_particles`, and `obstacles` out of eager `SimWorld` fields into a lazily allocated `_LegacyDomainStore <: AbstractWorldExtension` (preserving `world.crowd_agents` property access seamlessly with zero overhead for pure DES simulations).

### Added
- **Modular `SimWorld` extensions:** Exported `AbstractWorldExtension`, `set_extension!`, `get_extension`, `get_extension!`, `has_extension`, and `delete_extension!`.
- **Per-world `EventContext` isolation:** Added and exported `EventContext` and `consume_cancelled!`, scoping event ID generation, cancellation tracking, and external-event arenas onto each `SimWorld.event_ctx` (plus `next_event_id!(w)`, `cancel!(w, id)`, `is_cancelled(w, id)`).
- **`Tables.jl` conformance on `SimTable`:** Implemented `Tables.istable`, `Tables.columnaccess`, `Tables.columns`, `Tables.getcolumn`, `Tables.columnnames`, and `Tables.schema`, plus constructor `SimTable(id, tbl)` for any `Tables.jl` source.
- **Ecosystem verb alignment:** `SimCore.fit!` now extends `StatsAPI.fit!`; added non-colliding exported aliases `collector_value` (`value`) and `welch_update!` (`update!`).

### Fixed
- **Unlimited External Event Storage (`events.jl`):** Replaced the fixed `131,072`-slot `_EXT_EVENT_RING` wrap-around buffer with a thread-safe, dynamically growable generational slot arena (`_ExtEventArena`) encoding `(gen << 32) | slot` into `PackedEvent.secondary_id`. Eliminates silent slot overwrites in long/large custom-event simulations and detects use-after-free reads with an explicit `ErrorException`.
- Added and exported `release_packed_event!(pe)` (zero-cost inline no-op for built-in events; clears payload references and increments generation tags on external events).

### Changed
- Removed `CUDA` from `[extras]` / `[targets] test` so CPU-only `Pkg.test()` runs without downloading CUDA artifacts (optional GPU path in `test/runtests.jl` continues running automatically when `CUDA.jl` and a functional GPU are present).

## [v0.2.0]

### Added
- Deterministic picosecond-quantized `EventKey` total ordering (`to_picoseconds`, `from_picoseconds`), `PackedEvent` inline payloads, and per-zone `Xoshiro` RNG streams (`enable_zone_rngs!`, `get_zone_rng`).
- `ControlNetwork` (`LogicControlNode`, `TimeDelayNode`, `DeadbandNode`, `ActuatorBinding`, `FluidCommand`) and `SimTable` tabular data API (`parse_csv_table`, `table_to_csv`).
- `HookContext`, `PortDirectory`, and `EntityKinematics` wiring primitives.
- Multi-paradigm OS hardware probing and execution arbitration (`HardwareProfile`, `WorkloadProfile`, `arbitrate_execution_plan`, `LinuxProcProber`).
- Cross-platform README quickstart verification (`test/test_readme_snippets.jl`) and Windows-safe `_read_file_into_buf!`.

## [v0.1.0]

### Added
- Initial release with `SimClock`, `SimEvent` / `CancellableEvent`, `StatsPipeline` (Welford, $P^2$, Welch), `check_littles_law`, `batch_means_ci`, `replicate`, `replicate_parallel`, and optional `SimCoreGPUExt` via `AcceleratedKernels.jl`.
