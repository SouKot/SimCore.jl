# [Quickstart (5 Minutes)](@id Quickstart)

This walkthrough introduces the four building blocks shared by every simulator built on `SimCore.jl`: **`SimWorld`**, **deterministic events (`EventKey` & `PackedEvent`)**, **per-zone RNG streams**, and **`StatsPipeline`**.

---

## 1. Creating a `SimWorld` & Storing Entity Metadata

`SimWorld` encapsulates all mutable simulation state with zero global variables so you can run dozens of independent worlds concurrently across Julia threads:

```@example sc_qs
using SimCore

world = SimWorld()
add_zone!(world, 1)
add_zone!(world, 2)

# Allocate unique entity IDs and attach attributes cleanly
e1 = new_entity_id!(world)
e2 = new_entity_id!(world)
set_entity_attribute!(world, e1, "sku", "MOTOR_A")
set_entity_attribute!(world, e1, "weight_kg", 4.2)

println("Entity $e1 SKU = ", get_entity_attribute(world, e1, "sku"),
        ", weight = ", get_entity_attribute(world, e1, "weight_kg"), " kg")
```

---

## 2. Deterministic 128-Bit `EventKey` & Zero-Alloc `PackedEvent`

Floating-point addition (`0.1 + 0.1 + 0.1`) differs from `0.3` by 1 ULP depending on scheduling order. `SimCore` quantizes timestamps to exact integer picoseconds (`10^-12 s`) inside `EventKey`, and packs built-in events into a 48-byte `isbitstype` `PackedEvent`:

```@example sc_qs
# Quantize time deterministically and verify exact tie-breaking
k1 = EventKey(to_picoseconds(10.0), Int32(0), Int32(1), UInt64(1))
k2 = EventKey(to_picoseconds(10.0), Int32(0), Int32(2), UInt64(1))
println("k1 < k2 (same time, zone 1 before zone 2): ", k1 < k2)

# Round-trip a typed event through 48-byte PackedEvent
ev = EntityArrival(e1, 1, 10.0, 0, true, UInt16(2))
pe = pack_event(world.event_ctx, ev)
ev_back = unpack_event(world.event_ctx, pe)
release_packed_event!(pe)
println("Packed size = ", sizeof(pe), " bytes | Unpacked port_idx = ", ev_back.port_idx)
```

---

## 3. Per-Zone Independent RNG Streams & Lazy Cancellation

Enable independent `Xoshiro` streams per zone so Monte Carlo draws in Zone 1 never perturb random draws in Zone 2, and cancel stale events in $O(1)$ time via `EventContext`:

```@example sc_qs
enable_zone_rngs!(world; seed = 2026)
rng1 = get_zone_rng(world, 1)
rng2 = get_zone_rng(world, 2)
println("Zone 1 draw = ", round(rand(rng1); digits = 4),
        " | Zone 2 draw = ", round(rand(rng2); digits = 4))

# O(1) per-world event cancellation
ev_id = next_event_id!(world)
cancel!(world, ev_id)
println("is_cancelled($ev_id) = ", is_cancelled(world, ev_id))
println("consume_cancelled!($ev_id) = ", consume_cancelled!(world.event_ctx, ev_id),
        " -> still cancelled? ", is_cancelled(world, ev_id))
```

---

## 4. Extending `SimWorld` Without Forking It

Domain packages (like `SimDES.jl`) attach typed subsystems directly onto `SimWorld` via `AbstractWorldExtension`:

```@example sc_qs
mutable struct MaintenanceCounter <: AbstractWorldExtension
    repairs::Int
end

ext = get_extension!(world, MaintenanceCounter) do
    MaintenanceCounter(0)
end
ext.repairs += 3
println("Extension stored cleanly: repairs = ", get_extension(world, MaintenanceCounter).repairs)
```

Next: explore [Manufacturing & Shift Primitives](@ref Manufacturing-and-Shifts) or jump straight into the [Examples Gallery](@ref Examples-Gallery).
