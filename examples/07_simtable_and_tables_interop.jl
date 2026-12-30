# 07_simtable_and_tables_interop.jl — Typed Schedules, O(1) Lookups & Tables.jl Interop
#
# Demonstrates:
#   - Parsing CSV production/flight schedules into typed `SimTable` via `parse_csv_table`
#   - Registering tables on `SimWorld` (`world.tables`, `get_table`)
#   - O(1) primary-key lookups (`get_row_by_key`), filtered queries (`find_rows`, `find_first`)
#   - Time-ordered schedule stepping (`get_next_scheduled_row`)
#   - Full `Tables.jl` conformance (`Tables.schema`, `Tables.columns`, `Tables.rows`) and CSV export

using SimCore
using Tables

println("=== SimCore Example 7: SimTable & Tables.jl Interop ===")

csv_data = """
order_id,release_time,sku,qty,priority
ORD-101,15.0,ALPHA,4,2
ORD-102,42.5,BETA,2,1
ORD-103,75.0,ALPHA,6,3
ORD-104,110.0,GAMMA,3,1
"""

# 1. Parse CSV into a concrete-typed SimTable with primary-key index
tbl = parse_csv_table("orders", csv_data; primary_key = :order_id)
world = SimWorld()
world.tables["orders"] = tbl

@assert nrows(tbl) == 4 && ncols(tbl) == 5
@assert get_table(world.tables, "orders") === tbl
println("Loaded SimTable 'orders' (", nrows(tbl), " rows × ", ncols(tbl), " cols)")
println("  Tables.schema: ", Tables.schema(tbl))

# 2. O(1) keyed lookup & cell mutation
row = get_row_by_key(tbl, "ORD-102")
@assert row !== nothing && row.sku == "BETA" && row.qty == 2
println("  Keyed lookup ORD-102 -> sku=", row.sku, ", qty=", row.qty, ", release=", row.release_time, "s")

set_cell!(tbl, 2, :qty, 5)
@assert get_cell(tbl, 2, :qty) == 5

# 3. Append a new order and re-index
add_row!(tbl, Dict(:order_id => "ORD-105", :release_time => 145.0, :sku => "ALPHA", :qty => 8, :priority => 1))
rebuild_key_index!(tbl)
@assert nrows(tbl) == 5 && get_row_by_key(tbl, "ORD-105").qty == 8

# 4. Query high-priority or SKU-filtered rows
alpha_rows = find_rows(tbl, r -> r.sku == "ALPHA")
first_p1   = find_first(tbl, r -> r.priority == 1)
@assert length(alpha_rows) == 3
@assert first_p1.order_id == "ORD-102"
println("  ALPHA orders found: ", length(alpha_rows), " | First priority-1 order: ", first_p1.order_id)

# 5. Walk upcoming scheduled releases chronologically
next_row = get_next_scheduled_row(tbl, 50.0; time_col = :release_time)
@assert next_row !== nothing && next_row.order_id == "ORD-103"
println("  Next order after t = 50.0 s -> ", next_row.order_id, " at t = ", next_row.release_time, " s")

# 6. Tables.jl column access & round-trip CSV export
total_qty = sum(Tables.getcolumn(tbl, :qty))
@assert total_qty == 4 + 5 + 6 + 3 + 8
exported_csv = table_to_csv(tbl)
@assert occursin("ORD-105", exported_csv)
println("  Total scheduled quantity via Tables.getcolumn: ", total_qty)
println("\nAll SimTable & Tables.jl assertions passed.")
