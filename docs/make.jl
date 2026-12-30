using Documenter
using SimCore

makedocs(
    sitename = "SimCore.jl",
    authors = "Sourabh Kotnala <sauravkotnala@gmail.com>",
    modules = [SimCore],
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", nothing) == "true",
        canonical = "https://SouKot.github.io/SimCore.jl",
        sidebar_sitename = true,
        size_threshold = 512 * 1024,
        size_threshold_warn = 300 * 1024,
    ),
    pages = [
        "Home" => "index.md",
        "Quickstart (5 Minutes)" => "quickstart.md",
        "Architecture & Events" => "architecture.md",
        "Manufacturing & Shift Primitives" => "manufacturing_primitives.md",
        "Control Networks & SimTable" => "control_and_tables.md",
        "Warmup Detection" => "warmup.md",
        "Statistics Pipeline" => "pipeline.md",
        "Output Analysis & Replications" => "analysis.md",
        "Hardware Planner" => "hardware_planner.md",
        "Hardware Acceleration (GPU)" => "gpu.md",
        "Examples Gallery" => "examples.md",
        "API Reference" => "api.md",
    ],
    checkdocs = :exports,
    warnonly = Symbol[],
)

deploydocs(
    repo = "github.com/SouKot/SimCore.jl.git",
    devbranch = "main",
    push_preview = true,
)
