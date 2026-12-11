# ============================================================================
#  example_full_pipeline.jl — Complete SCRF pipeline demonstration
#
#  Demonstrates all 4 modules:
#    1. Point extraction from synthetic LDPM geometry
#    2. Cholesky-based SCRF generation
#    3. Entity mapping and property assignment
#    4. Full validation suite
#
#  Run:  julia --project=. examples/example_full_pipeline.jl
# ============================================================================

# Activate the package environment (repository root) and install dependencies
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

using LDPMRandomFields
using LinearAlgebra
using Statistics
using Random

println("=" ^ 70)
println("  LDPMRandomFields — Full Pipeline Demonstration")
println("  Pervious concrete specimen: 50×50×100 mm³")
println("  Correlation length: λ = 1.937 mm (Fascetti et al., 2022)")
println("=" ^ 70)

# ============================================================================
#  MODULE 1: Geometry Ingestion & Point Extraction
# ============================================================================
println("\n" * "=" ^ 70)
println("  MODULE 1: Point Extraction")
println("=" ^ 70)

Random.seed!(42)
N = 300  # ~300 particles in specimen

# Synthetic particle positions in 50×50×100 mm³ specimen
coords = hcat(
    50.0 .* rand(N),
    50.0 .* rand(N),
    100.0 .* rand(N)
)
diameters = 4.75 .+ 7.75 .* rand(N)  # pea gravel: 4.75–12.5 mm

geom = extract_particle_centroids(coords, diameters)
println("  Bounding box: $(round.(geom.domain_min, digits=1)) to $(round.(geom.domain_max, digits=1))")

# Create synthetic facet connectivity (nearest neighbors)
connectivity_list = Vector{Tuple{Int,Int}}()
for i in 1:N
    dists = [norm(coords[i,:] - coords[j,:]) for j in 1:N]
    dists[i] = Inf
    neighbors = sortperm(dists)[1:min(6, N-1)]
    for j in neighbors
        if i < j
            push!(connectivity_list, (i, j))
        end
    end
end
connectivity = hcat([c[1] for c in connectivity_list], [c[2] for c in connectivity_list])
set_facet_data!(geom, connectivity)

# ============================================================================
#  MODULE 2: Cholesky Field Generation
# ============================================================================
println("\n" * "=" ^ 70)
println("  MODULE 2: Field Generation (Cholesky)")
println("=" ^ 70)

config = SCRFConfig(
    ExponentialCovariance(1.0, 1.937);
    extraction_level = :particle,
    use_geodesic = false,
    nugget = 1e-10,
    seed = 123
)

# Generate 200 realizations for robust validation
result = generate_scrf(geom, config; N_real = 200)

# ============================================================================
#  MODULE 3: Entity Mapping & Property Assignment
# ============================================================================
println("\n" * "=" ^ 70)
println("  MODULE 3: Entity Mapping")
println("=" ^ 70)

# --- Single property: tensile strength ---
println("\n--- Mapping tensile strength to facets ---")
facet_field = map_to_facets(result, geom; realization_idx=1, method=:mean)
println("  Facet field (raw): mean=$(round(mean(facet_field), digits=4)), std=$(round(std(facet_field), digits=4))")

# Scale to physical property: σ_t with mean 5.5 MPa, CV = 0.15
σ_t = scale_to_property(facet_field, 5.5, 0.15)
println("  Tensile strength: mean=$(round(mean(σ_t), digits=3)) MPa, std=$(round(std(σ_t), digits=3)) MPa")
println("  Range: [$(round(minimum(σ_t), digits=3)), $(round(maximum(σ_t), digits=3))] MPa")

# --- Multiple properties from same field ---
println("\n--- Assigning multiple correlated properties ---")
properties = [
    ("sigma_t", 5.5, 0.15),    # tensile strength: 5.5 MPa, CV=15%
    ("sigma_s", 16.5, 0.15),   # shear strength: 16.5 MPa, CV=15%
    ("G_t", 0.07, 0.20),       # fracture energy: 0.07 N/mm, CV=20%
]

assignments = assign_properties(
    result.realizations[1], geom.facet_connectivity,
    properties; mapping_method = :mean
)

for a in assignments
    println("  $(a.name): mean=$(round(mean(a.values), digits=4)), " *
            "std=$(round(std(a.values), digits=4)), " *
            "range=[$(round(minimum(a.values), digits=4)), $(round(maximum(a.values), digits=4))]")
end

# --- Write output files ---
println("\n--- Writing output files ---")
output_dir = joinpath(@__DIR__, "..", "output")
mkpath(output_dir)

# Single realization file
write_property_file(joinpath(output_dir, "properties_single.csv"), assignments)

# Single raw field file
write_property_file(joinpath(output_dir, "raw_field.csv"), facet_field; property_name = "H_raw")

# --- Demonstrate different mapping methods ---
println("\n--- Comparing mapping methods ---")
for method in [:mean, :min, :max]
    fv = map_to_facets(result, geom; realization_idx=1, method=method)
    sv = scale_to_property(fv, 5.5, 0.15)
    println("  :$method → σ_t mean=$(round(mean(sv), digits=3)) MPa, " *
            "range=[$(round(minimum(sv), digits=3)), $(round(maximum(sv), digits=3))] MPa")
end

# --- Lognormal transformation ---
println("\n--- Lognormal tensile strength ---")
σ_t_ln = scale_to_property_lognormal(facet_field, 5.5, 0.825)  # mean=5.5, std=0.825 MPa
println("  Lognormal σ_t: mean=$(round(mean(σ_t_ln), digits=3)) MPa, " *
        "std=$(round(std(σ_t_ln), digits=3)) MPa, min=$(round(minimum(σ_t_ln), digits=3))")

# ============================================================================
#  MODULE 4: Validation
# ============================================================================
println("\n" * "=" ^ 70)
println("  MODULE 4: Validation")
println("=" ^ 70)

# --- Full validation suite ---
cov_result, morans_result, marginals_result = run_full_validation(result; verbose=true)

# --- Semivariogram ---
println("\n--- Empirical Semivariogram ---")
bin_c, γ_emp, γ_theo, sv_counts = compute_semivariogram(result; n_bins=15)
println("  Dist (mm) | γ_empirical | γ_theoretical | Pairs")
println("  " * "-"^55)
for b in 1:min(10, length(bin_c))
    if sv_counts[b] > 0
        println("  $(lpad(round(bin_c[b], digits=1), 9)) | " *
                "$(lpad(round(γ_emp[b], digits=4), 11)) | " *
                "$(lpad(round(γ_theo[b], digits=4), 13)) | " *
                "$(lpad(sv_counts[b], 6))")
    end
end

# ============================================================================
#  SUMMARY
# ============================================================================
println("\n" * "=" ^ 70)
println("  PIPELINE SUMMARY")
println("=" ^ 70)
println("  Particles:          $(geom.n_particles)")
println("  Facets:             $(geom.n_facets)")
println("  Covariance:         Exponential, λ = $(config.covariance.λ) mm, σ² = $(config.covariance.σ²)")
println("  Realizations:       $(length(result.realizations))")
println("  Max cov error:      $(round(cov_result.max_rel_error * 100, digits=2))%")
println("  Ensemble mean:      $(round(cov_result.ensemble_mean, digits=5)) (target: 0.0)")
println("  Ensemble variance:  $(round(cov_result.ensemble_var, digits=5)) (target: $(config.covariance.σ²))")
flagged = marginals_result[3]
println("  Flagged points:     $(sum(flagged)) / $(geom.n_particles)")
println("  Output files:       $(output_dir)/")
println("=" ^ 70)
println("  Full pipeline demonstration complete.")
