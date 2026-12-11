# ============================================================================
#  example_basic.jl — Demonstrates the core SCRF generation pipeline
#
#  Run from the repository root:
#    julia --project=. examples/example_basic.jl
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
println("  LDPMRandomFields — Basic Example")
println("  Generating SCRF on synthetic LDPM particle positions")
println("=" ^ 70)

# ============================================================================
#  Step 1: Create synthetic LDPM particle positions
#  (In practice, these come from Random_Meshing_Porosity.jl)
# ============================================================================
println("\n--- Creating synthetic particle geometry ---")
Random.seed!(42)

# Simulate ~300 particles in a 50×50×100 mm³ specimen
N = 300
coords = hcat(
    50.0 .* rand(N),    # x ∈ [0, 50] mm
    50.0 .* rand(N),    # y ∈ [0, 50] mm
    100.0 .* rand(N)    # z ∈ [0, 100] mm
)
diameters = 4.75 .+ 7.75 .* rand(N)  # diameters ∈ [4.75, 12.5] mm (pea gravel)

geom = extract_particle_centroids(coords, diameters)
println("  Specimen: $(geom.domain_min) to $(geom.domain_max)")

# ============================================================================
#  Step 2: Create synthetic facet connectivity
#  (In practice, this comes from Delaunay tetrahedralization)
# ============================================================================
println("\n--- Creating synthetic facet connectivity ---")

# Simple nearest-neighbor connectivity for demonstration
# Each particle connects to its ~6 nearest neighbors
connectivity_list = Vector{Tuple{Int,Int}}()
for i in 1:N
    dists = [norm(coords[i,:] - coords[j,:]) for j in 1:N]
    dists[i] = Inf  # exclude self
    neighbors = sortperm(dists)[1:min(6, N-1)]
    for j in neighbors
        if i < j  # avoid duplicates
            push!(connectivity_list, (i, j))
        end
    end
end
connectivity = hcat([c[1] for c in connectivity_list], [c[2] for c in connectivity_list])
set_facet_data!(geom, connectivity)

# ============================================================================
#  Step 3: Generate SCRF — Correlated field (λ = 1.937 mm)
# ============================================================================
println("\n--- Generating correlated SCRF (λ = 1.937 mm) ---")
config_corr = SCRFConfig(
    ExponentialCovariance(1.0, 1.937);
    extraction_level = :particle,
    use_geodesic = false,
    nugget = 1e-10,
    seed = 123
)

result_corr = generate_scrf(geom, config_corr; N_real = 100)

# ============================================================================
#  Step 4: Generate SCRF — Uncorrelated field (for comparison)
# ============================================================================
println("\n--- Generating uncorrelated field (λ → 0) ---")
Random.seed!(456)
uncorrelated = randn(N)

# ============================================================================
#  Step 5: Compare statistics
# ============================================================================
println("\n--- Comparison ---")
corr_field = result_corr.realizations[1]

println("  Correlated field (λ=1.937 mm):")
println("    Mean  = $(round(mean(corr_field), digits=4))")
println("    Std   = $(round(std(corr_field), digits=4))")
println("    Range = [$(round(minimum(corr_field), digits=3)), $(round(maximum(corr_field), digits=3))]")

println("  Uncorrelated field:")
println("    Mean  = $(round(mean(uncorrelated), digits=4))")
println("    Std   = $(round(std(uncorrelated), digits=4))")
println("    Range = [$(round(minimum(uncorrelated), digits=3)), $(round(maximum(uncorrelated), digits=3))]")

# ============================================================================
#  Step 6: Verify empirical covariance (quick check)
# ============================================================================
println("\n--- Quick covariance verification (100 realizations) ---")
D = result_corr.distance_matrix

# Bin empirical covariance by distance
n_bins = 20
max_dist = 30.0  # mm (look at distances up to ~15λ)
bin_edges = range(0, max_dist, length = n_bins + 1)

empirical_cov = zeros(n_bins)
theoretical_cov = zeros(n_bins)
counts = zeros(Int, n_bins)

ensemble_mean = mean(result_corr.realizations)

for i in 1:N, j in (i+1):N
    d = D[i, j]
    bin_idx = searchsortedlast(collect(bin_edges), d)
    if 1 <= bin_idx <= n_bins
        # Empirical covariance from ensemble
        cov_sum = 0.0
        for k in 1:length(result_corr.realizations)
            r = result_corr.realizations[k]
            cov_sum += (r[i] - ensemble_mean[i]) * (r[j] - ensemble_mean[j])
        end
        cov_sum /= length(result_corr.realizations)
        empirical_cov[bin_idx] += cov_sum
        counts[bin_idx] += 1

        # Theoretical
        bin_center = 0.5 * (bin_edges[bin_idx] + bin_edges[bin_idx + 1])
        theoretical_cov[bin_idx] += exp(-bin_center / 1.937)
    end
end

# Average
for b in 1:n_bins
    if counts[b] > 0
        empirical_cov[b] /= counts[b]
        theoretical_cov[b] /= counts[b]
    end
end

println("  Distance (mm) | Empirical C(r) | Theoretical C(r) | Rel. Error")
println("  " * "-" ^ 65)
for b in 1:min(10, n_bins)
    if counts[b] > 0
        bin_center = 0.5 * (bin_edges[b] + bin_edges[b + 1])
        rel_err = abs(empirical_cov[b] - theoretical_cov[b]) / max(abs(theoretical_cov[b]), 1e-10)
        println("  $(lpad(round(bin_center, digits=1), 10)) | $(lpad(round(empirical_cov[b], digits=4), 14)) | $(lpad(round(theoretical_cov[b], digits=4), 17)) | $(lpad(round(rel_err*100, digits=1), 8))%")
    end
end

println("\n" * "=" ^ 70)
println("  Basic example complete. See example_full_pipeline.jl for mapping and validation.")
println("=" ^ 70)
