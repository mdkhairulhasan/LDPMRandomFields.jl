# ============================================================================
#  generate_figures.jl — Reproduce the five validation figures of the report
#
#  Run from the repository root:
#    julia scripts/generate_figures.jl
#
#  The first run creates a separate environment in scripts/ that contains
#  Plots.jl plus a development link to this package, then installs everything.
#  Figures are written to output/figures/ (git-ignored).
# ============================================================================

using Pkg
Pkg.activate(@__DIR__)
if VERSION < v"1.11"   # Julia ≥ 1.11 reads the [sources] entry in scripts/Project.toml
    Pkg.develop(PackageSpec(path = joinpath(@__DIR__, "..")))
end
Pkg.instantiate()

using LDPMRandomFields
using LinearAlgebra, Statistics, Random
using Plots; gr()

const OUTDIR = joinpath(@__DIR__, "..", "output", "figures")

# ══════════════════════════════════════════════════════════════
# GEOMETRY SETUP
# ══════════════════════════════════════════════════════════════
# 300 particles in 10×10×20 mm³ → avg spacing ~1.8 mm ≈ λ
# This makes the correlation visible at particle scale.
# ══════════════════════════════════════════════════════════════
Random.seed!(42)
N = 300
W, D, H = 10.0, 10.0, 20.0
coords = hcat(W .* rand(N), D .* rand(N), H .* rand(N))
diameters = 1.0 .+ 2.0 .* rand(N)
geom = extract_particle_centroids(coords, diameters)

# Synthetic facet connectivity (6 nearest neighbors)
conn_list = Tuple{Int,Int}[]
for i in 1:N
    ds = [norm(coords[i,:]-coords[j,:]) for j in 1:N]; ds[i]=Inf
    for j in sortperm(ds)[1:6]
        i < j && push!(conn_list, (i,j))
    end
end
set_facet_data!(geom, hcat([c[1] for c in conn_list],[c[2] for c in conn_list]))

mkpath(OUTDIR)
println("Geometry: $N particles in $(W)×$(D)×$(H) mm³")

# ══════════════════════════════════════════════════════════════
# GENERATE SCRF (used by Figures 1, 3, 4, 5)
# ══════════════════════════════════════════════════════════════
println("\n--- Generating SCRF ensemble ---")
config = SCRFConfig(ExponentialCovariance(1.0, 1.937); seed=123)
result = generate_scrf(geom, config; N_real=500)

# ══════════════════════════════════════════════════════════════
# FIGURE 1: Correlated (λ=1.937) vs Uncorrelated
# ══════════════════════════════════════════════════════════════
println("\n--- Figure 1: Correlated vs Uncorrelated ---")
corr_field = result.realizations[1]
Random.seed!(999)
uncorr_field = randn(N)
clim = (-3.0, 3.0)

p1 = scatter3d(coords[:,1], coords[:,2], coords[:,3],
    marker_z=corr_field, color=:viridis, markersize=4,
    title="Correlated (λ = 1.937 mm)", label="", clims=clim,
    colorbar_title="H(x)", camera=(30,30))
p2 = scatter3d(coords[:,1], coords[:,2], coords[:,3],
    marker_z=uncorr_field, color=:viridis, markersize=4,
    title="Uncorrelated (λ = 0)", label="", clims=clim,
    colorbar_title="H(x)", camera=(30,30))
plot(p1, p2, layout=(1,2), size=(1200,500))
savefig(joinpath(OUTDIR, "figure1_correlated_vs_uncorrelated.png"))
println("  ✓ Saved figure1")

# ══════════════════════════════════════════════════════════════
# FIGURE 2: Sensitivity to λ (4 panels)
# ══════════════════════════════════════════════════════════════
println("\n--- Figure 2: Sensitivity to λ ---")
lambdas = [0.5, 1.937, 5.0, 10.0]
panels = []
for λ in lambdas
    cfg = SCRFConfig(ExponentialCovariance(1.0, λ); seed=123)
    r = generate_scrf(geom, cfg; N_real=1)
    push!(panels, scatter3d(coords[:,1], coords[:,2], coords[:,3],
        marker_z=r.realizations[1], color=:viridis, markersize=3.5,
        title="λ = $λ mm", label="", clims=(-3,3), camera=(30,30)))
end
plot(panels..., layout=(2,2), size=(1000,800))
savefig(joinpath(OUTDIR, "figure2_lambda_sensitivity.png"))
println("  ✓ Saved figure2")

# ══════════════════════════════════════════════════════════════
# FIGURE 3: Empirical vs. Prescribed Covariance
# Only plot bins where C(r) > 0.01 to avoid near-zero artifacts
# ══════════════════════════════════════════════════════════════
println("\n--- Figure 3: Covariance Validation ---")
vr = validate_covariance(result; n_bins=20, max_dist=15.0, verbose=true)

# Filter: only bins with data AND where theoretical C(r) > 0.01
min_cov = 0.01
valid = (vr.counts .> 0) .& (vr.theoretical_cov .> min_cov)
bc = vr.bin_centers[valid]
ec = vr.empirical_cov[valid]
tc = vr.theoretical_cov[valid]

# Compute clean relative errors for valid bins only
clean_rel_err = abs.(ec .- tc) ./ tc
max_clean_err = maximum(clean_rel_err)

# Theoretical curve
r_fine = 0:0.05:15
theo_fine = exp.(-r_fine ./ 1.937)

plot(r_fine, theo_fine, lw=2.5, label="Theoretical C(r) = exp(−r/λ)",
    xlabel="Distance r (mm)", ylabel="Covariance C(r)",
    ylims=(-0.15, 1.15), legend=:topright, size=(700,450))
scatter!(bc, ec, ms=5, label="Empirical (500 realizations)")
savefig(joinpath(OUTDIR, "figure3_covariance_validation.png"))
println("  ✓ Saved figure3")
println("  Max rel error (C(r) > $min_cov): $(round(max_clean_err * 100, digits=2))%")

# ══════════════════════════════════════════════════════════════
# FIGURE 4: Moran's I Correlogram (scatter + error bars)
# ══════════════════════════════════════════════════════════════
println("\n--- Figure 4: Moran's I Correlogram ---")
lags_vec = collect(0.5:1.0:12.0)
lags, I_mean, I_std, I_all = validate_morans_I(result;
    lags=lags_vec, verbose=true)

d_fine = 0:0.05:12
theo_morans = exp.(-d_fine ./ 1.937)

plot(d_fine, theo_morans, ls=:dash, lw=2, label="Theoretical exp(−d/λ)",
    xlabel="Lag distance d (mm)", ylabel="Moran's I",
    ylims=(-0.3, 1.1), legend=:topright, size=(700,450))
scatter!(lags, I_mean, yerr=I_std, ms=5,
    label="Ensemble mean ± 1σ (500 realizations)")
savefig(joinpath(OUTDIR, "figure4_morans_correlogram.png"))
println("  ✓ Saved figure4")

# ══════════════════════════════════════════════════════════════
# FIGURE 5: Marginal Distribution Histogram
# ══════════════════════════════════════════════════════════════
println("\n--- Figure 5: Marginal Distribution ---")
all_vals = vcat(result.realizations...)
n_total = length(all_vals)

histogram(all_vals, normalize=:pdf, bins=50, alpha=0.4,
    label="Empirical ($n_total values)", xlabel="H(x)", ylabel="Density",
    size=(700,450), legend=:topright)
x_pdf = -4:0.01:4
plot!(x_pdf, exp.(-x_pdf.^2 ./ 2) ./ sqrt(2π), lw=2.5, label="N(0,1)")
savefig(joinpath(OUTDIR, "figure5_marginal_histogram.png"))
println("  ✓ Saved figure5")

# ══════════════════════════════════════════════════════════════
# PRINT SUMMARY VALUES FOR REPORT
# ══════════════════════════════════════════════════════════════
println("\n" * "="^60)
println("  VALUES FOR REPORT [INSERT] PLACEHOLDERS")
println("="^60)
println("  N particles:             $N")
println("  Specimen:                $(W)×$(D)×$(H) mm³")
println("  λ:                       $(config.covariance.λ) mm")
println("  σ²:                      $(config.covariance.σ²)")
println("  Realizations:            $(length(result.realizations))")
println("  Ensemble mean:           $(round(mean(mean.(result.realizations)), digits=5))")
println("  Ensemble variance:       $(round(mean(var.(result.realizations)), digits=5))")
println("  Max cov rel error")
println("    (all bins):            $(round(vr.max_rel_error * 100, digits=2))%")
println("    (C(r) > $min_cov only): $(round(max_clean_err * 100, digits=2))%  ← USE THIS")
println("  Total pooled values:     $n_total")

# Flagged points
pm, pv, flags = validate_marginals(result; verbose=false)
println("  Flagged points:          $(sum(flags)) / $N ($(round(100*sum(flags)/N, digits=1))%)")

# Per-bin breakdown
println("\n  --- Covariance by bin (C(r) > $min_cov) ---")
println("  Dist (mm) | Empirical | Theoretical | Rel Err (%) | Pairs")
println("  " * "-"^60)
for b in 1:length(vr.bin_centers)
    if vr.counts[b] > 0 && vr.theoretical_cov[b] > min_cov
        re = abs(vr.empirical_cov[b] - vr.theoretical_cov[b]) / vr.theoretical_cov[b]
        println("  $(lpad(round(vr.bin_centers[b], digits=1), 8)) | " *
                "$(lpad(round(vr.empirical_cov[b], digits=4), 9)) | " *
                "$(lpad(round(vr.theoretical_cov[b], digits=4), 11)) | " *
                "$(lpad(round(re*100, digits=1), 11)) | " *
                "$(lpad(vr.counts[b], 5))")
    end
end

println("="^60)
println("\n✓ All 5 figures saved to $(OUTDIR)")