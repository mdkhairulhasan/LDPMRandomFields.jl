# ============================================================================
#  validation.jl — Module 4: Correlation Structure Validation
#
#  Two-level validation:
#    Level 1: Internal consistency — empirical vs. prescribed covariance
#    Level 2: Physical fidelity   — Moran's I correlogram vs. experimental
#
#  Plus boundary-crossing artifact checks and marginal statistics.
# ============================================================================

# ============================================================================
#  Level 1: Internal Consistency — Empirical Covariance Verification
# ============================================================================

"""
    ValidationResult

Container for validation output.

# Fields
- `bin_centers::Vector{Float64}` — distance bin centers (mm)
- `empirical_cov::Vector{Float64}` — empirical covariance per bin
- `theoretical_cov::Vector{Float64}` — prescribed covariance per bin
- `counts::Vector{Int}` — number of point pairs per bin
- `rel_errors::Vector{Float64}` — relative error per bin
- `max_rel_error::Float64` — maximum relative error across bins
- `ensemble_mean::Float64` — mean of ensemble means
- `ensemble_var::Float64` — mean of ensemble variances
- `target_mean::Float64` — prescribed mean
- `target_var::Float64` — prescribed variance (σ²)
"""
struct ValidationResult
    bin_centers::Vector{Float64}
    empirical_cov::Vector{Float64}
    theoretical_cov::Vector{Float64}
    counts::Vector{Int}
    rel_errors::Vector{Float64}
    max_rel_error::Float64
    ensemble_mean::Float64
    ensemble_var::Float64
    target_mean::Float64
    target_var::Float64
end

"""
    validate_covariance(result::SCRFResult;
                        n_bins::Int = 20,
                        max_dist::Float64 = 0.0,
                        verbose::Bool = true)

Validate the empirical covariance of generated realizations against the
prescribed covariance function.

Bins all point pairs by distance, computes the ensemble-averaged empirical
covariance in each bin, and compares against the theoretical value.

Returns: ValidationResult
"""
function validate_covariance(result::SCRFResult;
                              n_bins::Int = 20,
                              max_dist::Float64 = 0.0,
                              verbose::Bool = true)
    D = result.distance_matrix
    N = size(D, 1)
    realizations = result.realizations
    N_real = length(realizations)
    cov_model = result.config.covariance

    # Determine max distance for binning
    if max_dist <= 0.0
        max_dist = 0.5 * maximum(D)  # use half the max distance
    end

    bin_edges = range(0, max_dist, length = n_bins + 1)
    bin_centers = [0.5 * (bin_edges[b] + bin_edges[b+1]) for b in 1:n_bins]

    empirical_cov = zeros(n_bins)
    theoretical_cov = zeros(n_bins)
    counts = zeros(Int, n_bins)

    # Compute ensemble mean at each point
    ens_mean = zeros(N)
    for k in 1:N_real
        ens_mean .+= realizations[k]
    end
    ens_mean ./= N_real

    # Bin empirical covariance
    for i in 1:N
        for j in (i+1):N
            d = D[i, j]
            if d > max_dist
                continue
            end
            # Find bin
            bin_idx = 0
            for b in 1:n_bins
                if bin_edges[b] <= d < bin_edges[b+1]
                    bin_idx = b
                    break
                end
            end
            if bin_idx == 0
                continue
            end

            # Compute empirical covariance for this pair across ensemble
            cov_sum = 0.0
            for k in 1:N_real
                r = realizations[k]
                cov_sum += (r[i] - ens_mean[i]) * (r[j] - ens_mean[j])
            end
            cov_sum /= N_real

            empirical_cov[bin_idx] += cov_sum
            counts[bin_idx] += 1
        end
    end

    # Average per bin and compute theoretical values
    for b in 1:n_bins
        if counts[b] > 0
            empirical_cov[b] /= counts[b]
        end
        theoretical_cov[b] = evaluate(cov_model, bin_centers[b])
    end

    # Relative errors — only computed where C(r) > min_cov_threshold
    # to avoid division by near-zero inflating relative error at large distances
    min_cov_threshold = 0.01  # only compute rel error where C(r) > 1% of C(0)
    rel_errors = zeros(n_bins)
    for b in 1:n_bins
        if counts[b] > 0 && abs(theoretical_cov[b]) > min_cov_threshold
            rel_errors[b] = abs(empirical_cov[b] - theoretical_cov[b]) / abs(theoretical_cov[b])
        end
    end

    # Marginal statistics
    point_means = [mean([realizations[k][i] for k in 1:N_real]) for i in 1:N]
    point_vars = [var([realizations[k][i] for k in 1:N_real]) for i in 1:N]
    ens_mean_val = mean(point_means)
    ens_var_val = mean(point_vars)

    # Target values
    target_mean = 0.0  # zero-mean field
    target_var = cov_model.σ²

    # Max relative error — only over bins where C(r) is meaningfully nonzero
    meaningful_bins = (counts .> 0) .& (theoretical_cov .> min_cov_threshold)
    max_rel_err = any(meaningful_bins) ? maximum(rel_errors[meaningful_bins]) : NaN

    vr = ValidationResult(
        bin_centers, empirical_cov, theoretical_cov, counts, rel_errors,
        max_rel_err, ens_mean_val, ens_var_val, target_mean, target_var
    )

    if verbose
        println("\n  === Covariance Validation Report ===")
        println("  Ensemble size: $N_real realizations, $N points")
        println("  Ensemble mean:     $(round(ens_mean_val, digits=5))  (target: $target_mean)")
        println("  Ensemble variance: $(round(ens_var_val, digits=5))  (target: $target_var)")
        println("  Max relative error (where C(r) > $min_cov_threshold): $(round(max_rel_err * 100, digits=2))%")
        n_meaningful = count(meaningful_bins)
        println("  Bins used for error: $n_meaningful / $n_bins (C(r) > $min_cov_threshold)")
        println()
        println("  Dist (mm) | Empirical C(r) | Theoretical C(r) | Rel Err (%) | Pairs")
        println("  " * "-"^72)
        for b in 1:min(n_bins, 15)
            if counts[b] > 0
                println("  $(lpad(round(bin_centers[b], digits=1), 9)) | " *
                        "$(lpad(round(empirical_cov[b], digits=5), 14)) | " *
                        "$(lpad(round(theoretical_cov[b], digits=5), 17)) | " *
                        "$(lpad(round(rel_errors[b]*100, digits=1), 11)) | " *
                        "$(lpad(counts[b], 6))")
            end
        end
        println("  " * "-"^72)
    end

    return vr
end

# ============================================================================
#  Level 2: Physical Fidelity — Moran's I Correlogram
# ============================================================================

"""
    compute_morans_I(field::Vector{Float64}, D::Matrix{Float64}, lag::Float64;
                     bandwidth::Float64 = 0.0)

Compute Moran's I statistic at a specified lag distance.

Moran's I at distance d is defined as (Fascetti et al., 2022, Eq. 17):

    I(d) = (n/W) * Σᵢ Σⱼ wᵢⱼ (uᵢ - ū)(uⱼ - ū) / Σᵢ (uᵢ - ū)²

where wᵢⱼ = 1 if |dᵢⱼ - lag| < bandwidth, and 0 otherwise.

If bandwidth = 0, it defaults to lag * 0.3 (30% of lag distance).

Returns: Float64 (Moran's I value)
"""
function compute_morans_I(field::Vector{Float64}, D::Matrix{Float64},
                           lag::Float64; bandwidth::Float64 = 0.0)
    N = length(field)
    u_bar = mean(field)

    if bandwidth <= 0.0
        bandwidth = max(lag * 0.3, 0.5)  # default: 30% of lag or 0.5 mm minimum
    end

    # Numerator and weight sum
    numerator = 0.0
    W = 0.0
    denominator = 0.0

    for i in 1:N
        denominator += (field[i] - u_bar)^2
    end

    if denominator < 1e-15
        return 0.0  # constant field
    end

    for i in 1:N
        for j in (i+1):N
            if abs(D[i, j] - lag) <= bandwidth
                w = 1.0
                numerator += w * (field[i] - u_bar) * (field[j] - u_bar)
                W += w
            end
        end
    end

    # Symmetry: count (i,j) and (j,i)
    numerator *= 2.0
    W *= 2.0

    if W < 1e-15
        return 0.0  # no pairs at this lag
    end

    return (N / W) * (numerator / denominator)
end

"""
    compute_morans_I_correlogram(field::Vector{Float64}, D::Matrix{Float64};
                                 lags::Union{Vector{Float64}, Nothing} = nothing,
                                 n_lags::Int = 15,
                                 max_lag::Float64 = 0.0)

Compute Moran's I at multiple lag distances to produce a correlogram.

Returns: (lags::Vector{Float64}, I_values::Vector{Float64})
"""
function compute_morans_I_correlogram(field::Vector{Float64}, D::Matrix{Float64};
                                      lags::Union{Vector{Float64}, Nothing} = nothing,
                                      n_lags::Int = 15,
                                      max_lag::Float64 = 0.0)
    if max_lag <= 0.0
        max_lag = 0.4 * maximum(D)
    end

    if lags === nothing
        lags = collect(range(0.5, max_lag, length = n_lags))
    end

    I_values = [compute_morans_I(field, D, lag) for lag in lags]
    return lags, I_values
end

"""
    validate_morans_I(result::SCRFResult;
                      lags::Union{Vector{Float64}, Nothing} = nothing,
                      n_lags::Int = 15,
                      max_lag::Float64 = 0.0,
                      verbose::Bool = true)

Compute Moran's I correlogram from an ensemble of realizations.
Returns statistics (mean and std of I at each lag) for comparison
with experimental correlograms (e.g., Fascetti et al. 2022, Figure 7).

Returns: (lags, I_mean, I_std, I_all)
"""
function validate_morans_I(result::SCRFResult;
                            lags::Union{Vector{Float64}, Nothing} = nothing,
                            n_lags::Int = 15,
                            max_lag::Float64 = 0.0,
                            verbose::Bool = true)
    D = result.distance_matrix
    N_real = length(result.realizations)

    if max_lag <= 0.0
        max_lag = 0.4 * maximum(D)
    end
    if lags === nothing
        lags = collect(range(0.5, max_lag, length = n_lags))
    end

    n_l = length(lags)
    I_all = zeros(N_real, n_l)

    for k in 1:N_real
        for (l_idx, lag) in enumerate(lags)
            I_all[k, l_idx] = compute_morans_I(result.realizations[k], D, lag)
        end
    end

    I_mean = vec(mean(I_all, dims=1))
    I_std = vec(std(I_all, dims=1))

    if verbose
        println("\n  === Moran's I Correlogram ===")
        println("  Ensemble size: $N_real realizations")
        println()
        println("  Lag (mm) | I_mean  | I_std   | Theoretical exp(-d/λ)")
        println("  " * "-"^58)
        λ = result.config.covariance.λ
        for l in 1:n_l
            theo = exp(-lags[l] / λ)
            println("  $(lpad(round(lags[l], digits=1), 8)) | " *
                    "$(lpad(round(I_mean[l], digits=4), 7)) | " *
                    "$(lpad(round(I_std[l], digits=4), 7)) | " *
                    "$(lpad(round(theo, digits=4), 7))")
        end
        println("  " * "-"^58)
    end

    return lags, I_mean, I_std, I_all
end

# ============================================================================
#  Marginal statistics validation
# ============================================================================

"""
    validate_marginals(result::SCRFResult; verbose::Bool = true)

Check marginal statistics (mean and variance) at each evaluation point
across the ensemble of realizations.

Returns: (point_means::Vector, point_vars::Vector, flags::Vector{Bool})
    where flags[i] = true if variance deviates by more than 20% from target.
"""
function validate_marginals(result::SCRFResult; verbose::Bool = true,
                             tolerance::Float64 = 0.2)
    N = size(result.points, 1)
    N_real = length(result.realizations)
    target_var = result.config.covariance.σ²

    point_means = zeros(N)
    point_vars = zeros(N)

    for i in 1:N
        vals = [result.realizations[k][i] for k in 1:N_real]
        point_means[i] = mean(vals)
        point_vars[i] = var(vals)
    end

    # Flag points where variance deviates significantly
    flags = abs.(point_vars .- target_var) ./ target_var .> tolerance

    n_flagged = sum(flags)

    if verbose
        println("\n  === Marginal Statistics Validation ===")
        println("  Points: $N, Realizations: $N_real")
        println("  Target mean: 0.0, Target variance: $target_var")
        println("  Observed mean:     $(round(mean(point_means), digits=5)) ± $(round(std(point_means), digits=5))")
        println("  Observed variance: $(round(mean(point_vars), digits=5)) ± $(round(std(point_vars), digits=5))")
        println("  Flagged points (>$(round(tolerance*100))% variance deviation): $n_flagged / $N")
        if n_flagged > 0
            pct = round(100.0 * n_flagged / N, digits=1)
            println("  ($pct% of points flagged — check boundary effects or nugget)")
        end
    end

    return point_means, point_vars, flags
end

# ============================================================================
#  Empirical semivariogram (alternative to covariance for validation)
# ============================================================================

"""
    compute_semivariogram(result::SCRFResult;
                           n_bins::Int = 20,
                           max_dist::Float64 = 0.0)

Compute the empirical semivariogram from the ensemble of realizations.

    γ̂(h) = 1/(2|N(h)|) Σ_{(i,j)∈N(h)} E[(H(xᵢ) - H(xⱼ))²]

Returns: (bin_centers, gamma_empirical, gamma_theoretical, counts)
"""
function compute_semivariogram(result::SCRFResult;
                                n_bins::Int = 20,
                                max_dist::Float64 = 0.0)
    D = result.distance_matrix
    N = size(D, 1)
    N_real = length(result.realizations)
    cov_model = result.config.covariance

    if max_dist <= 0.0
        max_dist = 0.5 * maximum(D)
    end

    bin_edges = range(0, max_dist, length = n_bins + 1)
    bin_centers = [0.5 * (bin_edges[b] + bin_edges[b+1]) for b in 1:n_bins]

    gamma_emp = zeros(n_bins)
    counts = zeros(Int, n_bins)

    for i in 1:N
        for j in (i+1):N
            d = D[i, j]
            if d > max_dist
                continue
            end
            bin_idx = 0
            for b in 1:n_bins
                if bin_edges[b] <= d < bin_edges[b+1]
                    bin_idx = b
                    break
                end
            end
            if bin_idx == 0
                continue
            end

            sq_diff_sum = 0.0
            for k in 1:N_real
                sq_diff_sum += (result.realizations[k][i] - result.realizations[k][j])^2
            end
            sq_diff_sum /= N_real

            gamma_emp[bin_idx] += 0.5 * sq_diff_sum
            counts[bin_idx] += 1
        end
    end

    # Average per bin
    for b in 1:n_bins
        if counts[b] > 0
            gamma_emp[b] /= counts[b]
        end
    end

    # Theoretical semivariogram: γ(h) = C(0) - C(h)
    C0 = evaluate(cov_model, 0.0)
    gamma_theo = [C0 - evaluate(cov_model, h) for h in bin_centers]

    return bin_centers, gamma_emp, gamma_theo, counts
end

# ============================================================================
#  Full validation suite
# ============================================================================

"""
    run_full_validation(result::SCRFResult; verbose::Bool = true)

Run all validation checks and print a summary report.

Returns: (covariance_result, morans_result, marginals_result)
"""
function run_full_validation(result::SCRFResult; verbose::Bool = true)
    if verbose
        println("\n" * "="^70)
        println("  LDPMRandomFields — Full Validation Report")
        println("="^70)
    end

    # Level 1: Covariance
    cov_result = validate_covariance(result; verbose = verbose)

    # Level 2: Moran's I
    morans_result = validate_morans_I(result; verbose = verbose)

    # Marginals
    marginals_result = validate_marginals(result; verbose = verbose)

    if verbose
        println("\n" * "="^70)
        println("  Validation complete.")
        if cov_result.max_rel_error < 0.05
            println("  Covariance check: PASSED (max error < 5%)")
        else
            println("  Covariance check: WARNING (max error = $(round(cov_result.max_rel_error*100, digits=1))%)")
        end
        if abs(cov_result.ensemble_var - cov_result.target_var) / cov_result.target_var < 0.1
            println("  Variance check:   PASSED (within 10% of target)")
        else
            println("  Variance check:   WARNING")
        end
        println("="^70)
    end

    return cov_result, morans_result, marginals_result
end
