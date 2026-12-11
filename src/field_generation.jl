# ============================================================================
#  field_generation.jl — Module 2: Covariance Assembly & Cholesky Generation
# ============================================================================

"""
    assemble_covariance_matrix(D::Matrix{Float64}, cov::AbstractCovarianceModel;
                                nugget::Float64 = 1e-10)

Assemble the N×N covariance matrix C from a pairwise distance matrix D 
and a covariance function model.

Adds a small diagonal nugget ε for numerical stability of Cholesky factorization.

Returns: N×N Matrix{Float64}
"""
function assemble_covariance_matrix(D::Matrix{Float64},
                                     cov::AbstractCovarianceModel;
                                     nugget::Float64 = 1e-10)
    N = size(D, 1)
    C = zeros(N, N)

    for i in 1:N
        for j in i:N
            C[i, j] = evaluate(cov, D[i, j])
            C[j, i] = C[i, j]
        end
        # Add nugget to diagonal
        C[i, i] += nugget
    end

    return C
end

"""
    cholesky_factor(C::Matrix{Float64})

Compute the Cholesky factorization C = LLᵀ and return the lower triangular 
factor L. This is the O(N³) step that should be performed once and cached.

Returns: LowerTriangular{Float64, Matrix{Float64}}
"""
function cholesky_factor(C::Matrix{Float64})
    F = cholesky(Symmetric(C))
    return F.L
end

"""
    cholesky_generate(L::LowerTriangular, μ::Vector{Float64};
                      rng::AbstractRNG = Random.default_rng())

Generate a single realization of the random field using the cached 
Cholesky factor L.

    Y = μ + L * z,    z ~ N(0, I)

Returns: Vector{Float64} of length N
"""
function cholesky_generate(L::LowerTriangular, μ::Vector{Float64};
                            rng::AbstractRNG = Random.default_rng())
    N = size(L, 1)
    z = randn(rng, N)
    return μ .+ L * z
end

"""
    cholesky_generate(L::LowerTriangular;
                      rng::AbstractRNG = Random.default_rng())

Generate a single zero-mean realization (μ = 0).

Returns: Vector{Float64} of length N
"""
function cholesky_generate(L::LowerTriangular;
                            rng::AbstractRNG = Random.default_rng())
    N = size(L, 1)
    return cholesky_generate(L, zeros(N); rng = rng)
end

"""
    cholesky_generate_batch(L::LowerTriangular, N_real::Int;
                             μ::Union{Vector{Float64}, Nothing} = nothing,
                             rng::AbstractRNG = Random.default_rng())

Generate N_real independent realizations using the cached Cholesky factor.
The factorization is done once; each realization costs O(N²).

Returns: Vector{Vector{Float64}} — list of N_real field value vectors
"""
function cholesky_generate_batch(L::LowerTriangular, N_real::Int;
                                  μ::Union{Vector{Float64}, Nothing} = nothing,
                                  rng::AbstractRNG = Random.default_rng())
    N = size(L, 1)
    if μ === nothing
        μ = zeros(N)
    end

    realizations = Vector{Vector{Float64}}(undef, N_real)
    for k in 1:N_real
        realizations[k] = cholesky_generate(L, μ; rng = rng)
    end

    return realizations
end

# ============================================================================
#  High-level pipeline function
# ============================================================================

"""
    generate_scrf(geom::LDPMGeometry, config::SCRFConfig;
                  N_real::Int = 1,
                  μ::Union{Vector{Float64}, Nothing} = nothing,
                  verbose::Bool = true)

Full pipeline: extract points → compute distances → assemble covariance 
→ Cholesky factor → generate realizations.

Set `verbose = false` to suppress the step-by-step console report.

Returns: SCRFResult containing points, realizations, cached L, D, C, and config.

# Example
```julia
geom = extract_particle_centroids(coords, diameters)
config = SCRFConfig(ExponentialCovariance(1.0, 1.937))
result = generate_scrf(geom, config; N_real=100)
```
"""
function generate_scrf(geom::LDPMGeometry, config::SCRFConfig;
                        N_real::Int = 1,
                        μ::Union{Vector{Float64}, Nothing} = nothing,
                        verbose::Bool = true)
    N_real >= 1 || throw(ArgumentError("N_real must be ≥ 1 (got $N_real)"))

    # Set random seed if specified
    if config.seed !== nothing
        rng = Random.MersenneTwister(config.seed)
    else
        rng = Random.default_rng()
    end

    # Step 1: Get evaluation points
    points = get_evaluation_points(geom, config.extraction_level)
    N = size(points, 1)
    verbose && println("Step 1: Extracted $N evaluation points (level = $(config.extraction_level))")

    # Step 2: Compute pairwise distance matrix
    verbose && println("Step 2: Computing $(N)×$(N) distance matrix...")
    D = compute_distance_matrix(points;
                                 use_geodesic = config.use_geodesic,
                                 domain_min = geom.domain_min,
                                 domain_max = geom.domain_max)
    if verbose && any(D .> 0)
        println("  Distance range: [$(round(minimum(D[D .> 0]), digits=4)), $(round(maximum(D), digits=4))] mm")
    end

    # Step 3: Assemble covariance matrix
    verbose && println("Step 3: Assembling covariance matrix...")
    C = assemble_covariance_matrix(D, config.covariance; nugget = config.nugget)
    verbose && println("  Covariance range: [$(round(minimum(C), digits=6)), $(round(maximum(C), digits=6))]")

    # Step 4: Cholesky factorization
    verbose && println("Step 4: Computing Cholesky factorization (N=$N)...")
    t_start = time()
    L = cholesky_factor(C)
    t_chol = time() - t_start
    verbose && println("  Cholesky factorization completed in $(round(t_chol, digits=4)) seconds")

    # Step 5: Generate realizations
    μ_vec = μ === nothing ? zeros(N) : μ
    length(μ_vec) == N ||
        throw(DimensionMismatch("μ has length $(length(μ_vec)), expected $N"))

    verbose && println("Step 5: Generating $N_real realization(s)...")
    t_start = time()
    realizations = cholesky_generate_batch(L, N_real; μ = μ_vec, rng = rng)
    t_gen = time() - t_start

    if verbose
        println("  Generated $N_real realization(s) in $(round(t_gen, digits=4)) seconds")
        if N_real > 1
            println("  Per-realization cost: $(round(t_gen/N_real * 1000, digits=2)) ms")
        end
        r1 = realizations[1]
        println("  Realization 1 stats: mean=$(round(mean(r1), digits=4)), std=$(round(std(r1), digits=4)), range=[$(round(minimum(r1), digits=3)), $(round(maximum(r1), digits=3))]")
    end

    return SCRFResult(points, realizations, L, D, C, config)
end

# ============================================================================
#  Non-Gaussian transformation
# ============================================================================

"""
    transform_to_lognormal(G::Vector{Float64}, μ_ln::Float64, σ_ln::Float64)

Transform a standard Gaussian field G ~ N(0,1) to lognormal via:
    H(x) = exp(μ_ln + σ_ln * G(x))

Returns: Vector{Float64}
"""
function transform_to_lognormal(G::Vector{Float64}, μ_ln::Float64, σ_ln::Float64)
    return exp.(μ_ln .+ σ_ln .* G)
end

"""
    transform_to_weibull(G::Vector{Float64}, shape::Float64, scale::Float64)

Transform a standard Gaussian field to Weibull distribution via CDF inversion:
    H(x) = scale * (-log(1 - Φ(G(x))))^(1/shape)

where Φ(x) = ½[1 + erf(x/√2)] is the standard normal CDF.

Returns: Vector{Float64}
"""
function transform_to_weibull(G::Vector{Float64}, shape::Float64, scale::Float64)
    # Standard normal CDF approximation
    Φ(x) = 0.5 * (1.0 + erf(x / sqrt(2.0)))
    H = similar(G)
    for i in eachindex(G)
        u = Φ(G[i])
        u = clamp(u, 1e-15, 1.0 - 1e-15)  # avoid log(0)
        H[i] = scale * (-log(1.0 - u))^(1.0 / shape)
    end
    return H
end
