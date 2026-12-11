# ============================================================================
#  types.jl — Core data structures for LDPMRandomFields
# ============================================================================

"""
    AbstractCovarianceModel

Base type for all covariance function models.
"""
abstract type AbstractCovarianceModel end

"""
    ExponentialCovariance(σ², λ)

Exponential covariance function: C(r) = σ² exp(-r/λ)

# Fields
- `σ²::Float64` — marginal variance
- `λ::Float64`  — correlation length (mm)
"""
struct ExponentialCovariance <: AbstractCovarianceModel
    σ²::Float64
    λ::Float64
end

"""
    GaussianCovariance(σ², λ)

Squared exponential covariance: C(r) = σ² exp(-r²/λ²)
"""
struct GaussianCovariance <: AbstractCovarianceModel
    σ²::Float64
    λ::Float64
end

"""
    MaternCovariance(σ², λ, ν)

Matérn covariance function with smoothness parameter ν.
Reduces to Exponential when ν = 0.5.
"""
struct MaternCovariance <: AbstractCovarianceModel
    σ²::Float64
    λ::Float64
    ν::Float64
end

"""
    evaluate(cov::AbstractCovarianceModel, r::Real)

Evaluate the covariance function at distance r.
"""
function evaluate(cov::ExponentialCovariance, r::Real)
    return cov.σ² * exp(-r / cov.λ)
end

function evaluate(cov::GaussianCovariance, r::Real)
    return cov.σ² * exp(-r^2 / cov.λ^2)
end

function evaluate(cov::MaternCovariance, r::Real)
    if r < 1e-14
        return cov.σ²
    end
    ν = cov.ν
    λ = cov.λ
    z = sqrt(2ν) * r / λ
    # Closed forms for the common half-integer cases
    if abs(ν - 0.5) < 1e-10
        return cov.σ² * exp(-z)
    elseif abs(ν - 1.5) < 1e-10
        return cov.σ² * (1 + z) * exp(-z)
    elseif abs(ν - 2.5) < 1e-10
        return cov.σ² * (1 + z + z^2 / 3) * exp(-z)
    else
        # General case: C(r) = σ² 2^(1-ν)/Γ(ν) z^ν K_ν(z),  z = √(2ν) r/λ
        return cov.σ² * 2^(1 - ν) / gamma(ν) * z^ν * besselk(ν, z)
    end
end

# ============================================================================
#  Geometry container
# ============================================================================

"""
    LDPMGeometry

Container for LDPM geometric data extracted from preprocessing output.

# Fields
- `particle_coords::Matrix{Float64}` — N×3 matrix of particle centroid (x,y,z)
- `particle_diameters::Vector{Float64}` — diameter of each particle (mm)
- `facet_connectivity::Matrix{Int}` — M×2 matrix, each row = (particle_i, particle_j)
- `facet_centroids::Matrix{Float64}` — M×3 matrix of facet centroid positions
- `domain_min::Vector{Float64}` — bounding box minimum corner [x,y,z]
- `domain_max::Vector{Float64}` — bounding box maximum corner [x,y,z]
- `n_particles::Int` — number of particles
- `n_facets::Int` — number of facets
"""
mutable struct LDPMGeometry
    particle_coords::Matrix{Float64}
    particle_diameters::Vector{Float64}
    facet_connectivity::Matrix{Int}
    facet_centroids::Matrix{Float64}
    domain_min::Vector{Float64}
    domain_max::Vector{Float64}
    n_particles::Int
    n_facets::Int
end

# Constructor with minimal input (particles only, no facets yet)
function LDPMGeometry(coords::Matrix{Float64}, diameters::Vector{Float64})
    N = size(coords, 1)
    dmin = vec(minimum(coords, dims=1))
    dmax = vec(maximum(coords, dims=1))
    return LDPMGeometry(
        coords, diameters,
        zeros(Int, 0, 2),        # empty facet connectivity
        zeros(Float64, 0, 3),    # empty facet centroids
        dmin, dmax,
        N, 0
    )
end

# ============================================================================
#  SCRF configuration
# ============================================================================

"""
    SCRFConfig

Configuration for spatially correlated random field generation.

# Fields
- `covariance::AbstractCovarianceModel` — covariance function specification
- `extraction_level::Symbol` — `:particle` or `:facet`
- `use_geodesic::Bool` — experimental domain-aware distance (see `compute_distance_matrix`)
- `nugget::Float64` — small diagonal perturbation for numerical stability
- `seed::Union{Int, Nothing}` — random seed (nothing = no fixed seed)
"""
struct SCRFConfig
    covariance::AbstractCovarianceModel
    extraction_level::Symbol
    use_geodesic::Bool
    nugget::Float64
    seed::Union{Int, Nothing}
end

# Default constructor
function SCRFConfig(cov::AbstractCovarianceModel;
                    extraction_level::Symbol = :particle,
                    use_geodesic::Bool = false,
                    nugget::Float64 = 1e-10,
                    seed::Union{Int, Nothing} = nothing)
    return SCRFConfig(cov, extraction_level, use_geodesic, nugget, seed)
end

# ============================================================================
#  Result container
# ============================================================================

"""
    SCRFResult

Container for generated SCRF realization(s).

# Fields
- `points::Matrix{Float64}` — N×3 evaluation points used
- `realizations::Vector{Vector{Float64}}` — list of field value vectors
- `L::LowerTriangular{Float64, Matrix{Float64}}` — cached Cholesky factor
- `distance_matrix::Matrix{Float64}` — cached pairwise distance matrix
- `covariance_matrix::Matrix{Float64}` — cached covariance matrix
- `config::SCRFConfig` — configuration used
"""
mutable struct SCRFResult
    points::Matrix{Float64}
    realizations::Vector{Vector{Float64}}
    L::LowerTriangular{Float64, Matrix{Float64}}
    distance_matrix::Matrix{Float64}
    covariance_matrix::Matrix{Float64}
    config::SCRFConfig
end
