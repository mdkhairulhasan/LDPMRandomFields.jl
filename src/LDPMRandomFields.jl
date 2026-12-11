"""
    LDPMRandomFields

Generate spatially correlated random fields (SCRFs) at the irregular, scattered
particle positions encountered in Lattice Discrete Particle Model (LDPM)
simulations, and map them to material properties on lattice facets.

The package provides a four-stage pipeline:
1. Geometry ingestion & point extraction
2. Covariance assembly & Cholesky field generation
3. Field-to-entity mapping
4. Correlation structure validation

Fields are generated with an exact dense Cholesky factorization of the
covariance matrix, so they can be evaluated at arbitrary scattered points
(particle or facet centroids) rather than on a regular grid.

Author: Md Khairul Hasan (mdkhairul.hasan@ucf.edu)
"""
module LDPMRandomFields

using LinearAlgebra
using Statistics
using Random
using DelimitedFiles
using SpecialFunctions: erf, besselk, gamma

# ============================================================================
#  PART 1: Core Types and Data Structures
# ============================================================================
include("types.jl")

# ============================================================================
#  PART 2: Module 1 — Point Extraction from LDPM Geometry
# ============================================================================
include("point_extraction.jl")

# ============================================================================
#  PART 3: Module 2 — Covariance Assembly & Cholesky Field Generation
# ============================================================================
include("field_generation.jl")

# ============================================================================
#  PART 4: Module 3 — Field-to-Entity Mapping
# ============================================================================
include("entity_mapping.jl")

# ============================================================================
#  PART 5: Module 4 — Validation
# ============================================================================
include("validation.jl")

# Exports — Types
export AbstractCovarianceModel, ExponentialCovariance, GaussianCovariance, MaternCovariance
export LDPMGeometry, SCRFConfig, SCRFResult, PropertyAssignment, ValidationResult

# Exports — Module 1: Point Extraction
export extract_particle_centroids, set_facet_data!, get_evaluation_points
export compute_distance_matrix, is_line_inside_box

# Exports — Module 2: Field Generation
export evaluate, assemble_covariance_matrix, cholesky_factor
export cholesky_generate, cholesky_generate_batch, generate_scrf
export transform_to_lognormal, transform_to_weibull

# Exports — Module 3: Entity Mapping
export map_to_facets, scale_to_property, scale_to_property_lognormal
export scale_to_property_bounded, assign_properties
export write_property_file, write_batch_property_files

# Exports — Module 4: Validation
export validate_covariance, compute_morans_I, compute_morans_I_correlogram
export validate_morans_I, validate_marginals, compute_semivariogram
export run_full_validation

end # module
