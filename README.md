# LDPMRandomFields.jl

[![CI](https://github.com/<your-username>/LDPMRandomFields.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/<your-username>/LDPMRandomFields.jl/actions/workflows/CI.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Spatially correlated random fields (SCRFs) for Lattice Discrete Particle Models (LDPM) and other particle-based fracture models.**

Material properties of quasi-brittle materials (concrete, rock, ceramics) vary in space, and nearby points are statistically related. LDPMRandomFields.jl generates Gaussian random fields directly at the scattered particle or facet positions produced by LDPM preprocessing, with no regular grid. It maps the fields to facet-level material properties such as tensile strength, shear strength and fracture energy, writes solver-ready CSV files, and checks that the generated fields carry the intended correlation structure.

Fields are drawn with an exact dense Cholesky factorization of the covariance matrix (the same method as the `Cholesky` generator in [GaussianRandomFields.jl](https://github.com/PieterjanRobbe/GaussianRandomFields.jl)), implemented on Julia's `LinearAlgebra` so the package has a single small external dependency (SpecialFunctions.jl).

## Pipeline

| Stage | What it does | Key functions |
|---|---|---|
| 1. Point extraction | Reads particle centroids (CSV or arrays), attaches facet connectivity, computes pairwise distances | `extract_particle_centroids`, `set_facet_data!`, `compute_distance_matrix` |
| 2. Field generation | Assembles the covariance matrix, factorizes it once, then draws any number of realizations | `generate_scrf`, `cholesky_factor`, `cholesky_generate_batch` |
| 3. Entity mapping | Particle values → facet values, scaling to physical properties, CSV output | `map_to_facets`, `assign_properties`, `write_batch_property_files` |
| 4. Validation | Empirical vs. prescribed covariance, Moran's I correlogram, semivariogram, marginal checks | `run_full_validation` |

## Installation

Requires Julia 1.10 or newer.

```julia
using Pkg
Pkg.add(url = "https://github.com/<your-username>/LDPMRandomFields.jl")
```

For development, clone the repository and instantiate it:

```bash
git clone https://github.com/<your-username>/LDPMRandomFields.jl
cd LDPMRandomFields.jl
julia --project=. -e "using Pkg; Pkg.instantiate()"
```

## Quick start

```julia
using LDPMRandomFields

# 1. Geometry from LDPM preprocessing output
#    coords: N×3 particle centroids (mm), diameters: length-N vector
#    connectivity: M×2 Int matrix, one row per facet (particle i, particle j)
geom = extract_particle_centroids(coords, diameters)
set_facet_data!(geom, connectivity)

# 2. 500 correlated realizations, exponential covariance with λ = 1.937 mm
config = SCRFConfig(ExponentialCovariance(1.0, 1.937); seed = 42)
result = generate_scrf(geom, config; N_real = 500)

# 3. Realization 1 → facets → tensile strength (mean 5.5 MPa, CV 15 %)
facet_field = map_to_facets(result, geom; realization_idx = 1, method = :mean)
sigma_t     = scale_to_property(facet_field, 5.5, 0.15)

# Several properties at once, one CSV per realization for Monte Carlo runs
props = [("sigma_t", 5.5, 0.15), ("sigma_s", 16.5, 0.15), ("G_t", 0.07, 0.20)]
write_batch_property_files("output/realizations", result, geom, props)

# 4. Check the ensemble
run_full_validation(result)
```

Particle centroids can also be read from a file with columns `x, y, z[, diameter]`:

```julia
geom = extract_particle_centroids("particles.csv"; delimiter = ',', header = true)
```

## Examples and figures

| File | Purpose | Run from the repository root |
|---|---|---|
| `examples/example_basic.jl` | Correlated vs. uncorrelated field and a quick covariance check (300 particles, 50×50×100 mm³) | `julia --project=. examples/example_basic.jl` |
| `examples/example_full_pipeline.jl` | All four stages; writes `output/properties_single.csv` and `output/raw_field.csv` | `julia --project=. examples/example_full_pipeline.jl` |
| `scripts/generate_figures.jl` | Reproduces the five validation figures (300 particles, 10×10×20 mm³) into `output/figures/` | `julia scripts/generate_figures.jl` |

The figure script uses its own environment in `scripts/` (it adds Plots.jl), so plotting packages are not dependencies of the library. The first run installs them automatically.

## API overview

**Covariance models** (all `<: AbstractCovarianceModel`; evaluate with `evaluate(model, r)`)

| Model | C(r) |
|---|---|
| `ExponentialCovariance(σ², λ)` | σ² exp(−r/λ) |
| `GaussianCovariance(σ², λ)` | σ² exp(−r²/λ²) |
| `MaternCovariance(σ², λ, ν)` | σ² 2^(1−ν)/Γ(ν) · z^ν K_ν(z), z = √(2ν) r/λ (closed forms for ν = 0.5, 1.5, 2.5) |

**Configuration and results**

- `SCRFConfig(cov; extraction_level = :particle, use_geodesic = false, nugget = 1e-10, seed = nothing)`. `extraction_level` is `:particle` or `:facet`.
- `SCRFResult` fields: `points`, `realizations` (vector of field vectors), `L` (cached Cholesky factor), `distance_matrix`, `covariance_matrix`, `config`.
- `LDPMGeometry` fields: `particle_coords`, `particle_diameters`, `facet_connectivity`, `facet_centroids`, `domain_min`, `domain_max`, `n_particles`, `n_facets`.

**Stage 1: point extraction**

- `extract_particle_centroids(coords[, diameters])` or `extract_particle_centroids(filepath; delimiter, header)`
- `set_facet_data!(geom, connectivity)`: facet centroids are the midpoints of the two particles
- `get_evaluation_points(geom, level)`
- `compute_distance_matrix(points; use_geodesic, domain_min, domain_max)` or `compute_distance_matrix(geom, config)`

**Stage 2: field generation**

- `generate_scrf(geom, config; N_real = 1, μ = nothing, verbose = true)`: full pipeline
- `assemble_covariance_matrix(D, cov; nugget)`, `cholesky_factor(C)`
- `cholesky_generate(L[, μ]; rng)`, `cholesky_generate_batch(L, N_real; μ, rng)`
- `transform_to_lognormal(G, μ_ln, σ_ln)`, `transform_to_weibull(G, shape, scale)`: marginal (translation-field) transforms

**Stage 3: entity mapping**

- `map_to_facets(field, connectivity; method = :mean)` or `map_to_facets(result, geom; realization_idx = 1, method = :mean)`. Methods: `:mean`, `:geometric`, `:min` (weakest link), `:max`.
- `scale_to_property(field, μ, CV)`: μ(1 + CV·H)
- `scale_to_property_lognormal(field, μ_phys, σ_phys)`: strictly positive, with the given physical mean and standard deviation
- `scale_to_property_bounded(field, μ, CV; lower = 0.0, upper = Inf)`
- `assign_properties(field, connectivity, properties; mapping_method = :mean)`, where `properties` is a vector of `(name, mean, CV)` tuples
- `write_property_file(path, assignments)`, `write_property_file(path, values; property_name = "H")`
- `write_batch_property_files(dir, result, geom, properties; mapping_method = :mean, prefix = "realization")`

Output CSV format:

```
facet_index,sigma_t,sigma_s,G_t
1,5.312,15.937,0.068
...
```

**Stage 4: validation**

- `validate_covariance(result; n_bins = 20, max_dist, verbose)` → `ValidationResult`
- `compute_morans_I(field, D, lag; bandwidth)`, `compute_morans_I_correlogram(field, D; lags, n_lags, max_lag)`
- `validate_morans_I(result; lags, n_lags, max_lag, verbose)` → `(lags, I_mean, I_std, I_all)`
- `validate_marginals(result; tolerance = 0.2, verbose)` → `(point_means, point_vars, flags)`
- `compute_semivariogram(result; n_bins, max_dist)` → `(bin_centers, γ_empirical, γ_theoretical, counts)`
- `run_full_validation(result; verbose = true)`

## Choosing parameters

- **Correlation length λ.** It sets the spatial memory: points more than about 3λ apart are nearly uncorrelated. Fascetti et al. (2022) estimated λ = 1.937 mm for pervious concrete from Moran's I correlograms of specimen cross-sections.
- **Variance.** Keep σ² = 1 for the raw field and apply `scale_to_property*` afterwards, so the spatial structure stays separate from the physical marginal statistics.
- **Nugget.** The default `1e-10` is enough for well-separated points. Increase it (e.g. `1e-8` to `1e-6`) if the Cholesky factorization fails for near-coincident points or smooth (Gaussian) kernels.

## Performance

The covariance assembly costs O(N²) and the Cholesky factorization O(N³). Both run once per `generate_scrf` call; each additional realization is one O(N²) matrix–vector product. Generate all realizations in a single call, or reuse `result.L` with `cholesky_generate_batch`. Dense Cholesky is practical up to roughly N ≈ 10⁴ points. Beyond that, extract at particle level rather than facet level, or use a hybrid Cholesky–kriging scheme (Brandenberg et al., 2022), which is not implemented here.

## Limitations

- **Domain-aware (geodesic) distance is experimental.** `use_geodesic = true` only checks segments against an axis-aligned box, and with the default bounding box every segment lies inside it, so distances are Euclidean. Correlation across notches, holes or voids is therefore not yet reduced.
- Facet values are derived from the two parent particles (or generated directly at facet midpoints with `extraction_level = :facet`). There is no ray-tracing through a porosity field.
- Moran's I and the binned covariance assume a second-order stationary field. Small specimens with large λ show boundary effects, which `validate_marginals` flags.

## Repository layout

```
LDPMRandomFields.jl/
├── Project.toml              package metadata and dependencies
├── src/
│   ├── LDPMRandomFields.jl   module definition and exports
│   ├── types.jl              covariance models, geometry, config and result types
│   ├── point_extraction.jl   stage 1
│   ├── field_generation.jl   stage 2
│   ├── entity_mapping.jl     stage 3
│   └── validation.jl         stage 4
├── test/runtests.jl          unit and statistical tests
├── examples/                 runnable examples
├── scripts/                  figure generation (separate environment with Plots.jl)
├── .github/workflows/CI.yml  tests on Linux and Windows, Julia 1.10 and latest
├── CITATION.cff
└── LICENSE
```

## Running the tests

```bash
julia --project=. -e "using Pkg; Pkg.test()"
```

The suite checks the covariance models (including the general Matérn branch against its closed form), distance and Cholesky correctness, seed reproducibility, the statistical accuracy of a 3,000-realization ensemble, Moran's I behaviour, the mapping and scaling functions, and the CSV output.

## Citation

If you use this package, please cite it (see `CITATION.cff`) together with the works it builds on:

- M. K. Hasan, *A General Method for Generating Spatially-Correlated Random Fields in Heterogeneous Material Domains*, course project report, COT 6571, University of Central Florida, 2026.
- A. Fascetti, S. Ichimaru, J. E. Bolander, Stochastic lattice discrete particle modeling of fracture in pervious concrete, *Computer-Aided Civil and Infrastructure Engineering* 37(14), 1788–1808, 2022. https://doi.org/10.1111/mice.12816
- G. Cusatis et al., Lattice Discrete Particle Model (LDPM) for failure behavior of concrete. I: Theory, *Cement and Concrete Composites* 33(9), 881–890, 2011.
- P. Robbe, GaussianRandomFields.jl: A Julia package to generate and sample from Gaussian random fields, *Journal of Open Source Software* 8(89), 5595, 2023. https://doi.org/10.21105/joss.05595

## Acknowledgments

Developed as the course project for COT 6571 (Mathematical Foundation for Modeling and Simulations) at the University of Central Florida, advised by Prof. Veeraraghava Raju Hasti.

## License

MIT. See [LICENSE](LICENSE).
