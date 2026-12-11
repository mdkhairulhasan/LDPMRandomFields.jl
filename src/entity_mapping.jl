# ============================================================================
#  entity_mapping.jl — Module 3: Field-to-Entity Mapping
#
#  Maps generated SCRF values at evaluation points (particle centroids)
#  to LDPM entities (facets), scales to physical property ranges,
#  and writes output files for the LDPM solver.
# ============================================================================

# ============================================================================
#  Facet mapping strategies
# ============================================================================

"""
    map_to_facets(field_at_particles::Vector{Float64},
                  connectivity::Matrix{Int};
                  method::Symbol = :mean)

Map field values from particle centroids to facets.

Each facet connects two particles (i, j). The facet value is derived from
the two parent particle values according to `method`:
- `:mean`       — arithmetic mean: (H_i + H_j) / 2
- `:geometric`  — geometric mean: sqrt(H_i * H_j)  (positive values only)
- `:min`        — weakest-link: min(H_i, H_j)
- `:max`        — strongest-link: max(H_i, H_j)

Returns: Vector{Float64} of length M (number of facets)
"""
function map_to_facets(field_at_particles::Vector{Float64},
                       connectivity::Matrix{Int};
                       method::Symbol = :mean)
    M = size(connectivity, 1)
    facet_values = zeros(M)

    for f in 1:M
        i = connectivity[f, 1]
        j = connectivity[f, 2]
        Hi = field_at_particles[i]
        Hj = field_at_particles[j]

        if method == :mean
            facet_values[f] = 0.5 * (Hi + Hj)
        elseif method == :geometric
            if Hi > 0 && Hj > 0
                facet_values[f] = sqrt(Hi * Hj)
            else
                facet_values[f] = 0.5 * (Hi + Hj)
            end
        elseif method == :min
            facet_values[f] = min(Hi, Hj)
        elseif method == :max
            facet_values[f] = max(Hi, Hj)
        else
            error("Unknown mapping method: $method. Use :mean, :geometric, :min, or :max.")
        end
    end

    return facet_values
end

"""
    map_to_facets(result::SCRFResult, geom::LDPMGeometry;
                  realization_idx::Int = 1, method::Symbol = :mean)

Convenience: map a specific realization from SCRFResult to facets.
"""
function map_to_facets(result::SCRFResult, geom::LDPMGeometry;
                       realization_idx::Int = 1,
                       method::Symbol = :mean)
    if geom.n_facets == 0
        error("No facet data. Call set_facet_data!() first.")
    end
    field = result.realizations[realization_idx]
    if result.config.extraction_level == :particle
        return map_to_facets(field, geom.facet_connectivity; method = method)
    elseif result.config.extraction_level == :facet
        return field  # already at facet level
    else
        error("Unsupported extraction level: $(result.config.extraction_level)")
    end
end

# ============================================================================
#  Scaling to physical properties
# ============================================================================

"""
    scale_to_property(field::Vector{Float64}, μ::Float64, CV::Float64)

Scale normalized Gaussian field H ~ N(0,1) to physical property:
    σ_t(x) = μ * (1 + CV * H(x))
"""
function scale_to_property(field::Vector{Float64}, μ::Float64, CV::Float64)
    return μ .* (1.0 .+ CV .* field)
end

"""
    scale_to_property_lognormal(field::Vector{Float64}, μ_phys::Float64, σ_phys::Float64)

Transform Gaussian field to lognormal with physical mean μ_phys and std σ_phys.
"""
function scale_to_property_lognormal(field::Vector{Float64},
                                      μ_phys::Float64, σ_phys::Float64)
    CV = σ_phys / μ_phys
    σ_ln2 = log(1.0 + CV^2)
    σ_ln = sqrt(σ_ln2)
    μ_ln = log(μ_phys) - 0.5 * σ_ln2
    return exp.(μ_ln .+ σ_ln .* field)
end

"""
    scale_to_property_bounded(field::Vector{Float64}, μ::Float64, CV::Float64;
                               lower=0.0, upper=Inf)

Scale with bounds clipping. Useful for properties that must stay positive.
"""
function scale_to_property_bounded(field::Vector{Float64}, μ::Float64, CV::Float64;
                                    lower::Float64 = 0.0, upper::Float64 = Inf)
    return clamp.(scale_to_property(field, μ, CV), lower, upper)
end

# ============================================================================
#  Multi-property assignment
# ============================================================================

"""
    PropertyAssignment

Container for a single material property at facets.
"""
struct PropertyAssignment
    name::String
    values::Vector{Float64}
    mean::Float64
    cv::Float64
end

"""
    assign_properties(field::Vector{Float64}, connectivity::Matrix{Int},
                      properties::Vector{Tuple{String, Float64, Float64}};
                      mapping_method::Symbol = :mean)

Assign multiple correlated properties from one SCRF realization.
`properties`: vector of (name, mean, CV) tuples. All derived from
the same Gaussian field, ensuring perfect spatial correlation.

Returns: Vector{PropertyAssignment}
"""
function assign_properties(field::Vector{Float64},
                            connectivity::Matrix{Int},
                            properties::Vector{Tuple{String, Float64, Float64}};
                            mapping_method::Symbol = :mean)
    facet_field = map_to_facets(field, connectivity; method = mapping_method)
    assignments = PropertyAssignment[]
    for (name, μ, cv) in properties
        vals = scale_to_property(facet_field, μ, cv)
        push!(assignments, PropertyAssignment(name, vals, μ, cv))
    end
    return assignments
end

# ============================================================================
#  Output formatting
# ============================================================================

"""
    write_property_file(filepath::String, assignments::Vector{PropertyAssignment})

Write facet properties to CSV. Columns: facet_index, prop1, prop2, ...
"""
function write_property_file(filepath::String,
                              assignments::Vector{PropertyAssignment})
    M = length(assignments[1].values)
    open(filepath, "w") do io
        header = "facet_index"
        for a in assignments
            header *= "," * a.name
        end
        println(io, header)
        for f in 1:M
            line = string(f)
            for a in assignments
                line *= "," * string(round(a.values[f], digits=6))
            end
            println(io, line)
        end
    end
    println("  Written $(length(assignments)) properties for $M facets to: $filepath")
end

"""
    write_property_file(filepath::String, facet_values::Vector{Float64};
                        property_name::String = "H")

Simple version: write a single property vector to CSV.
"""
function write_property_file(filepath::String, facet_values::Vector{Float64};
                              property_name::String = "H")
    M = length(facet_values)
    open(filepath, "w") do io
        println(io, "facet_index,$property_name")
        for f in 1:M
            println(io, "$f,$(round(facet_values[f], digits=6))")
        end
    end
    println("  Written '$property_name' for $M facets to: $filepath")
end

"""
    write_batch_property_files(dir::String, result::SCRFResult,
                                geom::LDPMGeometry,
                                properties::Vector{Tuple{String, Float64, Float64}};
                                mapping_method::Symbol = :mean,
                                prefix::String = "realization")

Write one property file per realization for Monte Carlo campaigns.
Files: {prefix}_001.csv, {prefix}_002.csv, etc.
"""
function write_batch_property_files(dir::String, result::SCRFResult,
                                     geom::LDPMGeometry,
                                     properties::Vector{Tuple{String, Float64, Float64}};
                                     mapping_method::Symbol = :mean,
                                     prefix::String = "realization")
    mkpath(dir)
    N_real = length(result.realizations)
    for k in 1:N_real
        field = result.realizations[k]
        assignments = assign_properties(field, geom.facet_connectivity,
                                         properties; mapping_method = mapping_method)
        fname = joinpath(dir, "$(prefix)_$(lpad(k, 3, '0')).csv")
        write_property_file(fname, assignments)
    end
    println("  Written $N_real realization files to: $dir/")
end
