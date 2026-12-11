# ============================================================================
#  point_extraction.jl — Module 1: Geometry Ingestion & Point Extraction
# ============================================================================

"""
    extract_particle_centroids(filepath::String; delimiter=',', header=true)

Read particle centroid coordinates from a CSV/text file.
Expected columns: x, y, z (and optionally diameter as 4th column).

Returns an `LDPMGeometry` object.
"""
function extract_particle_centroids(filepath::String;
                                     delimiter::Char = ',',
                                     header::Bool = true)
    raw = readdlm(filepath, delimiter)
    if header
        raw = raw[2:end, :]  # skip header row
    end

    # Convert to Float64
    coords = Float64.(raw[:, 1:3])
    N = size(coords, 1)

    # Diameter column if present
    if size(raw, 2) >= 4
        diameters = Float64.(raw[:, 4])
    else
        diameters = zeros(N)  # unknown diameters
    end

    println("  Extracted $N particle centroids from: $filepath")
    return LDPMGeometry(coords, diameters)
end

"""
    extract_particle_centroids(coords::Matrix{Float64}, diameters::Vector{Float64})

Create LDPMGeometry directly from coordinate array and diameter vector.
"""
function extract_particle_centroids(coords::Matrix{Float64},
                                     diameters::Vector{Float64})
    N = size(coords, 1)
    println("  Created geometry with $N particle centroids.")
    return LDPMGeometry(coords, diameters)
end

"""
    extract_particle_centroids(coords::Matrix{Float64})

Create LDPMGeometry from coordinates only (no diameters).
"""
function extract_particle_centroids(coords::Matrix{Float64})
    N = size(coords, 1)
    return extract_particle_centroids(coords, zeros(N))
end

"""
    set_facet_data!(geom::LDPMGeometry, connectivity::Matrix{Int})

Add facet connectivity to an existing LDPMGeometry.
Computes facet centroids as the midpoint of the two connected particles.

connectivity: M×2 matrix where each row is (particle_i, particle_j).
"""
function set_facet_data!(geom::LDPMGeometry, connectivity::Matrix{Int})
    M = size(connectivity, 1)
    centroids = zeros(M, 3)
    for f in 1:M
        i = connectivity[f, 1]
        j = connectivity[f, 2]
        centroids[f, :] = 0.5 .* (geom.particle_coords[i, :] .+ geom.particle_coords[j, :])
    end
    geom.facet_connectivity = connectivity
    geom.facet_centroids = centroids
    geom.n_facets = M
    println("  Added $M facets to geometry.")
    return nothing
end

"""
    get_evaluation_points(geom::LDPMGeometry, level::Symbol)

Return the N×3 matrix of evaluation points based on extraction level.
- `:particle` → particle centroids
- `:facet` → facet centroids (requires facet data to be set)
"""
function get_evaluation_points(geom::LDPMGeometry, level::Symbol)
    if level == :particle
        return geom.particle_coords
    elseif level == :facet
        if geom.n_facets == 0
            error("Facet data not set. Call set_facet_data!() first.")
        end
        return geom.facet_centroids
    else
        error("Unknown extraction level: $level. Use :particle or :facet.")
    end
end

# ============================================================================
#  Distance computation
# ============================================================================

"""
    compute_distance_matrix(points::Matrix{Float64}; 
                            use_geodesic=false, 
                            domain_min=nothing, 
                            domain_max=nothing)

Compute the N×N symmetric pairwise distance matrix.

If `use_geodesic=false`, uses Euclidean distance.
If `use_geodesic=true`, checks whether each segment stays inside the box
`[domain_min, domain_max]` and applies a detour penalty when it does not.

!!! note "Experimental"
    The domain is currently an axis-aligned box. When the box is the bounding
    box of the points themselves (the default in `generate_scrf`), every segment
    lies inside it, so the result equals the Euclidean distance. True geodesic
    distances on non-convex domains (notches, voids) are future work.

Returns: N×N Matrix{Float64}
"""
function compute_distance_matrix(points::Matrix{Float64};
                                  use_geodesic::Bool = false,
                                  domain_min::Union{Vector{Float64}, Nothing} = nothing,
                                  domain_max::Union{Vector{Float64}, Nothing} = nothing)
    N = size(points, 1)
    D = zeros(N, N)

    for i in 1:N
        for j in (i+1):N
            p1 = points[i, :]
            p2 = points[j, :]
            d_euclidean = norm(p1 - p2)

            if use_geodesic && domain_min !== nothing && domain_max !== nothing
                if !is_line_inside_box(p1, p2, domain_min, domain_max)
                    # Path exits domain — apply geodesic penalty
                    # Simple two-segment detour via nearest boundary point
                    d_geodesic = geodesic_detour_distance(p1, p2, domain_min, domain_max)
                    D[i, j] = d_geodesic
                else
                    D[i, j] = d_euclidean
                end
            else
                D[i, j] = d_euclidean
            end

            D[j, i] = D[i, j]
        end
    end

    return D
end

"""
    is_line_inside_box(p1, p2, domain_min, domain_max)

Check whether the straight line segment from p1 to p2 stays entirely 
within the rectangular bounding box defined by domain_min and domain_max.

For convex rectangular domains, this is always true if both endpoints 
are inside the box. For non-convex domains with internal voids, this 
function would need to be extended with a proper ray-casting algorithm 
against the actual domain boundary mesh.

Returns: Bool
"""
function is_line_inside_box(p1::Vector{Float64}, p2::Vector{Float64},
                             domain_min::Vector{Float64}, domain_max::Vector{Float64})
    # For a simple convex box, check if both endpoints are inside
    for d in 1:length(p1)
        if p1[d] < domain_min[d] || p1[d] > domain_max[d]
            return false
        end
        if p2[d] < domain_min[d] || p2[d] > domain_max[d]
            return false
        end
    end
    # For convex domains, if both endpoints are inside, the line is inside
    return true
end

"""
    geodesic_detour_distance(p1, p2, domain_min, domain_max)

Compute an approximate geodesic distance for paths that exit the domain.
Uses a simple two-segment detour via the nearest domain boundary point.

This is a placeholder for more sophisticated geodesic computation
(e.g., heat method of Crane et al., 2013, or graph-based shortest path).
"""
function geodesic_detour_distance(p1::Vector{Float64}, p2::Vector{Float64},
                                   domain_min::Vector{Float64},
                                   domain_max::Vector{Float64})
    # Simple penalty: multiply Euclidean distance by a factor > 1
    # More sophisticated: find shortest path along domain boundary
    d_euclidean = norm(p1 - p2)

    # Find the midpoint and check which dimension exits the domain
    midpoint = 0.5 .* (p1 .+ p2)
    penalty = 1.0
    for d in 1:length(midpoint)
        if midpoint[d] < domain_min[d] || midpoint[d] > domain_max[d]
            # Path exits domain in this dimension — apply penalty
            penalty = max(penalty, 1.5)  # conservative multiplier
        end
    end

    return d_euclidean * penalty
end

"""
    compute_distance_matrix(geom::LDPMGeometry, config::SCRFConfig)

Convenience method: compute distance matrix using geometry and config.
"""
function compute_distance_matrix(geom::LDPMGeometry, config::SCRFConfig)
    points = get_evaluation_points(geom, config.extraction_level)
    return compute_distance_matrix(points;
                                    use_geodesic = config.use_geodesic,
                                    domain_min = geom.domain_min,
                                    domain_max = geom.domain_max)
end
