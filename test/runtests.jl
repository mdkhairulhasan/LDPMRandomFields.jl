using LDPMRandomFields
using Test
using LinearAlgebra
using Random
using Statistics
using DelimitedFiles

# Random particle cloud in a box with k-nearest-neighbour "facets".
function synthetic_geometry(; N = 80, box = (10.0, 10.0, 10.0), k = 6, seed = 1)
    rng = MersenneTwister(seed)
    coords = hcat(box[1] .* rand(rng, N), box[2] .* rand(rng, N), box[3] .* rand(rng, N))
    diameters = 1.0 .+ 2.0 .* rand(rng, N)
    geom = extract_particle_centroids(coords, diameters)
    pairs = Tuple{Int,Int}[]
    for i in 1:N
        d = [norm(coords[i, :] - coords[j, :]) for j in 1:N]
        d[i] = Inf
        for j in sortperm(d)[1:k]
            i < j && push!(pairs, (i, j))
        end
    end
    set_facet_data!(geom, hcat(first.(pairs), last.(pairs)))
    return geom
end

@testset "LDPMRandomFields.jl" begin

    @testset "Covariance models" begin
        e = ExponentialCovariance(2.0, 1.5)
        @test evaluate(e, 0.0) ≈ 2.0
        @test evaluate(e, 1.5) ≈ 2.0 * exp(-1)

        g = GaussianCovariance(1.0, 2.0)
        @test evaluate(g, 2.0) ≈ exp(-1)

        # Matérn ν = 1/2 is the exponential model
        @test evaluate(MaternCovariance(1.0, 1.5, 0.5), 0.7) ≈
              evaluate(ExponentialCovariance(1.0, 1.5), 0.7)

        # General (Bessel) branch agrees with the ν = 3/2 closed form
        for r in (0.1, 0.5, 1.0, 3.0)
            @test isapprox(evaluate(MaternCovariance(1.0, 1.0, 1.5 + 1e-7), r),
                           evaluate(MaternCovariance(1.0, 1.0, 1.5), r); rtol = 1e-5)
        end

        # General branch: C(0⁺) → σ², positive and decreasing
        m = MaternCovariance(1.0, 2.0, 0.8)
        @test isapprox(evaluate(m, 1e-8), 1.0; atol = 1e-6)
        vals = [evaluate(m, r) for r in 0.0:0.5:10.0]
        @test all(diff(vals) .< 0)
        @test all(vals .> 0)
    end

    @testset "Geometry and distances" begin
        coords = [0.0 0.0 0.0; 3.0 4.0 0.0; 0.0 0.0 2.0]
        geom = extract_particle_centroids(coords)
        @test geom.n_particles == 3
        @test geom.domain_min == [0.0, 0.0, 0.0]
        @test geom.domain_max == [3.0, 4.0, 2.0]
        @test_throws ErrorException get_evaluation_points(geom, :facet)
        @test_throws ErrorException get_evaluation_points(geom, :tetrahedral)

        set_facet_data!(geom, [1 2; 2 3])
        @test geom.n_facets == 2
        @test geom.facet_centroids[1, :] ≈ [1.5, 2.0, 0.0]
        @test get_evaluation_points(geom, :facet) === geom.facet_centroids

        D = compute_distance_matrix(coords)
        @test D ≈ D'
        @test all(diag(D) .== 0)
        @test D[1, 2] ≈ 5.0
        @test D[1, 3] ≈ 2.0

        # With the points' own bounding box, the geodesic option equals Euclidean
        Dg = compute_distance_matrix(coords; use_geodesic = true,
                                     domain_min = geom.domain_min,
                                     domain_max = geom.domain_max)
        @test Dg ≈ D
        @test is_line_inside_box([0.0, 0, 0], [1.0, 1, 1], [0.0, 0, 0], [2.0, 2, 2])
        @test !is_line_inside_box([0.0, 0, 0], [3.0, 1, 1], [0.0, 0, 0], [2.0, 2, 2])
    end

    @testset "File ingestion" begin
        mktempdir() do dir
            path = joinpath(dir, "particles.csv")
            open(path, "w") do io
                println(io, "x,y,z,d")
                println(io, "0.0,0.0,0.0,1.5")
                println(io, "1.0,2.0,3.0,2.5")
            end
            geom = extract_particle_centroids(path)
            @test geom.n_particles == 2
            @test geom.particle_coords[2, :] ≈ [1.0, 2.0, 3.0]
            @test geom.particle_diameters ≈ [1.5, 2.5]
        end
    end

    @testset "Covariance assembly and Cholesky" begin
        geom = synthetic_geometry(N = 50)
        D = compute_distance_matrix(geom.particle_coords)
        C = assemble_covariance_matrix(D, ExponentialCovariance(1.0, 2.0); nugget = 1e-10)
        @test issymmetric(C)
        @test all(diag(C) .≈ 1.0 + 1e-10)

        L = cholesky_factor(C)
        @test L isa LowerTriangular
        @test L * L' ≈ C

        y = cholesky_generate(L; rng = MersenneTwister(7))
        @test length(y) == 50
        batch = cholesky_generate_batch(L, 5; μ = fill(3.0, 50), rng = MersenneTwister(7))
        @test length(batch) == 5
        @test all(length.(batch) .== 50)
        @test batch[1] ≈ y .+ 3.0          # same seed, shifted mean
    end

    @testset "generate_scrf pipeline" begin
        geom = synthetic_geometry(N = 60)
        cfg = SCRFConfig(ExponentialCovariance(1.0, 2.0); seed = 42)
        @test cfg.extraction_level == :particle
        @test cfg.use_geodesic == false
        @test cfg.nugget == 1e-10

        r1 = generate_scrf(geom, cfg; N_real = 3, verbose = false)
        r2 = generate_scrf(geom, cfg; N_real = 3, verbose = false)
        @test r1 isa SCRFResult
        @test length(r1.realizations) == 3
        @test r1.realizations == r2.realizations    # reproducible with a seed
        @test size(r1.points) == (60, 3)
        @test r1.L * r1.L' ≈ r1.covariance_matrix

        r3 = generate_scrf(geom, cfg; N_real = 1, μ = fill(5.0, 60), verbose = false)
        @test r3.realizations[1] ≈ r1.realizations[1] .+ 5.0

        @test_throws ArgumentError generate_scrf(geom, cfg; N_real = 0, verbose = false)
        @test_throws DimensionMismatch generate_scrf(geom, cfg; μ = zeros(3), verbose = false)

        fv = map_to_facets(r1, geom; realization_idx = 2, method = :min)
        @test length(fv) == geom.n_facets

        # Verbose path runs without error
        @test generate_scrf(geom, cfg; N_real = 2) isa SCRFResult

        # Facet-level extraction
        cfg_f = SCRFConfig(ExponentialCovariance(1.0, 2.0); extraction_level = :facet, seed = 1)
        rf = generate_scrf(geom, cfg_f; N_real = 2, verbose = false)
        @test length(rf.realizations[1]) == geom.n_facets
        @test map_to_facets(rf, geom) == rf.realizations[1]
    end

    @testset "Statistical correctness" begin
        geom = synthetic_geometry(N = 80, seed = 3)
        λ = 2.0
        res = generate_scrf(geom, SCRFConfig(ExponentialCovariance(1.0, λ); seed = 2024);
                            N_real = 3000, verbose = false)

        vr = validate_covariance(res; n_bins = 12, max_dist = 6.0, verbose = false)
        @test vr isa ValidationResult
        ok = vr.counts .>= 20
        @test count(ok) >= 8
        @test maximum(abs.(vr.empirical_cov[ok] .- vr.theoretical_cov[ok])) < 0.08
        @test abs(vr.ensemble_mean) < 0.05
        @test abs(vr.ensemble_var - 1.0) < 0.06

        pm, pv, flags = validate_marginals(res; verbose = false, tolerance = 0.2)
        @test length(flags) == 80
        @test count(flags) == 0

        bc, γe, γt, cnt = compute_semivariogram(res; n_bins = 12, max_dist = 6.0)
        okg = cnt .>= 20
        @test maximum(abs.(γe[okg] .- γt[okg])) < 0.1
    end

    @testset "Moran's I" begin
        geom = synthetic_geometry(N = 120, seed = 5)
        corr = generate_scrf(geom, SCRFConfig(ExponentialCovariance(1.0, 3.0); seed = 11);
                             N_real = 200, verbose = false)
        lags, Imean, Istd, Iall = validate_morans_I(corr; lags = [0.75, 2.0, 7.0], verbose = false)
        @test size(Iall) == (200, 3)
        @test Imean[1] > Imean[2] > Imean[3]
        @test Imean[1] > 0.3

        white = generate_scrf(geom, SCRFConfig(ExponentialCovariance(1.0, 1e-3); seed = 12);
                              N_real = 200, verbose = false)
        _, Iw, _, _ = validate_morans_I(white; lags = [2.0, 4.0], verbose = false)
        @test all(abs.(Iw) .< 0.1)

        lg, Iv = compute_morans_I_correlogram(corr.realizations[1], corr.distance_matrix; n_lags = 5)
        @test length(lg) == length(Iv) == 5
        @test compute_morans_I(fill(1.0, 120), corr.distance_matrix, 1.0) == 0.0
    end

    @testset "Entity mapping and scaling" begin
        field = [1.0, 3.0, -2.0]
        conn = [1 2; 2 3]
        @test map_to_facets(field, conn) ≈ [2.0, 0.5]
        @test map_to_facets(field, conn; method = :min) == [1.0, -2.0]
        @test map_to_facets(field, conn; method = :max) == [3.0, 3.0]
        @test map_to_facets(field, conn; method = :geometric) ≈ [sqrt(3.0), 0.5]
        @test_throws ErrorException map_to_facets(field, conn; method = :median)

        H = [-1.0, 0.0, 2.0]
        @test scale_to_property(H, 5.5, 0.1) ≈ [4.95, 5.5, 6.6]
        @test scale_to_property_bounded(H, 5.5, 1.0; lower = 0.0, upper = 10.0) ≈ [0.0, 5.5, 10.0]

        G = randn(MersenneTwister(99), 200_000)
        X = scale_to_property_lognormal(G, 5.5, 0.825)
        @test all(X .> 0)
        @test isapprox(mean(X), 5.5; rtol = 0.01)
        @test isapprox(std(X), 0.825; rtol = 0.03)
        @test transform_to_lognormal([0.0], 1.0, 0.5) ≈ [exp(1.0)]

        W = transform_to_weibull([0.0, -1.0, 1.0], 2.0, 3.0)
        @test W[1] ≈ 3.0 * sqrt(log(2.0))         # median of Weibull(k=2, s=3)
        @test W[2] < W[1] < W[3]
        Wbig = transform_to_weibull(G, 2.0, 3.0)
        @test isapprox(mean(Wbig), 3.0 * sqrt(π) / 2; rtol = 0.01)   # s·Γ(1 + 1/k)

        props = [("sigma_t", 5.5, 0.15), ("G_t", 0.07, 0.20)]
        a = assign_properties([0.0, 1.0, -1.0], conn, props)
        @test length(a) == 2
        @test a[1] isa PropertyAssignment
        @test a[1].name == "sigma_t"
        @test a[1].values ≈ 5.5 .* (1 .+ 0.15 .* [0.5, 0.0])
    end

    @testset "Output files" begin
        mktempdir() do dir
            conn = [1 2; 2 3]
            props = [("sigma_t", 5.5, 0.15), ("G_t", 0.07, 0.20)]
            a = assign_properties([0.0, 1.0, -1.0], conn, props)

            f = joinpath(dir, "props.csv")
            write_property_file(f, a)
            data, header = readdlm(f, ','; header = true)
            @test vec(header) == ["facet_index", "sigma_t", "G_t"]
            @test size(data) == (2, 3)
            @test data[:, 2] ≈ round.(a[1].values, digits = 6)

            f2 = joinpath(dir, "raw.csv")
            write_property_file(f2, [0.1, 0.2]; property_name = "H")
            d2, h2 = readdlm(f2, ','; header = true)
            @test vec(h2) == ["facet_index", "H"]
            @test d2[:, 2] ≈ [0.1, 0.2]

            geom = synthetic_geometry(N = 30)
            res = generate_scrf(geom, SCRFConfig(ExponentialCovariance(1.0, 2.0); seed = 3);
                                N_real = 3, verbose = false)
            outdir = joinpath(dir, "batch")
            write_batch_property_files(outdir, res, geom, props)
            @test sort(readdir(outdir)) ==
                  ["realization_001.csv", "realization_002.csv", "realization_003.csv"]
        end
    end

    @testset "Full validation report" begin
        geom = synthetic_geometry(N = 40)
        res = generate_scrf(geom, SCRFConfig(ExponentialCovariance(1.0, 2.0); seed = 8);
                            N_real = 50, verbose = false)
        cr, mr, gr = run_full_validation(res; verbose = true)
        @test cr isa ValidationResult
        @test length(mr) == 4
        @test length(gr) == 3
    end
end
