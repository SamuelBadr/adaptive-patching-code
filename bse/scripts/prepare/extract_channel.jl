# Copy one channel r (Gamma_<r>, Phi_<r>) plus G and the root attributes of the dense parquet solution into a smaller
# file, slab by slab along ω (memory ≈ 0.5 GiB), for dense_to_bse.jl with CHANNEL=<r>.
#   julia --project=scripts scripts/prepare/extract_channel.jl DENSE.h5 OUT.h5 m
using HDF5
src, out, r = ARGS
h5open(src, "r") do f
    h5open(out, "w") do o
        for k in keys(attributes(f))
            attributes(o)[k] = read(attributes(f)[k])
        end
        for n in ("G_re", "G_im")
            o[n] = read(f, n)
        end
        for n in ("Gamma_$r", "Phi_$r")
            d = f[n]; N = size(d)
            od = create_dataset(o, n, eltype(d), N)
            for k in 1:64:N[3]
                od[:, :, k:k+63] = d[:, :, k:k+63]
            end
            println("$n done"); flush(stdout)
        end
    end
end
