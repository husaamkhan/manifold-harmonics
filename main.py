import argparse
import hashlib
import os
import tempfile

import geomproc
import numpy as np

uniform_laplacian = True
mesh = None

CACHE_DIR = os.path.join(tempfile.gettempdir(), "manifold_harmonics_cache")


def calculate_voronoi_areas():
    voronoi_areas = np.zeros(len(mesh.vertex))

    for face in mesh.face:
        vertices = mesh.vertex[face]

        edge_ij = vertices[1] - vertices[0]
        edge_ik = vertices[2] - vertices[0]
        edge_jk = vertices[2] - vertices[1]

        # Calculate squared edge lengths
        length_ij = np.dot(edge_ij, edge_ij)
        length_ik = np.dot(edge_ik, edge_ik)
        length_jk = np.dot(edge_jk, edge_jk)

        triangle_area = np.linalg.norm(np.cross(edge_ij, edge_ik)) / 2.0

        # Calculate the angles using the dot product
        cos_i = np.dot(edge_ij, edge_ik) / np.sqrt(length_ij * length_ik)
        cos_j = np.dot(-edge_ij, edge_jk) / np.sqrt(length_ij * length_jk)
        cos_k = np.dot(-edge_ik, -edge_jk) / np.sqrt(length_ik * length_jk)

        angles = np.arccos(np.clip([cos_i, cos_j, cos_k], -1.0, 1.0))

        if np.max(angles) >= np.pi / 2.0:
            obtuse_index = np.argmax(angles)

            for i, vertex_index in enumerate(face):
                if i == obtuse_index:
                    voronoi_areas[vertex_index] += triangle_area / 2.0
                else:
                    voronoi_areas[vertex_index] += triangle_area / 4.0

        else:
            cot_i = cos_i / np.sin(angles[0])
            cot_j = cos_j / np.sin(angles[1])
            cot_k = cos_k / np.sin(angles[2])

            voronoi_areas[face[0]] += (length_ij * cot_k + length_ik * cot_j) / 8.0

            voronoi_areas[face[1]] += (length_ij * cot_k + length_jk * cot_i) / 8.0

            voronoi_areas[face[2]] += (length_ik * cot_j + length_jk * cot_i) / 8.0

    return voronoi_areas


# Computes inner product to calculate the coefficients for linear
# combinations of eigenvector elements that represent coordinate signal
def compute_combination(eigenvectors):
    if uniform_laplacian:
        # Check if eigenvectors are orthonormal
        if np.allclose(eigenvectors.conj().T @ eigenvectors, np.eye(len(eigenvectors))):
            return eigenvectors.conj().T @ mesh.vertex

        else:
            gram_matrix = eigenvectors.conj().T @ eigenvectors
            right_hand_side = eigenvectors.conj().T @ mesh.vertex

            return np.linalg.solve(gram_matrix, right_hand_side)

    else:
        D = np.diag(1.0 / (2.0 * calculate_voronoi_areas()))

        # Check if eigenvectors are orthonormal under the weighted
        # inner product
        if np.allclose(
            eigenvectors.conj().T @ D @ eigenvectors, np.eye(len(eigenvectors))
        ):
            return eigenvectors.conj().T @ D @ mesh.vertex

        else:
            gram_matrix = eigenvectors.conj().T @ D @ eigenvectors
            right_hand_side = eigenvectors.conj().T @ D @ mesh.vertex

            return np.linalg.solve(gram_matrix, right_hand_side)


# Builds the cache file path for a mesh and Laplacian type. The file name
# includes a hash of the mesh file contents, so editing the mesh file creates
# a new cache entry instead of reusing stale eigenvectors
def get_cache_path(mesh_path, laplacian_type, cache_dir):
    with open(mesh_path, "rb") as mesh_file:
        digest = hashlib.sha256(mesh_file.read()).hexdigest()[:16]

    mesh_name = os.path.splitext(os.path.basename(mesh_path))[0]

    return os.path.join(cache_dir, f"{mesh_name}_{laplacian_type}_{digest}.npz")


# Loads the eigenvalues and eigenvectors from the cache if they exist,
# otherwise computes them and saves them to the cache
def load_or_compute_eigen(laplacian, cache_path):
    if os.path.exists(cache_path):
        print(f"Loading cached eigenvectors from {cache_path}")
        cached = np.load(cache_path)

        return cached["eigenvalues"], cached["eigenvectors"]

    print("No cached eigenvectors found, computing them")
    eigenvalues, eigenvectors = np.linalg.eig(laplacian)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez(cache_path, eigenvalues=eigenvalues, eigenvectors=eigenvectors)
    print(f"Cached eigenvectors saved at {cache_path}")

    return eigenvalues, eigenvectors


# Converts a range string (all, low[:P], mid[:P], high[:P], or START-END) into
# a (start, end) percentile range. P defaults to 25
def parse_range(value):
    value = value.strip().lower()

    if value == "all":
        return 0.0, 100.0

    if "-" in value:
        start_text, _, end_text = value.partition("-")
        start, end = float(start_text), float(end_text)

        if not (0 <= start < end <= 100):
            raise ValueError("range must satisfy 0 <= START < END <= 100")

        return start, end

    name, _, percent_text = value.partition(":")
    percent = float(percent_text) if percent_text else 100.0 / 3.0

    if not (0 < percent <= 100):
        raise ValueError("percent must be greater than 0 and at most 100")

    if name == "low":
        return 0.0, percent
    if name == "high":
        return 100.0 - percent, 100.0
    if name == "mid":
        return 50.0 - percent / 2.0, 50.0 + percent / 2.0

    raise ValueError("unknown range name")


# Returns a mask of the eigenvalues inside the percentile range, ranked by
# absolute value from lowest to highest frequency
def range_mask(eigenvalues, start, end):
    n = len(eigenvalues)
    order = np.argsort(np.abs(eigenvalues))

    lo = int(round(n * start / 100.0))
    hi = int(round(n * end / 100.0))

    # Always include at least one coefficient
    if hi <= lo:
        hi = min(lo + 1, n)
        lo = hi - 1

    mask = np.zeros(n, dtype=bool)
    mask[order[lo:hi]] = True

    return mask


# Filters out every coefficient inside the range by zeroing it
def filter_frequencies(coefficients, eigenvalues, start, end):
    mask = range_mask(eigenvalues, start, end)
    coefficients[mask] = 0

    return coefficients


# Amplifies every coefficient inside the range by the given factor
def amplify_frequencies(coefficients, eigenvalues, amplification, start, end):
    mask = range_mask(eigenvalues, start, end)
    print(f"Amplifying {mask.sum()} of {len(mask)} coefficients")
    coefficients[mask] *= amplification

    return coefficients


def main():
    global mesh
    global uniform_laplacian

    parser = argparse.ArgumentParser(description="Manifold harmonics mesh processing")

    parser.add_argument("mesh", help="Path to the input mesh")

    parser.add_argument(
        "--laplacian",
        choices=["uniform", "geometric"],
        default="uniform",
        help="Laplacian type (default: uniform)",
    )

    parser.add_argument(
        "--filter",
        action="store_true",
        help="Filter frequencies",
    )

    parser.add_argument(
        "--amplify",
        type=float,
        metavar="FACTOR",
        help="Amplify coefficients by the specified factor",
    )

    parser.add_argument(
        "--filter-range",
        default=None,
        metavar="RANGE",
        help="Percentile range of frequencies to remove when filtering: all, "
        "low[:P], mid[:P], high[:P], or START-END (e.g. high:25, 25-75)",
    )

    parser.add_argument(
        "--amp-range",
        default="all",
        metavar="RANGE",
        help="Percentile range of frequencies to amplify: all, low[:P], "
        "mid[:P], high[:P], or START-END (default: all)",
    )

    parser.add_argument(
        "--cache",
        nargs="?",
        const=CACHE_DIR,
        default=None,
        metavar="DIR",
        help="Cache eigenvectors in DIR and reuse them on later runs. If DIR is "
        f"not given, uses {CACHE_DIR}",
    )

    args = parser.parse_args()

    if not args.filter and args.amplify is None:
        parser.error("Either --filter or --amplify must be specified")

    if args.filter and args.filter_range is None:
        parser.error("--filter requires --filter-range")

    # Validate and parse the range arguments
    filter_percentiles = None
    amp_percentiles = None

    try:
        if args.filter:
            filter_percentiles = parse_range(args.filter_range)
        else:
            amp_percentiles = parse_range(args.amp_range)
    except ValueError as error:
        parser.error(f"invalid range: {error}")

    mesh = geomproc.load(args.mesh)
    mesh.normalize()

    mesh.compute_connectivity()

    # Set Laplacian-Beltrami operator based on input
    if args.laplacian == "geometric":
        uniform_laplacian = False
        laplacian, _, _ = mesh.geometric_laplacian()

    else:
        laplacian = mesh.uniform_laplacian()

    if args.cache is not None:
        # Caching was added for computing results for the report. Recomputing
        # the eigenvectors for the same mesh takes too long when reconstructing
        # it with a number of different parameters, so reusing cached
        # eigenvectors saves me time when gathering results
        cache_dir = os.path.expanduser(args.cache)
        cache_path = get_cache_path(args.mesh, args.laplacian, cache_dir)
        eigenvalues, eigenvectors = load_or_compute_eigen(laplacian, cache_path)

    else:
        eigenvalues, eigenvectors = np.linalg.eig(laplacian)

    coefficients = compute_combination(eigenvectors)

    if args.filter:
        coefficients = filter_frequencies(
            coefficients, eigenvalues, filter_percentiles[0], filter_percentiles[1]
        )

    else:
        coefficients = amplify_frequencies(
            coefficients,
            eigenvalues,
            args.amplify,
            amp_percentiles[0],
            amp_percentiles[1],
        )

    # New vertices can be found by computing the result of the combination with
    # the filtered and amplified coefficients
    # NOTE: Convert the reconstructed vertices to real values. np.linalg.eig()
    # returns complex128 eigenvectors even when their imaginary components
    # are zero (in this case, they are zero). GeomProc's
    # compute_vertex_and_face_normals() expects real coordinates and cannot cast
    # complex128 values to float64.
    mesh.vertex = np.real(eigenvectors @ coefficients)
    mesh.compute_vertex_and_face_normals()

    output_path = os.path.join("output", f"reconstructed_{os.path.basename(args.mesh)}")
    os.makedirs("output", exist_ok=True)

    mesh.save(output_path)

    print(f"Reconstructed mesh saved at {output_path}")


if __name__ == "__main__":
    main()
