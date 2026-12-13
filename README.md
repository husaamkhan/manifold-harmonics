# About
This project is based on the following paper by B. Valet and B. Levy on spectral
filtering of meshes:
https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Vallet08.pdf

This script uses manifold harmonics to filter or amplify aspects of a given 3D
mesh's surface.

It does this by analyzing patterns in how vertices across the mesh's surface
vary from their neighbours, and then filters or amplifies those patterns. This
is done by computing the eigendecomposition of the Laplacian operator for
the mesh. It then finds linear combinations of the eigenvectors for each
coordinate signal (X, Y, Z), and zeroes out or amplifies the coefficients in
the combination for the eigenvectors in the selected range. The mesh is then
reconstructed by computing the new vertices using the modified combinations.

This method is similar to Fourier analysis for signals, where Fourier transform
is used to decompose a signal into frequency components. Certain components are
then modified, and then a signal is contructed with the modified components
using inverse Fourier transform. The key difference is that Fourier transforms
use sinusoidal basis functions, whereas manifold harmonics uses Laplacian
eigenvectors as the basis function.

# Future Improvements
This script is currently not optimized for large meshes, as it computes all
Laplacian eigenvectors at once. This results in a  heavy memory usage.

The plan for the future is to improve this by instead computing the eigenvectors
in smaller sets, or even one by one, and then computing and modifying their
contributions individually. 

# Requirements
Python and numpy

This program uses the GeomProc library. To install it, you must clone it from
its GitHub repository and add it to your venv manually. You can find the
repository here:
https://github.com/ovankaic/GeomProc

# Running Instructions
```python main.py MESH [--filter --filter-range RANGE | --amplify FACTOR] [options]```

## Parameters:
MESH                  Path to the input mesh
--filter              Remove the frequencies in --filter-range
--filter-range RANGE  Required when using --filter
--amplify FACTOR      Multiply the frequencies in --amp-range by FACTOR
 
One of --filter or --amplify must be given. If both are given, only --filter
is applied.
 
--laplacian TYPE      "uniform" (default) or "geometric"
--amp-range RANGE     Frequencies to amplify (default: all)
--cache [DIR]         Reuse saved eigenvectors for the same mesh and Laplacian
 
RANGE can be:
    all               every frequency
    low[:P]           lowest P percent
    mid[:P]           middle P percent
    high[:P]          highest P percent
    START-END         percentile range, e.g. 25-75
 
### Examples:
    python main.py meshes/bunny.obj --filter --filter-range high:25
    python main.py meshes/camel.obj --laplacian geometric --amplify 4 --amp-range high:50
 
Reconstruction will be saved to output/reconstructed_(mesh file name).
 

