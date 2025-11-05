"""
====================================================================
MODULE: Inclusion Centers Generation
====================================================================

DEPENDENCIES:
- NumPy
- SciPy (cKDTree)
- Numba (njit, prange)

AUTHOR: Tian Wenlong (tianwenlong_me@nwpu.edu.cn)
NOTE:
- Generates non-overlapping inclusion centers within an RVE using a
  gradient-descent packing algorithm under periodic boundary conditions.
- Supports 2D and 3D RVEs.
- Modular design for integration into scripts, pipelines, or plugins.
"""

# ======================================================================================================================
import numpy as np
from scipy.spatial import cKDTree
from numba import njit, prange


# ======================================================================================================================
def inclusion_centers(dim: int, rve_size: np.ndarray, inc_size: float, inc_vf: float, file_name: str) -> None:
    """
    Generate a periodic random distribution of inclusion centers within an RVE
    using a gradient-descent-based packing algorithm.

    The method minimizes the overlap potential between inclusions under periodic
    boundary conditions to achieve a stable, non-overlapping configuration.

    Parameters
    ----------
    dim : int
        Dimension of the RVE (2 for 2D, 3 for 3D).
    rve_size : array_like
        Size of the RVE domain along each dimension, e.g., [Lx, Ly, Lz].
    inc_size : float
        Diameter of each inclusion.
    inc_vf : float
        Target volume fraction of inclusions.
    file_name : str
        Output file name for saving all inclusion centers (including periodic images).

    Returns
    -------
    None
        The inclusion centers are saved as an ASCII text file specified by `file_name`.
    """

    # ------------------------------ Parameters and initialization ------------------------------
    inc_enlg = 1.05   # Enlargement factor for stability
    inc_num = int(np.ceil(np.prod(rve_size) * inc_vf / (np.pi * inc_size**dim / (2. * dim))))
    print(f"Estimated number of inclusions: {inc_num}")

    inc_size *= inc_enlg  # Enlarged inclusion diameter
    alpha, tol = 1.0, (inc_size * 1.e-3) ** 2  # Step size and convergence tolerance
    points = np.random.rand(inc_num, dim) * rve_size  # Random initial centers

    # ------------------------------ Numba-accelerated core function ------------------------------
    @njit(parallel=True)
    def compute_gradients_and_potential(points, pairs, rve_size, inc_size):
        """
        Compute total overlap potential and gradients for interacting inclusion pairs.

        Returns
        -------
        gradients : ndarray
            Gradient of potential energy for each inclusion.
        potential : float
            Total system potential (sum of overlap penalties).
        """
        gradients = np.zeros_like(points)
        potentials = np.zeros(pairs.shape[0])

        # Overlap interactions
        for k in prange(pairs.shape[0]):
            p1, p2 = pairs[k]
            delta = points[p1] - points[p2]
            # Periodic wrapping
            for d in range(points.shape[1]):
                delta[d] -= rve_size[d] * round(delta[d] / rve_size[d])

            norm = np.sqrt(np.sum(delta ** 2))
            psi_ij = inc_size - norm
            if psi_ij > 0.0:
                potentials[k] = 0.5 * psi_ij ** 2
                grad = -psi_ij * delta / norm
                for d in range(points.shape[1]):
                    gradients[p1, d] += grad[d]
                    gradients[p2, d] -= grad[d]

        # Boundary repulsion
        npoints, ndim = points.shape
        gradient_1 = np.zeros_like(points)
        potential_1 = 0.0
        for k in prange(npoints):
            for icom in range(ndim):
                val = abs(points[k, icom] - rve_size[icom] / 2.0)
                half = rve_size[icom] / 2.
                if (val > half - inc_size / 2.) and (val < half + inc_size / 2.):
                    if val > half + inc_size / 4.:
                        pot = (half + inc_size / 4.) - val
                        gradient_1[k, icom] = -pot * (points[k, icom] - half) / val
                        potential_1 += abs(pot)
                    elif val < half - inc_size / 4.:
                        pot = (half - inc_size / 4.) - val
                        gradient_1[k, icom] = pot * (points[k, icom] - half) / val
                        potential_1 += abs(pot)

        total_potential = np.sum(potentials) + potential_1
        return gradients + gradient_1, total_potential

    # Trigger JIT compilation
    _ = compute_gradients_and_potential(np.zeros((1, dim)),
                                        np.empty((0, 2), dtype=np.int64),
                                        np.ones(dim), 1.0)

    # ------------------------------ Main gradient descent loop ------------------------------
    for iter_num in range(int(1e5)):
        tree = cKDTree(points, boxsize=rve_size)
        raw_pairs = list(tree.query_pairs(r=inc_size))
        pairs = np.array(raw_pairs, dtype=np.int64).reshape(-1, 2) if raw_pairs else np.empty((0, 2), dtype=np.int64)

        gradients, potential = compute_gradients_and_potential(points, pairs, rve_size, inc_size)

        if iter_num % 2 == 0 or potential < tol:
            print(f"Iteration {iter_num}: Potential = {potential:.6e}")
        if potential < tol:
            break

        # Gradient descent update + periodic wrapping
        points = (points - alpha * gradients) % rve_size

    # ------------------------------ Generate periodic images ------------------------------
    shifts = np.array(np.meshgrid(*[[-1, 0, 1]] * dim)).T.reshape(-1, dim) * rve_size
    images = np.vstack([points + shift for shift in shifts])

    # Filter points within domain expansion
    mask = ~np.any(((images - rve_size / 2.) / (rve_size / 2. + inc_size / 2.)).astype(int) != 0, axis=1)
    all_points = images[mask]

    # ------------------------------ Save results ------------------------------
    np.savetxt(file_name, all_points)
    print(f"Inclusion centers saved to '{file_name}'")
