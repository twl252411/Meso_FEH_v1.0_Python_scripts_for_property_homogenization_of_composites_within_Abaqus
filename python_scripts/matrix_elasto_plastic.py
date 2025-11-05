"""
====================================================================
MODULE: Analysis Step
====================================================================

DEPENDENCIES:
- Abaqus/CAE or Abaqus Python scripting environment

AUTHOR: Tian Wenlong (tianwenlong_me@nwpu.edu.cn)
NOTE:
- Functions are modularized for integration into plugins or pipelines.
- Standardized format for parameter documentation, error handling, and internal helper functions.

"""

import numpy as np

import numpy as np

def elasto_plastic(sigma_y: float, young_mod: float, hard_exp: float, eps_num: int, max_eps: float) -> np.ndarray:
    """
    Generate a plastic stress-strain array for a material with isotropic hardening.

    Parameters
    ----------
    sigma_y : float
        Yield stress of the material.
    young_mod : float
        Young's modulus.
    hard_exp : float
        Hardening exponent.
    eps_num : int
        Number of points in the plastic strain array.
    max_eps : float
        Maximum plastic strain.

    Returns
    -------
    np.ndarray
        Array of shape (eps_num, 2), where column 0 is stress and column 1 is plastic strain.

    Notes
    -----
    - Stress is computed using the isotropic hardening law:
      sigma = sigma_y * (1 + (E / sigma_y) * eps_plastic) ** hard_exp
    - Plastic strain values are evenly spaced from 0 to max_eps.
    """
    sigma_eps_pla = np.zeros([eps_num, 2])
    sigma_eps_pla[:, 1] = np.linspace(0, max_eps, eps_num)
    sigma_eps_pla[:, 0] = sigma_y * (1.0 + young_mod / sigma_y * sigma_eps_pla[:, 1]) ** hard_exp
    return sigma_eps_pla
