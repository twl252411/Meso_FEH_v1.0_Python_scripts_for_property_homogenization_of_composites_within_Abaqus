"""
====================================================================
DEPENDENCIES
====================================================================

- Abaqus/CAE or Abaqus Python scripting environment
- NumPy for array-based operations

====================================================================
AUTHOR: Tian Wenlong (tianwenlong_me@nwpu.edu.cn)
NOTE:
====================================================================

For integration into a plugin or GUI, the functions are modularized
and can be reused individually or as a pipeline.
"""

# =====================================================================
# Import necessary modules from Abaqus and Python
from abaqus import *
from abaqusConstants import *
from odbAccess import openOdb
import numpy as np


# =====================================================================
def postprocess(rs_low: np.ndarray, rs_upp: np.ndarray, result_name: str, job_name: str,
                anal_type: str = 'elastic') -> np.ndarray:
    """
    Compute homogenized properties from an Abaqus ODB file of an RVE.

    Parameters
    ----------
    rs_low : np.ndarray
        Lower corner coordinates [x, y, z] of the RVE.
    rs_upp : np.ndarray
        Upper corner coordinates [x, y, z] of the RVE.
    result_name : str
        File name to save the homogenized matrix (CSV format).
    job_name : str
        Abaqus job name (without extension).
    anal_type : str
        Analysis type: 'elastic', 'thermal_expansion', or 'thermal_conductivity'.

    Returns
    -------
    np.ndarray
        Homogenized property matrix:
        - 6x6 for elastic,
        - 3x3 for thermal expansion or conductivity.
    """
    rve_vol = np.prod(np.array(rs_upp) - np.array(rs_low))  # RVE volume
    odb = openOdb(f'{job_name}.odb')
    instance = odb.rootAssembly.instances['PART-1-1']

    # Local Cartesian coordinate system for field transformation
    dtm = odb.rootAssembly.DatumCsysByThreePoints(
        name='CSYS-1',
        coordSysType=CARTESIAN,
        origin=(0.0, 0.0, 0.0),
        point1=(1.0, 0.0, 0.0),
        point2=(0.0, 1.0, 0.0)
    )

    if anal_type == 'elastic':
        homo_matrix = np.zeros((6, 6))
        # Loop over six loading steps
        for i in range(6):
            frame = odb.steps[f'Step-{i + 1}'].frames[-1]
            stress_field = frame.fieldOutputs['S'].getTransformedField(datumCsys=dtm)
            ivol_field = frame.fieldOutputs['IVOL']

            stress_vals = stress_field.getSubset(region=instance, position=INTEGRATION_POINT).values
            ivol_vals = ivol_field.getSubset(region=instance, position=INTEGRATION_POINT).values

            stress_array = np.array([sv.data for sv in stress_vals])
            vol_array = np.array([vv.data for vv in ivol_vals])

            homo_matrix[i, :] = np.sum(stress_array.T * vol_array, axis=1) / rve_vol

    elif anal_type == 'thermal_expansion':
        frame = odb.steps['Step-1'].frames[-1]
        strain_field = frame.fieldOutputs['E'].getTransformedField(datumCsys=dtm)
        ivol_field = frame.fieldOutputs['IVOL']

        strain_vals = strain_field.getSubset(region=instance, position=INTEGRATION_POINT).values
        ivol_vals = ivol_field.getSubset(region=instance, position=INTEGRATION_POINT).values

        strain_array = np.array([sv.data for sv in strain_vals])
        vol_array = np.array([vv.data for vv in ivol_vals])

        homo_strain = np.sum(strain_array.T * vol_array, axis=1) / rve_vol * 1.0e6

        # Convert to symmetric 3x3 tensor
        homo_matrix = np.array([
            [homo_strain[0], homo_strain[3], homo_strain[4]],
            [homo_strain[3], homo_strain[1], homo_strain[5]],
            [homo_strain[4], homo_strain[5], homo_strain[2]]
        ])
    elif anal_type == 'elasto_plastic':
        homo_matrix = []
        for idx, iframe in enumerate(odb.steps['Step-1'].frames):
            stress_field = iframe.fieldOutputs['S'].getTransformedField(datumCsys=dtm)
            strain_field = iframe.fieldOutputs['E'].getTransformedField(datumCsys=dtm)
            ivol_field = iframe.fieldOutputs['IVOL']
            #
            stress_vals = stress_field.getSubset(region=instance, position=INTEGRATION_POINT).values
            strain_vals = strain_field.getSubset(region=instance, position=INTEGRATION_POINT).values
            ivol_vals = ivol_field.getSubset(region=instance, position=INTEGRATION_POINT).values
            #
            stress_array = np.array([sv.data[0] for sv in stress_vals])
            strain_array = np.array([sv.data[0] for sv in strain_vals])
            vol_array = np.array([vv.data for vv in ivol_vals])
            #
            avg_e11 = np.sum(strain_array * vol_array) / rve_vol
            avg_s11 = np.sum(stress_array * vol_array) / rve_vol
            #
            homo_matrix.append([avg_e11, avg_s11])
        #
        homo_matrix = np.array(homo_matrix)
    else:  # thermal_conductivity
        homo_matrix = np.zeros((3, 3))
        for i in range(3):
            frame = odb.steps[f'Step-{i + 1}'].frames[-1]
            hfl_field = frame.fieldOutputs['HFL'].getTransformedField(datumCsys=dtm)
            ivol_field = frame.fieldOutputs['IVOL']

            hfl_vals = hfl_field.getSubset(region=instance, position=INTEGRATION_POINT).values
            ivol_vals = ivol_field.getSubset(region=instance, position=INTEGRATION_POINT).values

            hfl_array = np.array([v.data for v in hfl_vals])
            vol_array = np.array([v.data for v in ivol_vals])

            step_flux = np.sum(hfl_array.T * vol_array, axis=1)
            homo_matrix[:, i] = -step_flux / rve_vol

    odb.close()
    np.savetxt(result_name, homo_matrix, delimiter=",", fmt="%.6f")
    return homo_matrix
