import os
import sys
import time
import numpy as np
from pathlib import Path

# ============================================ # Abaqus built-in modules ===============================================
from abaqus import *
from caeModules import *

# ============================================= # User-defined modules =================================================
import analysis_step as ans
import job_generation as jg
import material_assignment as ma
import matrix_elasto_plastic as me
import overlap_removal_scheme as ors
import periodic_bcs_cae as pbc_cae
import periodic_bcs_inp as pbc_inp
import periodic_mesh as pm
import post_processing as post
import rve_composites as rc


def main():
    """
    Main workflow for RVE generation, material assignment, periodic boundary conditions,
    job submission, and postprocessing of finite element analysis in Abaqus.

    Steps:
    1. Define analysis type, mode, RVE parameters, and file names.
    2. Generate inclusion centers if not exist.
    3. Generate RVE geometry (.cae) or open existing one.
    4. Generate periodic mesh.
    5. Assign material properties.
    6. Define analysis steps and periodic boundary conditions.
    7. Generate job and submit FE analysis.
    8. Postprocess results to obtain homogenized properties.
    """

    start_time = time.time()  # Start timing

    # =============================================== # Root directories ===============================================
    current_dir = Path.cwd()
    target_dir1 = current_dir.parent / "result_files"  # Folder to store postprocessing results
    target_dir1.mkdir(exist_ok=True)
    target_dir2 = current_dir.parent / "cae_inp_files"  # Folder to store CAE and INP files
    target_dir2.mkdir(exist_ok=True)
    os.chdir(target_dir2)  # Switch working directory to CAE/INP folder

    # =============================================== # Parameter settings =============================================
    anal_type = ['elastic', 'elasto_plastic', 'thermal_expansion', 'thermal_conductivity'][1]  # Select analysis type
    mode = ['cae_mode', 'inp_mode'][1]  # Choose workflow mode: 'cae_mode' or 'inp_mode'

    # RVE configuration
    dim, inc_vf = 3, 0.15   # Dimension of problem, inclusion volume fraction
    exp_id = 5  # Numerical experiment label
    file_name = f'points_{dim}d_vf{int(inc_vf * 100)}_{exp_id}.txt'  # Name of inclusion centers file
    cae_name = f'rve_sphere_{dim}d_vf{int(inc_vf * 100)}_{exp_id}.cae'  # Name of cae model
    job_name = f'Job_{anal_type}_{mode}_{exp_id}'  # Name of job
    # RVE size, inclusion diameter, layer size for embedded RVE concept, mesh size
    rve_size, inc_size, layer_t, msh_size = np.ones([3]) * 100.0, 20.0, 0.0, 100./40.

    # Model, part, and instance names in Abaqus
    model_name, part_name, ins_name = 'Model-1', 'Part-1', 'Part-1-1'

    # RVE dimensions
    rs_low, rs_upp = - 0.5 * (rve_size + layer_t), 0.5 * (rve_size + layer_t)  # RVE bounds

    # ================================================== # RVE generation ==============================================
    # Generate inclusion centers if the file does not exist
    if not Path(file_name).exists():
        ors.inclusion_centers(dim, rve_size, inc_size, inc_vf, file_name)
    rc.rve_sphere(inc_size, rve_size, layer_t, file_name, cae_name, model_name)  # Generate new RVE geometry

    # ========================================== # Generating periodic meshes ==========================================
    pm.periodic_mesh(ins_name, rs_low, rs_upp, msh_size, anal_type)

    # =============================================== Material assignment ==============================================
    # Define material constants for two phases
    material_consts = [[0.076, 0.33, 2.5E-5, 173.], [0.427, 0.17, 4.3E-6, 393.]]
    if anal_type.lower() == 'elasto_plastic':
        sigma_y, young_mod, hard_exp, eps_num, max_eps = 2.08E-4, 0.076, 0.136, 51, 0.2
        plastic_table = me.elasto_plastic(sigma_y, young_mod, hard_exp, eps_num, max_eps)

    # Assign material
    p = mdb.models[model_name].parts[part_name]
    for iphase in range(2):
        region = regionToolset.Region(cells=p.sets[f'set-m-{iphase+1}'].cells)
        if anal_type.lower() == 'elasto_plastic' and iphase == 0:
            ma.material_assignment(material_consts[iphase], region, plastic_table, id=iphase + 1)
        else:
            ma.material_assignment(material_consts[iphase], region, id=iphase + 1)

    # =========================================== Analysis step and PBCs ===============================================
    if mode == 'cae_mode':
        # Define analysis step
        ans.analysis_step(anal_type=anal_type)

        # Create periodic boundary conditions and apply loading
        if anal_type.lower() == 'elasto_plastic':
            pbc_cae.imposing_pbc(rs_low, rs_upp, ins_name, disp_ep=0.03*rve_size[0], anal_type=anal_type)
        else:
            pbc_cae.imposing_pbc(rs_low, rs_upp, ins_name, anal_type=anal_type)

        # Generate job and save CAE file
        jg.job_generation(job_name)
        mdb.saveAs(pathName=cae_name)

    elif mode == 'inp_mode':
        # Generate INP file
        jg.job_generation(job_name)

        # Impose PBCs directly in INP file
        disp_ep = 0.03 * rve_size[0]
        pbc_inp.pbc_equations(rs_low, rs_upp, job_name, ins_name, part_name, disp_ep, anal_type)

        # Generate job
        mdb.JobFromInputFile(name=job_name, inputFileName=f'{job_name}.inp', numCpus=1)

    np.savetxt(f'computation_time_{anal_type}_{mode}_{exp_id}.txt', np.array([time.time() - start_time]))
    # ======================================= Submitting job and FE analysis ===========================================
    # mdb.jobs[job_name].submit()
    # mdb.jobs[job_name].waitForCompletion()
    #
    # # ========================= Postprocessing and obtaining homogenized properties ====================================
    # result_name = str(target_dir1 / f'homogenized_{anal_type}_matrix_{mode}_{exp_id}.txt')
    # post.postprocess(rs_low, rs_upp, result_name, job_name, anal_type)

# Entry point
if __name__ == "__main__":
    main()
