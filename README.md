# Meso-FEH v1.0: Open-source python scripts for homogenization of mechanical and thermal properties of composites within Abaqus

The repository presents an open-source Python framework for the FE homogenization of composites based on RVE simulations. The developed tool integrates preprocessing, FE analysis, and postprocessing into a unified workflow fully compatible with Abaqus/CAE, providing an automated and reproducible approach for multiscale modeling. A periodic meshing method, constructed using the copy mesh pattern function of Abaqus, is proposed to ensure geometric and nodal consistency between opposite RVE faces. Two independent strategies are implemented for the imposition of periodic boundary conditions: one directly modifies the Abaqus input files for maximum computational efficiency, while the other operates within the CAE environment to enhance flexibility and user interaction.

## Code functionality

The workflow is orchestrated by `python_scripts/main_func.py` and supports the following RVE-based homogenization tasks:

- **RVE generation:** creates 3D composite RVEs containing randomly distributed spherical inclusions. Inclusion centers are generated with a periodic, gradient-descent packing algorithm to avoid overlap.
- **Periodic meshing:** meshes the RVE and copies meshes across opposite faces so that corresponding periodic nodes are geometrically consistent.
- **Material definition:** assigns isotropic or orthotropic elastic, thermal-expansion, and thermal-conductivity properties; isotropic plastic hardening data can also be generated.
- **Periodic boundary conditions:** provides two implementations: a CAE-based method that creates equations in Abaqus/CAE, and an INP-based method that writes the equations directly to the Abaqus input file.
- **Analysis setup:** configures elastic, elasto-plastic, thermal-expansion, and steady-state thermal-conductivity analyses.
- **Job generation and postprocessing:** writes Abaqus jobs and volume-averages ODB field results to obtain effective stiffness, thermal expansion, thermal conductivity, or macroscopic stress-strain responses.

## Repository structure

```text
.
├── python_scripts/
│   ├── main_func.py                # Main workflow and user-editable analysis parameters
│   ├── rve_composites.py           # Composite RVE geometry generation
│   ├── overlap_removal_scheme.py   # Periodic random inclusion-center generation
│   ├── periodic_mesh.py            # Periodic mesh construction
│   ├── periodic_bcs_cae.py         # Periodic boundary conditions in Abaqus/CAE
│   ├── periodic_bcs_inp.py         # Periodic boundary conditions written to .inp files
│   ├── material_assignment.py       # Material and section assignment
│   ├── matrix_elasto_plastic.py    # Isotropic hardening stress-strain table generation
│   ├── analysis_step.py             # Mechanical and thermal analysis-step definitions
│   ├── job_generation.py            # Abaqus job and input-file generation
│   └── post_processing.py           # ODB postprocessing and homogenized-property export
├── cae_inp_files/                   # Inclusion-center inputs and generated CAE/INP files
├── result_files/                    # Homogenized results written by the workflow
├── README.md
└── LICENSE
```

## Usage overview

Edit the parameter block near the beginning of `python_scripts/main_func.py` to select the analysis type (`elastic`, `elasto_plastic`, `thermal_expansion`, or `thermal_conductivity`), workflow mode (`cae_mode` or `inp_mode`), RVE geometry, mesh size, material properties, and job name. Run the script from the `python_scripts` directory with the Abaqus Python/CAE environment. The script creates or reuses inclusion-center files, builds and meshes the RVE, applies the selected periodic boundary-condition strategy, and writes the analysis input. Uncomment the job-submission and postprocessing lines at the end of `main_func.py` when the analysis should be run and its results exported.

If these codes are helpful, please cite the following papers:

1. Tian, W., & Qi, L. (2026). [An automated framework for homogenizing thermo-mechanical properties of composites](https://doi.org/10.1016/j.advengsoft.2026.104318). *Advances in Engineering Software*, 223, Article 104318. https://doi.org/10.1016/j.advengsoft.2026.104318
2. Tian, W., & Qi, L. (2023). [Unified periodic boundary condition for homogenizing the thermo-mechanical properties of composites](https://doi.org/10.1016/j.apm.2023.04.024). *Applied Mathematical Modelling*, 121, 252–269. https://doi.org/10.1016/j.apm.2023.04.024
3. Tian, W., Qi, L., Chao, X., Liang, J., & Fu, M. (2019). [Periodic boundary condition and its numerical implementation algorithm for the evaluation of effective mechanical properties of the composites with complicated micro-structures](https://doi.org/10.1016/j.compositesb.2018.10.053). *Composites Part B: Engineering*, 162, 1–10. https://doi.org/10.1016/j.compositesb.2018.10.053
