# Meso-FEH v1.0: Open-source python scripts for homogenization of mechanical and thermal properties of composites within Abaqus

The repository presents an open-source Python framework for the FE homogenization of composites based on RVE simulations. The developed tool integrates preprocessing, FE analysis, and postprocessing into a unified workflow fully compatible with Abaqus/CAE, providing an automated and reproducible approach for multiscale modeling. A periodic meshing method, constructed using the copy mesh pattern function of Abaqus, is proposed to ensure geometric and nodal consistency between opposite RVE faces. Two independent strategies are implemented for the imposition of periodic boundary conditions: one directly modifies the Abaqus input files for maximum computational efficiency, while the other operates within the CAE environment to enhance flexibility and user interaction.

If the codes are helpful, please cite the papers:

[1]. 

[2]. 

[3]. 
