"""
====================================================================
MODULE: Material Assignment
====================================================================

DEPENDENCIES:
- Abaqus/CAE or Abaqus Python scripting environment

AUTHOR: Tian Wenlong (tianwenlong_me@nwpu.edu.cn)
NOTE:
- Standardized function for assigning material properties and section orientation.
- Supports isotropic and orthotropic materials.
- Modular design for integration into scripts, pipelines, or plugins.

"""

# ======================================================================================================================
# Import necessary Abaqus modules
from abaqus import *
from caeModules import *
from abaqusConstants import *


# ======================================================================================================================
def material_assignment(material_consts: list, material_region: any, plastic_table=[], ori_region='', orientation='',
                        ori_axis: int = 1, ori_angle: float = 0, id: int = 1, part_name: str = 'Part-1',
                        model_name: str = 'Model-1') -> None:
    """
    Assign material properties and section to a region of a part in an Abaqus model.

    Parameters
    ----------
    material_consts : list
        Material constants. Format depends on material type:
            - Isotropic: [E, nu, alpha, kappa]
            - Orthotropic: [E1, E2, E3, nu12, nu13, nu23, G12, G13, G23, alpha1, alpha2, alpha3, kappa1, kappa2, kappa3]
    material_region :
        Abaqus region object where the section is assigned.
    plastic_table :
        Plastic strain and stress table for
    ori_region :
        Abaqus region object for defining local material orientation (optional).
    orientation :
        Local coordinate system object for orientation (optional).
    ori_axis : int
        Axis of orientation alignment (1 = AXIS_1, 2 = AXIS_2, 3 = AXIS_3). Default is 1.
    ori_angle : float
        Additional rotation angle in degrees. Default is 0.
    id : int
        Unique identifier for material and section naming. Default is 1.
    part_name : str
        Name of the part to assign material. Default is 'Part-1'.
    model_name : str
        Name of the Abaqus model. Default is 'Model-1'.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the specified model_name or part_name does not exist in the current MDB.
    """

    # ------------------------------ Check if model and part exist --------------------------------
    if model_name not in mdb.models:
        raise ValueError(f"Model '{model_name}' not found in the current MDB.")
    cur_model = mdb.models[model_name]

    if part_name not in cur_model.parts:
        raise ValueError(f"Part '{part_name}' not found in model '{model_name}'.")
    p = cur_model.parts[part_name]

    # ------------------------------ Define material and section names --------------------------
    material_name = f'Material-{id}'
    section_name = f'Section-{id}'

    # Create material and section
    material = cur_model.Material(name=material_name)
    cur_model.HomogeneousSolidSection(name=section_name, material=material_name, thickness=None)

    # ------------------------------ Assign material properties ---------------------------------
    if len(material_consts) == 4:
        # Isotropic material: [E, nu, alpha, kappa]
        material.Elastic(table=[tuple(material_consts[:2])])
        material.Expansion(table=[(material_consts[2],)])
        material.Conductivity(table=[(material_consts[3],)])
        if len(plastic_table) > 0:
            material.Plastic(scaleStress=None, table=tuple(tuple(sub) for sub in plastic_table))
    else:
        # Orthotropic material
        axis_map = {1: AXIS_1, 2: AXIS_2, 3: AXIS_3}
        # Elasticity (first 9 constants)
        material.Elastic(type=ENGINEERING_CONSTANTS, table=[tuple(material_consts[:9])])
        # Thermal expansion (next 3 constants)
        material.Expansion(type=ORTHOTROPIC, table=[tuple(material_consts[9:12])])
        # Thermal conductivity (last 3 constants)
        material.Conductivity(type=ORTHOTROPIC, table=[tuple(material_consts[12:15])])
        # Apply local material orientation if region specified
    if ori_region:
        p.MaterialOrientation(region=ori_region, orientationType=SYSTEM, axis=axis_map.get(ori_axis, AXIS_1),
            localCsys=orientation, fieldName='', additionalRotationType=ROTATION_NONE, angle=ori_angle,
            additionalRotationField='', stackDirection=STACK_3)

    # ------------------------------ Assign section to region ---------------------------------
    p.SectionAssignment(region=material_region, sectionName=section_name, offset=0.0, offsetType=MIDDLE_SURFACE,
        offsetField='', thicknessAssignment=FROM_SECTION)