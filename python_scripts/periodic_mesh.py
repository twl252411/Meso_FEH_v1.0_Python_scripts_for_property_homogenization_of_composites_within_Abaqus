"""
====================================================================
DEPENDENCIES
====================================================================
- Abaqus/CAE or Abaqus Python scripting environment
- NumPy for array-based operations

====================================================================
AUTHOR: Tian Wenlong (tianwenlong_me@nwpu.edu.cn)
AUTHOR'S NOTE
====================================================================
This module provides a modern, type-annotated implementation of
periodic mesh generation functions for Abaqus.

The functions can be integrated into a GUI plugin or called
programmatically in sequence:
    1. mesh_instance()
    2. copy_mesh()
    3. periodic_mesh()
====================================================================
"""

# ======================================================================================================================
# Import necessary modules
from abaqus import *
from caeModules import *
from abaqusConstants import *
import numpy as np
import mesh
import time
import os


# ======================================================================================================================
def mesh_instance(a: any,
                  instance: any,
                  msh_size: float,
                  rve_size: np.ndarray,
                  anal_type: str) -> any:
    """
    Create a mesh for a part instance in Abaqus.

    Parameters
    ----------
    a : Assembly
        The Abaqus assembly object where parts and instances are located.
    instance : PartInstance
        The part instance that needs to be meshed.
    msh_size : float
        Desired mesh element size for seeding.
    rve_size : np.ndarray
        RVE dimensions in X, Y, Z directions.
    anal_type : str
        Type of analysis: 'elastic', 'thermal_expansion', or 'thermal_conductivity'.

    Returns
    -------
    PartInstance
        A copied instance used for mapping meshes between periodic faces.
    """
    instance_copy = a.LinearInstancePattern(
        instanceList=(instance.name,),
        direction1=(1.0, 0.0, 0.0),
        direction2=(0.0, 1.0, 0.0),
        number1=2,
        number2=1,
        spacing1=rve_size[0],
        spacing2=20.0
    )

    ins_cells = instance.cells + instance_copy[0].cells
    instances = (instance, instance_copy[0])
    a.seedPartInstance(regions=instances, size=msh_size, deviationFactor=0.1, minSizeFactor=0.1)
    a.setMeshControls(regions=ins_cells, elemShape=TET, technique=FREE)

    # Element type definition based on analysis type
    if anal_type.lower() == "thermal_conductivity":
        elemType1 = mesh.ElemType(elemCode=DC3D8R)
        elemType2 = mesh.ElemType(elemCode=DC3D6)
        elemType3 = mesh.ElemType(elemCode=DC3D4, elemLibrary=STANDARD)
    else:
        elemType1 = mesh.ElemType(elemCode=C3D8R)
        elemType2 = mesh.ElemType(elemCode=C3D6)
        elemType3 = mesh.ElemType(elemCode=C3D4, elemLibrary=STANDARD)

    a.setElementType(regions=(ins_cells,), elemTypes=(elemType1, elemType2, elemType3))
    a.generateMesh(regions=(instance_copy[0],))

    return instance_copy[0]


# ======================================================================================================================
def sets_for_faces(a: any,
                   sel_faces_1,
                   ins_faces_1,
                   sel_faces_2,
                   rve_size: np.ndarray,
                   direction: str) -> None:
    """
    Create Abaqus face sets for periodic mapping.

    Parameters
    ----------
    a : Assembly
        Abaqus assembly object.
    sel_faces_1 : Sequence[Face]
        Selected faces from the main instance.
    ins_faces_1 : FaceArray
        Faces of the target part instance.
    sel_faces_2 : FaceArray
        Faces of the copied instance.
    rve_size : np.ndarray
        RVE dimensions.
    direction : str
        'x', 'y', or 'z' direction.
    """
    dir_offset = {'x': np.array([1, 0, 0]),
                  'y': np.array([0, 1, 0]),
                  'z': np.array([0, 0, 1])}
    offdist = rve_size * dir_offset[direction]
    shift = np.array([1, 0, 0]) * rve_size

    for inum, iface in enumerate(sel_faces_1, 1):
        set_name_1 = f'set-target-{direction}-plus-{inum}'
        set_name_2 = f'set-target-{direction}-minu-{inum}'
        set_name_3 = f'set-source-{direction}-plus-{inum}'

        a.Set(name=set_name_1, faces=ins_faces_1[iface.index:iface.index + 1])
        face_mi = ins_faces_1.findAt((tuple(np.round(np.array(iface.pointOn[0]) - offdist, 3)),))
        a.Set(name=set_name_2, faces=face_mi)
        face_pl_s = sel_faces_2.findAt((tuple(np.round(np.array(iface.pointOn[0]) + shift, 3)),))
        a.Set(name=set_name_3, faces=face_pl_s)


# ======================================================================================================================
def copy_mesh(a: any,
              instance_copy: any,
              selected_faces: dict[str, tuple],
              faces_1,
              rve_size: np.ndarray) -> None:
    """
    Copy periodic meshes from one instance to another.

    Parameters
    ----------
    a : Assembly
        Abaqus assembly object.
    instance_copy : PartInstance
        The copied instance.
    selected_faces : dict[str, tuple]
        Dictionary of selected faces for x, y, z directions.
    faces_1 : FaceArray
        Faces of the target instance.
    rve_size : np.ndarray
        RVE dimensions.
    """
    for direction in selected_faces.keys():
        sel_faces_1, sel_faces_2 = selected_faces[direction]
        sets_for_faces(a, sel_faces_1, faces_1, sel_faces_2, rve_size, direction)

        dir_offset = {'x': np.array([1, 0, 0]),
                      'y': np.array([0, 1, 0]),
                      'z': np.array([0, 0, 1])}
        offdist = rve_size * dir_offset[direction]

        for inum in range(len(sel_faces_1)):
            set_name_1 = f'set-target-{direction}-plus-{inum + 1}'
            set_name_2 = f'set-target-{direction}-minu-{inum + 1}'
            set_name_3 = f'set-source-{direction}-plus-{inum + 1}'

            f3_edges = a.sets[set_name_3].faces[0].getEdges()
            edge_nodes = instance_copy.nodes[0:0]

            for index in f3_edges:
                nodes = instance_copy.edges[index].getNodes()
                for i, inode in enumerate(nodes):
                    if len(nodes) <= 15 or i % 2 == 0:
                        edge_nodes += instance_copy.nodes[inode.label - 1:inode.label]

            set_3 = a.Set(name='set-nodes', nodes=edge_nodes)

            node_coords_1, node_coords_2 = [], []
            for inode in set_3.nodes:
                x, y, z = inode.coordinates
                node_coords_1.append((x - rve_size[0], y, z))
                node_coords_2.append((x - offdist[0] - rve_size[0],
                                      y - offdist[1],
                                      z - offdist[2]))

            target_face_1 = a.sets[set_name_1].faces[0]
            target_face_2 = a.sets[set_name_2].faces[0]
            source_face = a.sets[set_name_3]

            a.copyMeshPattern(faces=source_face, targetFace=target_face_1,
                              nodes=set_3, coordinates=tuple(node_coords_1))
            a.copyMeshPattern(faces=source_face, targetFace=target_face_2,
                              nodes=set_3, coordinates=tuple(node_coords_2))

            a.deleteSets(setNames=('set-nodes', set_name_1, set_name_2, set_name_3,))


# ======================================================================================================================
def periodic_mesh(ins_name: str,
                  rs_low: np.ndarray,
                  rs_upp: np.ndarray,
                  msh_size: float,
                  anal_type: str,
                  model_name: str = 'Model-1') -> tuple[bool, int]:
    """
    Generate periodic meshes with target/source faces in X, Y, Z directions.

    Parameters
    ----------
    ins_name : str
        The name of the instance to mesh.
    rs_low : np.ndarray
        Lower bound of the RVE domain.
    rs_upp : np.ndarray
        Upper bound of the RVE domain.
    msh_size : float
        Target mesh element size.
    anal_type : str
        Analysis type ('Elastic', 'Thermal Expansion', 'Conductivity').
    model_name : str, optional
        Abaqus model name (default 'Model-1').

    Returns
    -------
    tuple[bool, int]
        (Success flag, number of unmeshed cells)
    """
    cur_model = mdb.models[model_name]
    a = cur_model.rootAssembly
    instance = a.instances[ins_name]

    rve_size = np.array(rs_upp - rs_low, dtype=float)
    mesh_var = msh_size * 0.01

    instance_copy = mesh_instance(a, instance, msh_size, rve_size, anal_type)
    faces_1, faces_2 = instance.faces, instance_copy.faces

    def select_faces(faces, direction: str, bound: np.ndarray, tol: float):
        comp = {'x': 0, 'y': 1, 'z': 2}[direction]
        return faces.getByBoundingBox(
            **{f'{direction}Min': bound[comp] - tol, f'{direction}Max': bound[comp] + tol}
        )

    shift = np.array([1, 0, 0]) * rve_size
    selected_faces = {
        'x': (select_faces(faces_1, 'x', rs_upp, mesh_var), select_faces(faces_2, 'x', rs_upp + shift, mesh_var)),
        'y': (select_faces(faces_1, 'y', rs_upp, mesh_var), select_faces(faces_2, 'y', rs_upp + shift, mesh_var)),
        'z': (select_faces(faces_1, 'z', rs_upp, mesh_var), select_faces(faces_2, 'z', rs_upp + shift, mesh_var))
    }

    copy_mesh(a, instance_copy, selected_faces, faces_1, rve_size)

    try:
        a.generateMesh(regions=(instance, ))
        if anal_type.lower() == "elasto_plastic":
            elemType1 = mesh.ElemType(elemCode=C3D20R, elemLibrary=STANDARD)
            elemType2 = mesh.ElemType(elemCode=C3D15, elemLibrary=STANDARD)
            elemType3 = mesh.ElemType(elemCode=C3D10, elemLibrary=STANDARD, secondOrderAccuracy=ON,
                                      distortionControl=DEFAULT)
            a.setElementType(regions=(instance.cells, ), elemTypes=(elemType1, elemType2, elemType3))
    except Exception as e:
        print("[Error] Mesh generation failed:", e)
        return False, -1

    del a.features[instance_copy.name]

    unmeshed_cells = [cell for cell in instance.cells if not cell.getElements()]
    total_cells = len(instance.cells)
    num_unmeshed = len(unmeshed_cells)

    success = num_unmeshed == 0
    if not success:
        print(f"[Warning] Incomplete meshing: {num_unmeshed}/{total_cells} cells not meshed.")

    return success, num_unmeshed
