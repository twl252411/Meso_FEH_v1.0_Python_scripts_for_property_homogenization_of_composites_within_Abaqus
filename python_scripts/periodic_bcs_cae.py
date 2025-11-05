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

For integration into a plugin or GUI, the functions are modularized and can be reused individually or as a pipeline.

"""


# ======================================================================================================================
#
# Import necessary modules from Abaqus
from abaqus import *
from caeModules import *
from abaqusConstants import *
import numpy as np


# ======================================================================================================================
#
from abaqus import *
from caeModules import *
from abaqusConstants import *
import numpy as np
from typing import Any, List, Tuple, Union

def geometry_set(a: any, geom_name: str, geom: Union, low_geom_list: List, edge: bool = False) -> np.ndarray:
    """
    Creates a geometric set (either a face set or an edge set) in an Abaqus assembly
    and returns the nodes associated with that geometry.

    Parameters
    ----------
    a : Any
        Abaqus assembly object in which the set will be created.
    geom_name : str
        Name to assign to the created set.
    geom : Union
        Geometry entities (faces or edges) to include in the set.
    low_geom_list : List
        Lower-dimensional geometries to exclude:
        - Vertices when creating an edge set.
        - Edges when creating a face set.
    edge : bool, optional
        If True, creates an edge set; if False, creates a face set. Default is False.

    Returns
    -------
    np.ndarray
        Array of nodes associated with the created geometric set.

    Notes
    -----
    - This function uses Abaqus' `Set` method to group geometric entities.
    - Returned nodes can be used for applying boundary conditions or extracting mesh data.
    """
    if edge:
        geom_set = a.Set(edges=geom, xVertices=low_geom_list, name=geom_name)
    else:
        geom_set = a.Set(faces=geom, xEdges=low_geom_list, name=geom_name)
    return geom_set.nodes


def node_set(a: any, node_label: int, ind: int, all_nodes: list, set_prefix: str) -> None:
    """
    Creates a named node set in an Abaqus assembly for a single node.

    Parameters
    ----------
    a : Any
        Abaqus assembly object where the node set will be created.
    node_label : int
        Label (ID) of the node to include in the set.
    ind : int
        Index appended to the set name for unique identification.
    all_nodes : List
        List of all nodes available in the assembly.
    set_prefix : str
        Prefix used when naming the node set (e.g., "Set-V", "Set-E").

    Returns
    -------
    None

    Notes
    -----
    - This function creates a node set named ``{set_prefix}-{ind}``.
    - Node labels are assumed to start at 1, consistent with Abaqus indexing.
    - The created set can be used later for applying boundary conditions
      or referencing specific nodes in the model.
    """
    node_label = int(node_label)
    a.Set(nodes=all_nodes[node_label - 1:node_label], name=f'{set_prefix}-{ind}')


def sort_nodes(nodes_geometry: list) -> np.ndarray:
    """
    Sorts a list of Abaqus node objects by their X, Y, and Z coordinates.

    Parameters
    ----------
    nodes_geometry : List
        List of Abaqus node objects, each containing 'coordinates' and 'label' attributes.

    Returns
    -------
    np.ndarray
        NumPy array of shape (num_nodes, 4), where each row contains:
        [x, y, z, node_label], sorted in ascending order by X, then Y, then Z.

    Notes
    -----
    - Sorting follows lexicographical order on (X, Y, Z) coordinates.
    - This function is typically used before applying geometric grouping
      or periodic boundary condition matching.
    """
    nodes_array = np.array([
        (inode.coordinates[0], inode.coordinates[1], inode.coordinates[2], inode.label)
        for inode in nodes_geometry
    ])
    return nodes_array[np.lexsort((nodes_array[:, 2], nodes_array[:, 1], nodes_array[:, 0]))]


def face_node_match(rve_size: np.ndarray, inode: Any, face_nodes: List[Any], dir_id: int) -> int:
    """
    Finds the corresponding (periodic) node on the opposite face of an RVE along a specified direction.

    Parameters
    ----------
    rve_size : np.ndarray
        Array of the RVE dimensions [Lx, Ly, Lz].
    inode : Any
        Node object located on one face of the RVE.
    face_nodes : List[Any]
        List of node objects on the opposite face.
    dir_id : int
        Direction index (0 for X, 1 for Y, 2 for Z).

    Returns
    -------
    int
        Label (ID) of the matching node on the opposite face.

    Notes
    -----
    - The algorithm searches for the node that minimizes the distance between
      `inode` and each candidate node on the opposite face, accounting for periodic wrapping.
    - Suitable for constructing periodic boundary condition (PBC) node pairs in 3D RVEs.
    """
    min_dist = rve_size[dir_id]
    jlabel = inode.label
    for jnode in face_nodes:
        dist = np.linalg.norm(np.array(inode.coordinates) - np.array(jnode.coordinates)) - rve_size[dir_id]
        if dist < min_dist:
            min_dist = dist
            jlabel = jnode.label
    return jlabel


def pbc_equations(cur_model: Any, directions: List[str], set_v1: str, set_v2: str,
                  set_rp: str, step_num: int, vertice: bool = False) -> None:
    """
    Applies periodic boundary conditions (PBCs) as linear constraint equations in Abaqus.

    Parameters
    ----------
    cur_model : Any
        The current Abaqus model object where the equations will be created.
    directions : List[str]
        List of direction identifiers (e.g., ['x', 'y', 'z']) used for naming constraint equations.
    set_v1 : str
        Name of the first node set (typically on the "minus" side of the RVE).
    set_v2 : str
        Name of the second node set (typically on the "plus" side of the RVE).
    set_rp : str
        Name of the reference point set corresponding to the same direction.
    step_num : int
        Step index for naming or iteration tracking in the constraint definition.
    vertice : bool, optional
        Whether the node set represents vertices (default is False).

    Returns
    -------
    None
        This function creates constraint equations directly in the Abaqus model.

    Notes
    -----
    - The constraint equation enforces the relationship:
          U_v2 - U_v1 = U_rp
      for each direction.
    - When `vertice=True`, the function omits the step index suffix in node set names.
    - Typically used in RVE analyses to impose periodic displacement constraints.
    """
    for idx, direction in enumerate(directions, 1):
        if len(directions) == 1:
            idx = 11
        name = f'{direction}-{step_num}'
        terms = (
            (1.0, set_v1 + ('' if vertice else f'-{step_num}'), idx),
            (-1.0, set_v2 + ('' if vertice else f'-{step_num}'), idx),
            (-1.0, set_rp, idx)
        )
        cur_model.Equation(name=name, terms=terms)


def reference_point(a: any, rs_low: Union[Tuple[float, float, float], np.ndarray],
    rs_upp: Union[Tuple[float, float, float], np.ndarray]) -> list:
    """
    Create reference points outside the RVE domain for applying PBCs.

    :param a: Abaqus assembly object.
    :param rs_low: Lower corner coordinates of RVE bounding box.
    :param rs_upp: Upper corner coordinates of RVE bounding box.
    :return: List of sets for reference points along X, Y, Z directions.
    """
    ref1 = a.ReferencePoint(point=(rs_upp[0]*1.1, (rs_upp[1]+rs_low[1])/2, (rs_upp[2]+rs_low[2])/2))
    ref2 = a.ReferencePoint(point=((rs_upp[0]+rs_low[0])/2, rs_upp[1]*1.1, (rs_upp[2]+rs_low[2])/2))
    ref3 = a.ReferencePoint(point=((rs_upp[0]+rs_low[0])/2, (rs_upp[1]+rs_low[1])/2, rs_upp[2]*1.1))

    region1 = a.Set(referencePoints=(a.referencePoints[ref1.id],), name='set-rp-1')
    region2 = a.Set(referencePoints=(a.referencePoints[ref2.id],), name='set-rp-2')
    region3 = a.Set(referencePoints=(a.referencePoints[ref3.id],), name='set-rp-3')

    return [region1, region2, region3]


def get_face_ed_vertices(a: Any, rs_low: np.ndarray, rs_upp: np.ndarray, ins_name: str) -> List[Any]:
    """
    Create three reference points outside the RVE domain for applying boundary conditions,
    such as periodic constraints or macroscopic strain control.

    Parameters
    ----------
    a : Any
        Abaqus assembly object.
    rs_low : tuple or np.ndarray
        Lower corner coordinates of the RVE bounding box, e.g., (x_min, y_min, z_min).
    rs_upp : tuple or np.ndarray
        Upper corner coordinates of the RVE bounding box, e.g., (x_max, y_max, z_max).

    Returns
    -------
    list of Region
        A list of three reference point sets [set-rp-1, set-rp-2, set-rp-3],
        corresponding to the X, Y, and Z directions respectively.

    Notes
    -----
    - Each reference point is created outside the RVE (10% beyond the bounding box).
    - These reference points are typically used to impose macroscopic
      displacement, strain, or temperature gradients under periodic boundary conditions.
    """
    tol = 1e-3
    faces, edges, vertices = a.instances[ins_name].faces, a.instances[ins_name].edges, a.instances[ins_name].vertices

    # Vertex coordinates (8 cube corners)
    vertex_coords = [(rs_low[0], rs_upp[1], rs_upp[2]), (rs_upp[0], rs_upp[1], rs_upp[2]),
                     (rs_upp[0], rs_upp[1], rs_low[2]), (rs_low[0], rs_upp[1], rs_low[2]),
                     (rs_low[0], rs_low[1], rs_upp[2]), (rs_upp[0], rs_low[1], rs_upp[2]),
                     (rs_upp[0], rs_low[1], rs_low[2]), (rs_low[0], rs_low[1], rs_low[2])]
    vertex_objs = [vertices.findAt((pt, )) for pt in vertex_coords]

    # Define 6 surfaces using bounding boxes
    face_defs = {'ls': faces.getByBoundingBox(xMin=rs_low[0] - tol, xMax=rs_low[0] + tol),
                 'rs': faces.getByBoundingBox(xMin=rs_upp[0] - tol, xMax=rs_upp[0] + tol),
                 'ds': faces.getByBoundingBox(yMin=rs_low[1] - tol, yMax=rs_low[1] + tol),
                 'ts': faces.getByBoundingBox(yMin=rs_upp[1] - tol, yMax=rs_upp[1] + tol),
                 'bs': faces.getByBoundingBox(zMin=rs_low[2] - tol, zMax=rs_low[2] + tol),
                 'fs': faces.getByBoundingBox(zMin=rs_upp[2] - tol, zMax=rs_upp[2] + tol),
                 }

    face_ed_defs = {
        'ls': edges.getByBoundingBox(xMin=rs_low[0] - tol, xMax=rs_low[0] + tol, yMin=rs_low[1] - tol, yMax=rs_low[1] + tol) +
        edges.getByBoundingBox(xMin=rs_low[0] - tol, xMax=rs_low[0] + tol, yMin=rs_upp[1] - tol, yMax=rs_upp[1] + tol) +
        edges.getByBoundingBox(xMin=rs_low[0] - tol, xMax=rs_low[0] + tol, zMin=rs_low[2] - tol, zMax=rs_low[2] + tol) +
        edges.getByBoundingBox(xMin=rs_low[0] - tol, xMax=rs_low[0] + tol, zMin=rs_upp[2] - tol, zMax=rs_upp[2] + tol),
        'rs': edges.getByBoundingBox(xMin=rs_upp[0] - tol, xMax=rs_upp[0] + tol, yMin=rs_low[1] - tol, yMax=rs_low[1] + tol) +
        edges.getByBoundingBox(xMin=rs_upp[0] - tol, xMax=rs_upp[0] + tol, yMin=rs_upp[1] - tol, yMax=rs_upp[1] + tol) +
        edges.getByBoundingBox(xMin=rs_upp[0] - tol, xMax=rs_upp[0] + tol, zMin=rs_low[2] - tol, zMax=rs_low[2] + tol) +
        edges.getByBoundingBox(xMin=rs_upp[0] - tol, xMax=rs_upp[0] + tol, zMin=rs_upp[2] - tol, zMax=rs_upp[2] + tol),
        'ds': edges.getByBoundingBox(yMin=rs_low[1] - tol, yMax=rs_low[1] + tol, xMin=rs_low[0] - tol, xMax=rs_low[0] + tol) +
        edges.getByBoundingBox(yMin=rs_low[1] - tol, yMax=rs_low[1] + tol, xMin=rs_upp[0] - tol, xMax=rs_upp[0] + tol) +
        edges.getByBoundingBox(yMin=rs_low[1] - tol, yMax=rs_low[1] + tol, zMin=rs_low[2] - tol, zMax=rs_low[2] + tol) +
        edges.getByBoundingBox(yMin=rs_low[1] - tol, yMax=rs_low[1] + tol, zMin=rs_upp[2] - tol, zMax=rs_upp[2] + tol),
        'ts': edges.getByBoundingBox(yMin=rs_upp[1] - tol, yMax=rs_upp[1] + tol, xMin=rs_low[0] - tol, xMax=rs_low[0] + tol) +
        edges.getByBoundingBox(yMin=rs_upp[1] - tol, yMax=rs_upp[1] + tol, xMin=rs_upp[0] - tol, xMax=rs_upp[0] + tol) +
        edges.getByBoundingBox(yMin=rs_upp[1] - tol, yMax=rs_upp[1] + tol, zMin=rs_low[2] - tol, zMax=rs_low[2] + tol) +
        edges.getByBoundingBox(yMin=rs_upp[1] - tol, yMax=rs_upp[1] + tol, zMin=rs_upp[2] - tol, zMax=rs_upp[2] + tol),
        'bs': edges.getByBoundingBox(zMin=rs_low[2] - tol, zMax=rs_low[2] + tol, xMin=rs_low[0] - tol, xMax=rs_low[0] + tol) +
        edges.getByBoundingBox(zMin=rs_low[2] - tol, zMax=rs_low[2] + tol, xMin=rs_upp[0] - tol, xMax=rs_upp[0] + tol) +
        edges.getByBoundingBox(zMin=rs_low[2] - tol, zMax=rs_low[2] + tol, yMin=rs_low[1] - tol, yMax=rs_low[1] + tol) +
        edges.getByBoundingBox(zMin=rs_low[2] - tol, zMax=rs_low[2] + tol, yMin=rs_upp[1] - tol, yMax=rs_upp[1] + tol),
        'fs': edges.getByBoundingBox(zMin=rs_upp[2] - tol, zMax=rs_upp[2] + tol, xMin=rs_low[0] - tol, xMax=rs_low[0] + tol) +
        edges.getByBoundingBox(zMin=rs_upp[2] - tol, zMax=rs_upp[2] + tol, xMin=rs_upp[0] - tol, xMax=rs_upp[0] + tol) +
        edges.getByBoundingBox(zMin=rs_upp[2] - tol, zMax=rs_upp[2] + tol, yMin=rs_low[1] - tol, yMax=rs_low[1] + tol) +
        edges.getByBoundingBox(zMin=rs_upp[2] - tol, zMax=rs_upp[2] + tol, yMin=rs_upp[1] - tol, yMax=rs_upp[1] + tol)
        }

    ed_defs = {'ed_ab': [0, 1], 'ed_bc': [1, 2], 'ed_cd': [2, 3], 'ed_da': [3, 0],
                 'ed_aa1': [0, 4], 'ed_bb1': [1, 5], 'ed_cc1': [2, 6], 'ed_dd1': [3, 7],
                 'ed_a1b1': [4, 5], 'ed_b1c1': [5, 6], 'ed_c1d1': [6, 7], 'ed_d1a1': [7, 4],
                 }

    # Use cylinders to get edges and related vertices
    ed_objs = {}
    ed_vert_objs = {}
    for name, (i1, i2) in ed_defs.items():
        ed_objs[name] = edges.getByBoundingCylinder(center1=vertex_coords[i1], center2=vertex_coords[i2], radius=tol)
        ed_vert_objs[name] = vertices.findAt((vertex_coords[i1], )) + vertices.findAt((vertex_coords[i2], ))

    # Create node sets
    face_nodes = {}
    ed_nodes = {}
    for face_name in face_defs:
        face_nodes[face_name] = geometry_set(a, face_name, face_defs[face_name], face_ed_defs[face_name])
    for ed_name in ed_objs:
        ed_nodes[ed_name] = geometry_set(a, ed_name, ed_objs[ed_name], [ed_vert_objs[ed_name]], edge=True)

    # Clean up previously created sets
    for name in list(face_nodes.keys()) + list(ed_nodes.keys()):
        if name in a.sets:
            del a.sets[name]

    return face_nodes, ed_nodes, vertex_objs


# ======================================================================================================================
#
def imposing_pbc(rs_low: np.ndarray, rs_upp: np.ndarray, ins_name: str, disp_ep: float = 0,
                 anal_type: str = 'elastic', model_name: str = 'Model-1') -> Any:
    """
    Impose periodic boundary conditions (PBCs) on a given instance within an Abaqus model.

    Parameters
    ----------
    rs_low : array_like
        Lower corner coordinates of the RVE bounding box, e.g., (x_min, y_min, z_min).
    rs_upp : array_like
        Upper corner coordinates of the RVE bounding box, e.g., (x_max, y_max, z_max).
    ins_name : str
        Name of the instance in the model to which PBCs are applied.
    disp_ep : float, optional
        Prescribed macroscopic displacement, strain, or temperature difference, depending on the analysis type.
    anal_type : str, optional
        Type of analysis to perform. Options are:
        - 'elastic'          : Mechanical PBC for displacement-based homogenization.
        - 'thermal_expansion': Thermo-mechanical coupling with expansion.
        - 'conductivity'     : Thermal PBC for heat transfer.
        Default is 'elastic'.
    model_name : str, optional
        Name of the Abaqus model containing the instance. Default is 'Model-1'.

    Returns
    -------
    None
        The function modifies the current Abaqus model in place by imposing periodic
        constraints, creating reference points, and applying the corresponding boundary
        conditions.

    Notes
    -----
    - This function automatically detects the analysis type and applies PBCs accordingly.
    - For mechanical analysis, displacement-based periodic constraints are generated.
    - For thermal or conductivity analyses, temperature-based equations are applied.
    - Reference points are created outside the RVE domain for macro loading control.
    """
    # ==================================================================================================================
    #
    session.journalOptions.setValues(replayGeometry=INDEX, recoverGeometry=INDEX)
    cur_model = mdb.models[model_name]
    a = cur_model.rootAssembly
    all_nodes = a.instances[ins_name].nodes

    rve_size = np.array(rs_upp) - np.array(rs_low)

    # ================================================ # Reference points ==============================================
    #
    regions = reference_point(a, rs_low, rs_upp)

    # ==================================================================================================================
    #
    face_nodes, ed_nodes, vertex_objs = get_face_ed_vertices(a, rs_low, rs_upp, ins_name)

    # ==================================================================================================================
    #
    if anal_type == "thermal_conductivity":
        pbc_data = {'direction': [f'equation-rs-ls'], 'set_v1': f'{ins_name}-set-rs',
                    'set_v2': f'{ins_name}-set-ls', 'set_rp': 'set-rp-1'}
    else:
        pbc_data = {'direction': [f'equation-rs-ls-x', f'equation-rs-ls-y', f'equation-rs-ls-z'],
                    'set_v1': f'{ins_name}-set-rs', 'set_v2': f'{ins_name}-set-ls', 'set_rp': 'set-rp-1'}
    dir_id = 0
    # Apply periodic boundary conditions between surfaces right and left in x, y, and z directions
    for idx, inode in enumerate(face_nodes['rs'], 1):
        jlabel = face_node_match(rve_size, inode, face_nodes['ls'], dir_id)
        node_set(a, inode.label, idx, all_nodes, pbc_data['set_v1'])
        node_set(a, jlabel, idx, all_nodes, pbc_data['set_v2'])
        pbc_equations(cur_model, pbc_data['direction'], pbc_data['set_v1'], pbc_data['set_v2'], pbc_data['set_rp'], idx)
    #
    if anal_type == "thermal_conductivity":
        pbc_data = {'direction': [f'equation-ts-ds'], 'set_v1': f'{ins_name}-set-ts',
                    'set_v2': f'{ins_name}-set-ds', 'set_rp': 'set-rp-2'}
    else:
        pbc_data = {'direction': [f'equation-ts-ds-x', f'equation-ts-ds-y', f'equation-ts-ds-z'],
                    'set_v1': f'{ins_name}-set-ts', 'set_v2': f'{ins_name}-set-ds', 'set_rp': 'set-rp-2'}
    dir_id = 1
    # Apply periodic boundary conditions between surfaces right and left in x, y, and z directions
    for idx, inode in enumerate(face_nodes['ts'], 1):
        jlabel = face_node_match(rve_size, inode, face_nodes['ds'], dir_id)
        node_set(a, inode.label, idx, all_nodes, pbc_data['set_v1'])
        node_set(a, jlabel, idx, all_nodes, pbc_data['set_v2'])
        pbc_equations(cur_model, pbc_data['direction'], pbc_data['set_v1'], pbc_data['set_v2'], pbc_data['set_rp'], idx)
    #
    if anal_type == "thermal_conductivity":
        pbc_data = {'direction': [f'equation-fs-bs'], 'set_v1': f'{ins_name}-set-fs',
                    'set_v2': f'{ins_name}-set-bs', 'set_rp': 'set-rp-3'}
    else:
        pbc_data = {'direction': [f'equation-fs-bs-x', f'equation-fs-bs-y', f'equation-fs-bs-z'],
                    'set_v1': f'{ins_name}-set-fs', 'set_v2': f'{ins_name}-set-bs', 'set_rp': 'set-rp-3'}
    # Sort nodes for surfaces front and rear
    dir_id = 2
    # Apply periodic boundary conditions between surfaces right and left in x, y, and z directions
    for idx, inode in enumerate(face_nodes['fs'], 1):
        jlabel = face_node_match(rve_size, inode, face_nodes['bs'], dir_id)
        node_set(a, inode.label, idx, all_nodes, pbc_data['set_v1'])
        node_set(a, jlabel, idx, all_nodes, pbc_data['set_v2'])
        pbc_equations(cur_model, pbc_data['direction'], pbc_data['set_v1'], pbc_data['set_v2'], pbc_data['set_rp'], idx)

    # ==================================================================================================================
    #
    if anal_type == "thermal_conductivity":
        pbc_data = [{'direction': [f'equation-ed_ab-ed_cd'], 'set_v1': f'{ins_name}-set-ed_ab',
                     'set_v2': f'{ins_name}-set-ed_cd', 'set_rp': 'set-rp-3'},
                    {'direction': [f'equation-ed_a1b1-ed_c1d1'], 'set_v1': f'{ins_name}-set-ed_a1b1',
                     'set_v2': f'{ins_name}-set-ed_c1d1', 'set_rp': 'set-rp-3'},
                    {'direction': [f'equation-ed_cd-ed_c1d1'], 'set_v1': f'{ins_name}-set-ed_cd',
                     'set_v2': f'{ins_name}-set-ed_c1d1', 'set_rp': 'set-rp-2'}]
    else:
        pbc_data = [{'direction': [f'equation-ed_ab-ed_cd-x', f'equation-ed_ab-ed_cd-y', f'equation-ed_ab-ed_cd-z'],
                     'set_v1': f'{ins_name}-set-ed_ab', 'set_v2': f'{ins_name}-set-ed_cd', 'set_rp': 'set-rp-3'},
                    {'direction': [f'equation-ed_a1b1-ed_c1d1-x', f'equation-ed_a1b1-ed_c1d1-y', f'equation-ed_a1b1-ed_c1d1-z'],
                     'set_v1': f'{ins_name}-set-ed_a1b1', 'set_v2': f'{ins_name}-set-ed_c1d1', 'set_rp': 'set-rp-3'},
                    {'direction': [f'equation-ed_cd-ed_c1d1-x', f'equation-ed_cd-ed_c1d1-y', f'equation-ed_cd-ed_c1d1-z'],
                     'set_v1': f'{ins_name}-set-ed_cd', 'set_v2': f'{ins_name}-set-ed_c1d1', 'set_rp': 'set-rp-2'}]
    # Sort nodes for edges ab, cd, a1b1, c1d1
    nodes_array_sorted_1 = sort_nodes(ed_nodes['ed_ab'])
    nodes_array_sorted_2 = sort_nodes(ed_nodes['ed_cd'])
    nodes_array_sorted_3 = sort_nodes(ed_nodes['ed_a1b1'])
    nodes_array_sorted_4 = sort_nodes(ed_nodes['ed_c1d1'])
    # Define Pb1c1s for edges ab, cd, a1b1, c1d1
    for i in range(nodes_array_sorted_1.shape[0]):
        node_set(a, nodes_array_sorted_1[i, 3], i+1, all_nodes, f'{ins_name}-set-ed_ab')
        node_set(a, nodes_array_sorted_2[i, 3], i+1, all_nodes, f'{ins_name}-set-ed_cd')
        node_set(a, nodes_array_sorted_3[i, 3], i+1, all_nodes, f'{ins_name}-set-ed_a1b1')
        node_set(a, nodes_array_sorted_4[i, 3], i+1, all_nodes, f'{ins_name}-set-ed_c1d1')
    # Apply periodic boundary conditions between edges ab, cd, a1b1, c1d1 in x, y, and z directions
    for i in range(nodes_array_sorted_1.shape[0]):
        for pbc in pbc_data:
            pbc_equations(cur_model, pbc['direction'], pbc['set_v1'], pbc['set_v2'], pbc['set_rp'], i + 1)
    #
    if anal_type == "thermal_conductivity":
        pbc_data = [{'direction': [f'equation-ed_bc-ed_da'], 'set_v1': f'{ins_name}-set-ed_bc',
                     'set_v2': f'{ins_name}-set-ed_da', 'set_rp': 'set-rp-1'},
                    {'direction': [f'equation-ed_b1c1-ed_d1a1'], 'set_v1': f'{ins_name}-set-ed_b1c1',
                     'set_v2': f'{ins_name}-set-ed_d1a1', 'set_rp': 'set-rp-1'},
                    {'direction': [f'equation-ed_da-ed_d1a1'], 'set_v1': f'{ins_name}-set-ed_da',
                     'set_v2': f'{ins_name}-set-ed_d1a1', 'set_rp': 'set-rp-2'}]
    else:
        pbc_data = [{'direction': [f'equation-ed_bc-ed_da-x', f'equation-ed_bc-ed_da-y', f'equation-ed_bc-ed_da-z'],
                     'set_v1': f'{ins_name}-set-ed_bc', 'set_v2': f'{ins_name}-set-ed_da', 'set_rp': 'set-rp-1'},
                    {'direction': [f'equation-ed_b1c1-ed_d1a1-x', f'equation-ed_b1c1-ed_d1a1-y', f'equation-ed_b1c1-ed_d1a1-z'],
                     'set_v1': f'{ins_name}-set-ed_b1c1', 'set_v2': f'{ins_name}-set-ed_d1a1', 'set_rp': 'set-rp-1'},
                    {'direction': [f'equation-ed_da-ed_d1a1-x', f'equation-ed_da-ed_d1a1-y', f'equation-ed_da-ed_d1a1-z'],
                     'set_v1': f'{ins_name}-set-ed_da', 'set_v2': f'{ins_name}-set-ed_d1a1', 'set_rp': 'set-rp-2'}]
    # Sort nodes for edges b1c1, da, b1c1, d1a1
    nodes_array_sorted_1 = sort_nodes(ed_nodes['ed_bc'])
    nodes_array_sorted_2 = sort_nodes(ed_nodes['ed_da'])
    nodes_array_sorted_3 = sort_nodes(ed_nodes['ed_b1c1'])
    nodes_array_sorted_4 = sort_nodes(ed_nodes['ed_d1a1'])
    # Define Pb1c1s for edges da, b1c1, b1c1, and d1a1
    for i in range(nodes_array_sorted_1.shape[0]):
        node_set(a, nodes_array_sorted_1[i, 3], i+1, all_nodes, f'{ins_name}-set-ed_bc')
        node_set(a, nodes_array_sorted_2[i, 3], i+1, all_nodes, f'{ins_name}-set-ed_da')
        node_set(a, nodes_array_sorted_3[i, 3], i+1, all_nodes, f'{ins_name}-set-ed_b1c1')
        node_set(a, nodes_array_sorted_4[i, 3], i+1, all_nodes, f'{ins_name}-set-ed_d1a1')
    # Apply periodic boundary conditions between edges da, b1c1, b1c1, and d1a1 in x, y, and z directions
    for i in range(nodes_array_sorted_1.shape[0]):
        for pbc in pbc_data:
            pbc_equations(cur_model, pbc['direction'], pbc['set_v1'], pbc['set_v2'], pbc['set_rp'], i + 1)
    #
    if anal_type == "thermal_conductivity":
        pbc_data = [{'direction': [f'equation-ed_bb1-ed_aa1'], 'set_v1': f'{ins_name}-set-ed_bb1',
                     'set_v2': f'{ins_name}-set-ed_aa1', 'set_rp': 'set-rp-1'},
                    {'direction': [f'equation-ed_cc1-ed_dd1'], 'set_v1': f'{ins_name}-set-ed_cc1',
                     'set_v2': f'{ins_name}-set-ed_dd1', 'set_rp': 'set-rp-1'},
                    {'direction': [f'equation-ed_aa1-ed_dd1'], 'set_v1': f'{ins_name}-set-ed_aa1',
                     'set_v2': f'{ins_name}-set-ed_dd1', 'set_rp': 'set-rp-3'}]
    else:
        pbc_data = [{'direction': [f'equation-ed_bb1-ed_aa1-x', f'equation-ed_bb1-ed_aa1-y', f'equation-ed_bb1-ed_aa1-z'],
                     'set_v1': f'{ins_name}-set-ed_bb1', 'set_v2': f'{ins_name}-set-ed_aa1', 'set_rp': 'set-rp-1'},
                    {'direction': [f'equation-ed_cc1-ed_dd1-x', f'equation-ed_cc1-ed_dd1-y', f'equation-ed_cc1-ed_dd1-z'],
                     'set_v1': f'{ins_name}-set-ed_cc1', 'set_v2': f'{ins_name}-set-ed_dd1', 'set_rp': 'set-rp-1'},
                    {'direction': [f'equation-ed_aa1-ed_dd1-x', f'equation-ed_aa1-ed_dd1-y', f'equation-ed_aa1-ed_dd1-z'],
                     'set_v1': f'{ins_name}-set-ed_aa1', 'set_v2': f'{ins_name}-set-ed_dd1', 'set_rp': 'set-rp-3'}]
    # Sort nodes for edges aa1, bb1, cc1, dd1
    nodes_array_sorted_1 = sort_nodes(ed_nodes['ed_aa1'])
    nodes_array_sorted_2 = sort_nodes(ed_nodes['ed_bb1'])
    nodes_array_sorted_3 = sort_nodes(ed_nodes['ed_cc1'])
    nodes_array_sorted_4 = sort_nodes(ed_nodes['ed_dd1'])
    # Define Pb1c1s for edges aa1, bb1, cc1, and dd1
    for i in range(nodes_array_sorted_1.shape[0]):
        node_set(a, nodes_array_sorted_1[i, 3], i+1, all_nodes, f'{ins_name}-set-ed_aa1')
        node_set(a, nodes_array_sorted_2[i, 3], i+1, all_nodes, f'{ins_name}-set-ed_bb1')
        node_set(a, nodes_array_sorted_3[i, 3], i+1, all_nodes, f'{ins_name}-set-ed_cc1')
        node_set(a, nodes_array_sorted_4[i, 3], i+1, all_nodes, f'{ins_name}-set-ed_dd1')
    # Apply periodic boundary conditions between edges aa1, bb1, cc1, and dd1 in x, y, and z directions
    for i in range(nodes_array_sorted_1.shape[0]):
        for pbc in pbc_data:
            pbc_equations(cur_model, pbc['direction'], pbc['set_v1'], pbc['set_v2'], pbc['set_rp'], i + 1)
    #
    # ==================================================================================================================
    #
    # Create sets for vertices (8 vertices in total)
    for i in range(8):
        a.Set(vertices=(vertex_objs[i],), name=f'{ins_name}-set-vrt-{i + 1}')
    # Define periodic boundary conditions (Pb1c1) for the first set of vertice (X, Y, Z directions)
    if anal_type == "thermal_conductivity":
        pbc_data = [
            {'direction': [f'equation-vrt-1'], 'set_v1': f'{ins_name}-set-vrt-2', 'set_v2': f'{ins_name}-set-vrt-1', 'set_rp': 'set-rp-1'},
            {'direction': [f'equation-vrt-2'], 'set_v1': f'{ins_name}-set-vrt-3', 'set_v2': f'{ins_name}-set-vrt-4', 'set_rp': 'set-rp-1'},
            {'direction': [f'equation-vrt-3'], 'set_v1': f'{ins_name}-set-vrt-1', 'set_v2': f'{ins_name}-set-vrt-4', 'set_rp': 'set-rp-3'},
            {'direction': [f'equation-vrt-4'], 'set_v1': f'{ins_name}-set-vrt-6', 'set_v2': f'{ins_name}-set-vrt-5', 'set_rp': 'set-rp-1'},
            {'direction': [f'equation-vrt-5'], 'set_v1': f'{ins_name}-set-vrt-7', 'set_v2': f'{ins_name}-set-vrt-8', 'set_rp': 'set-rp-1'},
            {'direction': [f'equation-vrt-6'], 'set_v1': f'{ins_name}-set-vrt-5', 'set_v2': f'{ins_name}-set-vrt-8', 'set_rp': 'set-rp-3'},
            {'direction': [f'equation-vrt-7'], 'set_v1': f'{ins_name}-set-vrt-4', 'set_v2': f'{ins_name}-set-vrt-8', 'set_rp': 'set-rp-2'}
        ]
    else:
        pbc_data = [
            {'direction': [f'equation-vrt-1-x', f'equation-vrt-1-y', f'equation-vrt-1-z'], 'set_v1': f'{ins_name}-set-vrt-2',
             'set_v2': f'{ins_name}-set-vrt-1', 'set_rp': 'set-rp-1'},
            {'direction': [f'equation-vrt-2-x', f'equation-vrt-2-y', f'equation-vrt-2-z'], 'set_v1': f'{ins_name}-set-vrt-3',
             'set_v2': f'{ins_name}-set-vrt-4', 'set_rp': 'set-rp-1'},
            {'direction': [f'equation-vrt-3-x', f'equation-vrt-3-y', f'equation-vrt-3-z'], 'set_v1': f'{ins_name}-set-vrt-1',
             'set_v2': f'{ins_name}-set-vrt-4', 'set_rp': 'set-rp-3'},
            {'direction': [f'equation-vrt-4-x', f'equation-vrt-4-y', f'equation-vrt-4-z'], 'set_v1': f'{ins_name}-set-vrt-6',
             'set_v2': f'{ins_name}-set-vrt-5', 'set_rp': 'set-rp-1'},
            {'direction': [f'equation-vrt-5-x', f'equation-vrt-5-y', f'equation-vrt-5-z'], 'set_v1': f'{ins_name}-set-vrt-7',
             'set_v2': f'{ins_name}-set-vrt-8', 'set_rp': 'set-rp-1'},
            {'direction': [f'equation-vrt-6-x', f'equation-vrt-6-y', f'equation-vrt-6-z'], 'set_v1': f'{ins_name}-set-vrt-5',
             'set_v2': f'{ins_name}-set-vrt-8', 'set_rp': 'set-rp-3'},
            {'direction': [f'equation-vrt-7-x', f'equation-vrt-7-y', f'equation-vrt-7-z'], 'set_v1': f'{ins_name}-set-vrt-4',
             'set_v2': f'{ins_name}-set-vrt-8', 'set_rp': 'set-rp-2'}
        ]
    # 调用函数为每组数据生成 Pb1c1 方程
    for ip, pbc in enumerate(pbc_data, 1):
        pbc_equations(cur_model, pbc['direction'], pbc['set_v1'], pbc['set_v2'], pbc['set_rp'], ip, True)

    # =================================================== # Apply loading ==============================================
    #
    disp_bc = rve_size  # Displacement boundary conditions (matching RVE size)
    temp_bc = rve_size  # Temperature boundary conditions (matching RVE size)
    # Define displacement/temperature values for each step and region
    region_fix = [a.sets[f'{ins_name}-set-vrt-8']]

    if anal_type.lower() == "elastic":
        displacement_1 = [[disp_bc[0], 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        displacement_2 = [[0.0, 0.0, 0.0], [0.0, disp_bc[1], 0.0], [0.0, 0.0, 0.0]]
        displacement_3 = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, disp_bc[2]]]
        displacement_4 = [[0.0, disp_bc[0] / 2.0, 0.0], [disp_bc[1] / 2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        displacement_5 = [[0.0, 0.0, disp_bc[0] / 2.0], [0.0, 0.0, 0.0], [disp_bc[2] / 2.0, 0.0, 0.0]]
        displacement_6 = [[0.0, 0.0, 0.0], [0.0, 0.0, disp_bc[1] / 2.0], [0.0, disp_bc[2] / 2.0, 0.0]]
        displacement_7 = [[0.0, 0.0, 0.0]]
        #
        displacement_steps = [
            {'step': 'Step-1', 'displacements': displacement_1, 'regions': regions},
            {'step': 'Step-2', 'displacements': displacement_2, 'regions': regions},
            {'step': 'Step-3', 'displacements': displacement_3, 'regions': regions},
            {'step': 'Step-4', 'displacements': displacement_4, 'regions': regions},
            {'step': 'Step-5', 'displacements': displacement_5, 'regions': regions},
            {'step': 'Step-6', 'displacements': displacement_6, 'regions': regions},
            {'step': 'Initial', 'displacements': displacement_7, 'regions': region_fix}]
        # Iterate through the steps
        for isp, step_data in enumerate(displacement_steps):
            step_name = step_data['step']
            displacements = step_data['displacements']
            for idx, region in enumerate(step_data['regions']):
                u1, u2, u3 = displacements[idx]
                # Create the boundary condition
                cur_model.DisplacementBC(name=f"BC-{isp * 3 + idx + 1}", createStepName=step_name, region=region, u1=u1, u2=u2, u3=u3,
                    ur1=UNSET, ur2=UNSET, ur3=UNSET, amplitude=UNSET, distributionType=UNIFORM, fieldName='', localCsys=None)

    elif anal_type.lower() == 'elasto_plastic':
        displacement_1 = [[disp_ep, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        displacement_2 = [[0.0, 0.0, 0.0]]
        #
        displacement_steps = [
            {'step': 'Step-1', 'displacements': displacement_1, 'regions': regions},
            {'step': 'Initial', 'displacements': displacement_2, 'regions': region_fix}]

        unset_indices = {0: 'u1', 1: 'u2', 2: 'u3'}
        # Iterate through the steps
        for isp, step_data in enumerate(displacement_steps):
            step_name = step_data['step']
            displacements = step_data['displacements']
            for idx, region in enumerate(step_data['regions']):
                u1, u2, u3 = displacements[idx]
                if isp == 0 and idx in unset_indices:
                    if unset_indices[idx] == 'u2': u2 = UNSET
                    if unset_indices[idx] == 'u3': u3 = UNSET

                # Create the boundary condition
                cur_model.DisplacementBC(name=f"BC-{isp * 3 + idx + 1}", createStepName=step_name, region=region, u1=u1, u2=u2, u3=u3,
                                         ur1=UNSET, ur2=UNSET, ur3=UNSET, amplitude=UNSET, distributionType=UNIFORM,
                                         fieldName='', localCsys=None)

    elif anal_type.lower() == "thermal_expansion":
        cur_model.Temperature(name='Predefined Field-1', createStepName='Initial', region=a.sets['set-t'], distributionType=UNIFORM,
            crossSectionDistribution=CONSTANT_THROUGH_THICKNESS, magnitudes=(0.0, ))
        cur_model.Temperature(name='Predefined Field-2', createStepName='Step-1', region=a.sets['set-t'], distributionType=UNIFORM,
            crossSectionDistribution=CONSTANT_THROUGH_THICKNESS, magnitudes=(1.0, ))

        displacement_1 = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        displacement_2 = [[0.0, 0.0, 0.0]]
        #
        displacement_steps = [
            {'step': 'Step-1', 'displacements': displacement_1, 'regions': regions},
            {'step': 'Initial', 'displacements': displacement_2, 'regions': region_fix}]

        unset_indices = {0: 'u1', 1: 'u2', 2: 'u3'}

        for isp, step_data in enumerate(displacement_steps):
            step_name = step_data['step']
            for idx, region in enumerate(step_data['regions']):
                u1, u2, u3 = step_data['displacements'][idx]
                #
                if isp == 0 and idx in unset_indices:
                    if unset_indices[idx] == 'u1': u1 = UNSET
                    if unset_indices[idx] == 'u2': u2 = UNSET
                    if unset_indices[idx] == 'u3': u3 = UNSET

                cur_model.DisplacementBC(name=f"BC-{isp * 3 + idx + 1}", createStepName=step_name, region=region,
                    u1=u1, u2=u2, u3=u3, ur1=UNSET, ur2=UNSET, ur3=UNSET, amplitude=UNSET, distributionType=UNIFORM,
                    fieldName='', localCsys=None)

    else:
        temperature_1 = [temp_bc[0], 0.0, 0.0]
        temperature_2 = [0.0, temp_bc[1], 0.0]
        temperature_3 = [0.0, 0.0, temp_bc[2]]
        temperature_4 = [0.0, 0.0, 0.0]
        #
        temperature_steps = [
            {'step': 'Step-1', 'temperature': temperature_1, 'regions': regions},
            {'step': 'Step-2', 'temperature': temperature_2, 'regions': regions},
            {'step': 'Step-3', 'temperature': temperature_3, 'regions': regions},
            {'step': 'Initial', 'temperature': temperature_4, 'regions': region_fix}]
        # Iterate through the steps
        for isp, step_data in enumerate(temperature_steps):
            step_name = step_data['step']
            temperature = step_data['temperature']
            for idx, region in enumerate(step_data['regions']):
                cur_model.TemperatureBC(name=f"BC-{isp * 3 + idx + 1}", createStepName=step_name, region=region, fixed=OFF,
                    distributionType=UNIFORM, fieldName='', magnitude=temperature[idx], amplitude=UNSET)

        cur_model.boundaryConditions['BC-1'].deactivate('Step-2')
        cur_model.boundaryConditions['BC-2'].deactivate('Step-2')
        cur_model.boundaryConditions['BC-3'].deactivate('Step-2')
        cur_model.boundaryConditions['BC-4'].deactivate('Step-3')
        cur_model.boundaryConditions['BC-5'].deactivate('Step-3')
        cur_model.boundaryConditions['BC-6'].deactivate('Step-3')