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

from abaqus import *
from caeModules import *
from abaqusConstants import *
from driverUtils import executeOnCaeStartup
import numpy as np
import os

def rve_sphere(inc_size: float, rve_size: np.ndarray, layer_t: float, file_name: str, cae_name: str,
               model_name='Model-1') -> any:
    """
    Construct a 3D Representative Volume Element (RVE) with spherical inclusions
    and a coating layer using Abaqus/CAE scripting.

    Parameters
    ----------
    inc_size : float
        Diameter of each spherical inclusion.
    rve_size : np.ndarray
        3D array specifying the dimensions [x, y, z] of the cubic RVE.
    layer_t : float
        Thickness of the coating layer around the inclusions.
    file_name : str
        Path to a text file containing the coordinates of the sphere centers.
    cae_name : str
        File name of the resulting Abaqus CAE model (.cae).
    model_name : str, optional
        Name of the Abaqus model (default is 'Model-1').

    Returns
    -------
    None
        Saves the generated RVE model as a .cae file.

    Notes
    -----
    - The function generates spherical inclusions by revolving a semicircle sketch.
    - It merges multiple spheres into a single inclusion body, then embeds them
      within a cubic matrix to form an RVE.
    - A coating layer is added by performing Boolean cut operations between nested cubes.
    - Two sets are defined for matrix and inclusion materials ('set-m-1', 'set-m-2'),
      and a total cell set ('set-t') is created for overall reference.
    - The final model is centered in the global coordinate system and saved to a .cae file.
    """

    # ================================================== RVE generation ====================================================
    #
    executeOnCaeStartup()
    Mdb()
    model = mdb.models[model_name]
    a = model.rootAssembly

    # Create a sphere by revolving a semicircle around the Y-axis
    s = model.ConstrainedSketch(name='__profile__', sheetSize=200.0)
    s.setPrimaryObject(option=STANDALONE)
    s.ConstructionLine(point1=(0.0, -100.0), point2=(0.0, 100.0))
    s.ArcByCenterEnds(center=(0.0, 0.0), point1=(0.0, inc_size/2.0), point2=(0.0, -inc_size/2.0), direction=CLOCKWISE)
    s.Line(point1=(0.0, -inc_size/2.0), point2=(0.0, inc_size/2.0))
    p = model.Part(name='Part-1', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    p.BaseSolidRevolve(sketch=s, angle=360.0)
    s.unsetPrimaryObject()
    del model.sketches['__profile__']

    # Load coordinates of inclusion centers from file
    pts = np.loadtxt(file_name, delimiter=' ')
    p = model.parts['Part-1']
    ins_lists = ()

    # Create sphere instances and place them at specified coordinates
    for i in range(len(pts)):
        a.Instance(name=f'Part-1-{i + 1}', part=p, dependent=OFF)
        a.translate(instanceList=(f'Part-1-{i + 1}',), vector=(pts[i][0], pts[i][1], pts[i][2]))
        ins_lists += (a.instances[f'Part-1-{i + 1}'],)

    # Merge all sphere instances into a single part
    a.InstanceFromBooleanMerge(name='Part-New', instances=ins_lists, keepIntersections=ON, originalInstances=DELETE,
                               domain=GEOMETRY)
    a.deleteFeatures(('Part-New-1',))
    model.parts.changeKey(fromName='Part-New', toName='Part-2')
    del model.parts['Part-1']

    # Duplicate the merged sphere set for double-layer coating procedure
    p = model.parts['Part-2']
    a.Instance(name='Part-2-1', part=p, dependent=OFF)
    a.Instance(name='Part-2-2', part=p, dependent=OFF)

    # Create the base RVE cube
    s = model.ConstrainedSketch(name='__profile__', sheetSize=200.0)
    s.setPrimaryObject(option=STANDALONE)
    s.rectangle(point1=(0.0, 0.0), point2=(rve_size[0], rve_size[1]))
    p = model.Part(name='Part-1', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    p.BaseSolidExtrude(sketch=s, depth=rve_size[2])
    s.unsetPrimaryObject()
    del model.sketches['__profile__']

    # Cut inclusions out of the cube
    p = model.parts['Part-1']
    a.Instance(name='Part-1-1', part=p, dependent=OFF)
    a.InstanceFromBooleanCut(name='Part-3', instanceToBeCut=a.instances['Part-2-1'],
                             cuttingInstances=(a.instances['Part-1-1'],), originalInstances=DELETE)
    a.InstanceFromBooleanCut(name='Part-4', instanceToBeCut=a.instances['Part-2-2'],
                             cuttingInstances=(a.instances['Part-3-1'],), originalInstances=DELETE)
    del model.parts['Part-1']
    del model.parts['Part-2']
    del model.parts['Part-3']
    a.deleteFeatures(('Part-4-1',))
    model.parts.changeKey(fromName='Part-4', toName='Part-2')

    # Center the new inclusion structure
    p = model.parts['Part-2']
    a.Instance(name='Part-2-1', part=p, dependent=OFF)
    a.translate(instanceList=('Part-2-1',), vector=(layer_t / 2.0, layer_t / 2.0, layer_t / 2.0))

    # Create a larger box for the coating layer
    s = model.ConstrainedSketch(name='__profile__', sheetSize=200.0)
    s.setPrimaryObject(option=STANDALONE)
    s.rectangle(point1=(0.0, 0.0), point2=(rve_size[0] + layer_t, rve_size[1] + layer_t))
    p = model.Part(name='Part-1', dimensionality=THREE_D, type=DEFORMABLE_BODY)
    p.BaseSolidExtrude(sketch=s, depth=rve_size[2] + layer_t)
    s.unsetPrimaryObject()
    del model.sketches['__profile__']

    # Cut the inclusion structure from the larger coated cube
    p = model.parts['Part-1']
    a.Instance(name='Part-1-1', part=p, dependent=OFF)
    a.InstanceFromBooleanCut(name='Part-3', instanceToBeCut=a.instances['Part-1-1'],
                             cuttingInstances=(a.instances['Part-2-1'],), originalInstances=DELETE)
    del model.parts['Part-1']
    a.deleteFeatures(('Part-3-1',))
    model.parts.changeKey(fromName='Part-3', toName='Part-1')

    v_1 = model.parts['Part-1'].getMassProperties()['volume']

    # Final translation to center the RVE and inclusion structure
    p = model.parts['Part-1']
    a.Instance(name='Part-1-1', part=p, dependent=OFF)
    a.translate(instanceList=('Part-1-1',),
                vector=(-(rve_size[0] + layer_t) / 2.0, -(rve_size[1] + layer_t) / 2.0, -(rve_size[2] + layer_t) / 2.0))
    p = model.parts['Part-2']
    a.Instance(name='Part-2-1', part=p, dependent=OFF)
    a.translate(instanceList=('Part-2-1',), vector=(-rve_size[0] / 2.0, -rve_size[1] / 2.0, -rve_size[2] / 2.0))

    # Merge into one single part
    a.InstanceFromBooleanMerge(name='Part-3', instances=(a.instances['Part-1-1'], a.instances['Part-2-1'], ),
        keepIntersections=ON, originalInstances=DELETE, domain=GEOMETRY)
    del model.parts['Part-1']
    del model.parts['Part-2']
    a.deleteFeatures(('Part-3-1',))
    model.parts.changeKey(fromName='Part-3', toName='Part-1')
    p = model.parts['Part-1']
    a.Instance(name='Part-1-1', part=p, dependent=OFF)

    # ---------------------------------------------------------------------------
    #
    p = model.parts['Part-1']
    inc_cell_1,  inc_cell_2 = p.cells[0:0], p.cells[0:0]
    for icell in p.cells:
        v_ref = p.getVolume(p.cells[icell.index:icell.index + 1])
        if abs((v_ref-v_1)/v_1) < 1.0E-2:
            inc_cell_1 += p.cells[icell.index:icell.index + 1]
        else:
            inc_cell_2 += p.cells[icell.index:icell.index + 1]
    p.Set(cells=inc_cell_1, name='set-m-1')
    p.Set(cells=inc_cell_2, name='set-m-2')

    # ---------------------------------------------------------------------------
    #
    cell = a.instances['Part-1-1'].cells
    a.Set(cells=cell, name='set-t')

    # --------------------- Save the model to CAE file ---------------------------
    #
    mdb.saveAs(pathName=cae_name)