"""
====================================================================
MODULE: Job Generation
====================================================================

DEPENDENCIES:
- Abaqus/CAE or Abaqus Python scripting environment
- os, pathlib

AUTHOR: Tian Wenlong (tianwenlong_me@nwpu.edu.cn)
NOTE:
- Standardized function for creating Abaqus jobs.
- Modular design for integration into scripts, pipelines, or plugins.

"""

# ======================================================================================================================
# Import necessary Abaqus modules
import os
from pathlib import Path
from abaqus import *
from abaqusConstants import *


# ======================================================================================================================
def job_generation(job_name: str, model_name: str = 'Model-1', num_cpus: int = 1, memory_percent: int = 90) -> None:
    """
    Create an Abaqus analysis job and write its input file.

    Parameters
    ----------
    job_name : str
        Name of the analysis job to create.
    model_name : str
        Name of the model associated with this job. Default is 'Model-1'.
    num_cpus : int
        Number of CPUs to allocate for the job. Default is 1.
    memory_percent : int
        Percentage of memory to allocate for the job. Default is 90.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the specified model_name does not exist in the current MDB.

    Notes
    -----
    - The function writes the .inp file without consistency checking.
    - Multiprocessing mode, GPU usage, and other job options can be easily modified.
    """

    # ------------------------------ Check if model exists --------------------------------
    if model_name not in mdb.models:
        raise ValueError(f"Model '{model_name}' not found in the current MDB.")

    # ------------------------------ Create Abaqus job -----------------------------------
    mdb.Job(name=job_name, model=model_name, description='', type=ANALYSIS, atTime=None, waitMinutes=0, waitHours=0,
        queue=None, memory=memory_percent, memoryUnits=PERCENTAGE, getMemoryFromAnalysis=True, explicitPrecision=SINGLE,
        nodalOutputPrecision=SINGLE, echoPrint=OFF, modelPrint=OFF, contactPrint=OFF, historyPrint=OFF,
        userSubroutine='', scratch='', resultsFormat=ODB, multiprocessingMode=DEFAULT, numCpus=num_cpus, numGPUs=0)

    # ------------------------------ Write input file -----------------------------------
    # Write the .inp file without consistency checking
    mdb.jobs[job_name].writeInput(consistencyChecking=OFF)
