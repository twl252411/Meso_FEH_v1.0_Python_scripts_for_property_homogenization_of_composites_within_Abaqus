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

# ======================================================================================================================
# Import necessary Abaqus modules
from abaqus import *
from abaqusConstants import *


# ======================================================================================================================
def analysis_step(model_name: str = 'Model-1', anal_type: str = "elastic") -> None:
    """
    Create analysis steps and field output requests for a given model in Abaqus.

    Parameters
    ----------
    model_name : str
        Name of the model to modify in the current MDB. Default is 'Model-1'.
    anal_type : str
        Type of analysis step to create. Options:
            - "elastic": Creates 6 static linear perturbation steps.
            - "thermal_expansion": Creates a single static step for thermal expansion.
            - "thermal_conductivity": Creates 3 steady-state heat transfer steps.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the specified model_name does not exist in the current MDB.

    Notes
    -----
    - Field output requests are added automatically based on the analysis type.
    - This function follows a standardized modular template for consistency.
    """

    # ---------------------------------- Check if model exists ----------------------------------
    if model_name not in mdb.models:
        raise ValueError(f"Model '{model_name}' not found in the current MDB.")

    cur_model = mdb.models[model_name]

    # ---------------------------------- Internal helper function ----------------------------------
    def add_field_output(step_name: str, variables: tuple, position=INTEGRATION_POINTS) -> None:
        """
        Add a field output request to a specified step in the current model.

        Parameters
        ----------
        step_name : str
            Name of the step where the field output request will be created.
        variables : tuple
            Tuple of variable names to record (e.g., ('S', 'E', 'U')).
        position : Symbol
            Location of the output. Default is INTEGRATION_POINTS.
        """
        cur_model.FieldOutputRequest(name=f'F-Output-{step_name}', createStepName=step_name, variables=variables,
            frequency=LAST_INCREMENT, position=position)

    # ---------------------------------- Create analysis steps ----------------------------------
    if anal_type.lower() == "elastic":
        previous = 'Initial'
        for i in range(1, 7):
            step_name = f'Step-{i}'
            cur_model.StaticLinearPerturbationStep(name=step_name, previous=previous)
            previous = step_name
        add_field_output('Step-1', variables=('S', 'E', 'U', 'EVOL', 'IVOL'))

    elif anal_type.lower() == "thermal_expansion":
        step_name = 'Step-1'
        cur_model.StaticStep(name=step_name, previous='Initial')
        mdb.models['Model-1'].StaticStep(name='Step-1', previous='Initial')
        add_field_output(step_name, variables=('S', 'E', 'U', 'EVOL', 'IVOL'))

    elif anal_type.lower() == "elasto_plastic":
        step_name = 'Step-1'
        cur_model.StaticStep(name=step_name, previous='Initial', maxNumInc=1000, initialInc=0.02,
                            maxInc=0.02, nlgeom=ON)
        add_field_output(step_name, variables=('S', 'E', 'U', 'EVOL', 'IVOL'))

    elif anal_type.lower() == "thermal_conductivity":
        previous = 'Initial'
        for i in range(1, 4):
            step_name = f'Step-{i}'
            cur_model.HeatTransferStep(name=step_name, previous=previous, response=STEADY_STATE, amplitude=RAMP)
            previous = step_name
        add_field_output('Step-1', variables=('NT', 'HFL', 'EVOL', 'IVOL', 'RFL'))

    else:
        raise ValueError(f"Unknown analysis type '{anal_type}'. Valid options are: "
                         "'elastic', 'thermal_expansion', 'thermal_conductivity'.")


