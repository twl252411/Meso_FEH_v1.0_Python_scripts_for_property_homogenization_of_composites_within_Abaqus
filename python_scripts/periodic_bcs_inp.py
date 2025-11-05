"""
====================================================================
DEPENDENCIES
====================================================================
- Abaqus/CAE or Abaqus Python scripting environment
- NumPy for array-based numerical operations

====================================================================
AUTHOR: Tian Wenlong (tianwenlong_me@nwpu.edu.cn)
DESCRIPTION
====================================================================
This module implements periodic boundary condition (PBC) utilities
for Abaqus with modern Python type annotations.

It provides functions to:
    1. Extract node coordinates from a part instance (`node_coordinates`)
    2. Classify nodes into faces, edges, and vertices (`classify_nodes`)
    3. Generate Abaqus node sets for PBCs (`node_set`)
    4. Apply PBC equations and reference point constraints (`pbc_equations`)

Usage:
- These functions can be called programmatically in sequence or
  integrated into a GUI plugin for Abaqus automation.
- Supports different analysis types: 'elastic', 'thermal_expansion',
  and 'thermal_conductivity'.
====================================================================
"""

import numpy as np
from itertools import product


# ------------------------------ Getting coordinates of nodes ------------------------------
#
def node_coordinates(job_name: str, ins_name: str, part_name: str) -> np.ndarray:
	"""
	Extracts node coordinates from an Abaqus .inp file for a given part instance.

	Parameters
	----------
	job_name : str
		Name of the Abaqus job (.inp file) to read.
	ins_name : str
		Name of the instance within the part for which nodes are extracted.
	part_name : str
		Name of the part corresponding to the instance.

	Returns
	-------
	np.ndarray
		Array of shape (num_nodes, 4), where each row contains [node_id, x, y, z].

	Notes
	-----
	- Assumes the instance definition in the .inp file follows Abaqus standard formatting.
	- Node coordinates are read sequentially between the "*Instance" and "*Element" lines.
	"""
	with open(f'{job_name}.inp', 'r') as f1:
		lines = f1.readlines()

	# ----------------------------- Node number and coordinates -----------------------------
	# Locate instance start and element section
	instance_header = f"*Instance, name={ins_name}, part={part_name}\n"
	sta_line_id = lines.index(instance_header) + 2
	end_line_id = next(
		i for i in range(sta_line_id, len(lines))
		if lines[i].startswith('*Element'))
	node_num = end_line_id - sta_line_id
	#
	node_coords = np.zeros([node_num, 4])
	for il in range(sta_line_id, end_line_id):
		tmp_line = lines[il].replace('\n', '').split(',')
		for inl in range(4):
			node_coords[il - sta_line_id, inl] = float(tmp_line[inl])

	return node_coords


# ------------------------------ Classify nodes into 3 groups ------------------------------
def classify_nodes(node_coords: np.ndarray, rs_low: np.ndarray, rs_upp: np.ndarray, tol=1e-2) -> dict:
	"""
    Classify nodes into faces, edges, and vertices based on bounding box coordinates.

    Parameters
    ----------
    node_coords : np.ndarray
        Array of node coordinates as returned by `node_coordinates`.
    rs_low : np.ndarray or list
        Lower bounds of the RVE in x, y, z directions.
    rs_upp : np.ndarray or list
        Upper bounds of the RVE in x, y, z directions.
    tol : float, optional
        Tolerance for equality comparison of coordinates, by default 1e-2.

    Returns
    -------
    dict
        Dictionary containing:
        - 'faces': dict of arrays of node IDs on each face (rs, ls, ts, ds, fs, bs)
        - 'edges': dict of arrays of node IDs on each edge (ed_ab, ed_bc, ...)
        - 'vertices': dict of arrays of node IDs on each vertex (vrt1, vrt2, ...)

    Notes
    -----
    - Node classification ensures nodes are uniquely assigned to faces, edges, and vertices.
    - Uses small tolerance to avoid floating point comparison issues.
    """
	def select_nodes(x, y, z, ids, cond):
		"""Return node IDs that satisfy a boolean condition."""
		return ids[np.where(cond)[0]]

	def eq(a, b, tol):
		"""Equal within tolerance."""
		return np.abs(a - b) < tol

	def neq(a, b, tol):
		"""Not equal within tolerance."""
		return np.abs(a - b) > tol

	node_coords = np.array(node_coords)
	ids = node_coords[:, 0].astype(int)
	x, y, z = node_coords[:, 1], node_coords[:, 2], node_coords[:, 3]

	# ----------------------------- Faces -----------------------------
	rs = select_nodes(x, y, z, ids, eq(x, rs_upp[0], tol) & neq(y, rs_low[1], tol) & neq(y, rs_upp[1], tol) &
						 neq(z, rs_low[2], tol) & neq(z, rs_upp[2], tol))
	ls = select_nodes(x, y, z, ids, eq(x, rs_low[0], tol) & neq(y, rs_low[1], tol) & neq(y, rs_upp[1], tol) &
						 neq(z, rs_low[2], tol) & neq(z, rs_upp[2], tol))
	ts = select_nodes(x, y, z, ids, eq(y, rs_upp[1], tol) & neq(x, rs_low[0], tol) & neq(x, rs_upp[0], tol) &
						 neq(z, rs_low[2], tol) & neq(z, rs_upp[2], tol))
	ds = select_nodes(x, y, z, ids, eq(y, rs_low[1], tol) & neq(x, rs_low[0], tol) & neq(x, rs_upp[0], tol) &
						 neq(z, rs_low[2], tol) & neq(z, rs_upp[2], tol))
	fs = select_nodes(x, y, z, ids, eq(z, rs_upp[2], tol) & neq(x, rs_low[0], tol) & neq(x, rs_upp[0], tol) &
						 neq(y, rs_low[1], tol) & neq(y, rs_upp[1], tol))
	bs = select_nodes(x, y, z, ids, eq(z, rs_low[2], tol) & neq(x, rs_low[0], tol) & neq(x, rs_upp[0], tol) &
						 neq(y, rs_low[1], tol) & neq(y, rs_upp[1], tol))

	# ---------- edges (corrected to match original conditions) ----------
	ed_ab = select_nodes(x, y, z, ids, eq(y, rs_upp[1], tol) & eq(z, rs_upp[2], tol) &
						 neq(x, rs_low[0], tol) & neq(x, rs_upp[0], tol))
	ed_bc = select_nodes(x, y, z, ids, eq(y, rs_upp[1], tol) & eq(x, rs_upp[0], tol) &
						 neq(z, rs_low[2], tol) & neq(z, rs_upp[2], tol))
	ed_cd = select_nodes(x, y, z, ids, eq(y, rs_upp[1], tol) & eq(z, rs_low[2], tol) &
						 neq(x, rs_low[0], tol) & neq(x, rs_upp[0], tol))
	ed_da = select_nodes(x, y, z, ids, eq(y, rs_upp[1], tol) & eq(x, rs_low[0], tol) &
						 neq(z, rs_low[2], tol) & neq(z, rs_upp[2], tol))
	# bottom face edges (y == rs_low[1])
	ed_a1b1 = select_nodes(x, y, z, ids, eq(y, rs_low[1], tol) & eq(z, rs_upp[2], tol) &
						   neq(x, rs_low[0], tol) & neq(x, rs_upp[0], tol))
	ed_b1c1 = select_nodes(x, y, z, ids, eq(y, rs_low[1], tol) & eq(x, rs_upp[0], tol) &
						   neq(z, rs_low[2], tol) & neq(z, rs_upp[2], tol))
	ed_c1d1 = select_nodes(x, y, z, ids, eq(y, rs_low[1], tol) & eq(z, rs_low[2], tol) &
						   neq(x, rs_low[0], tol) & neq(x, rs_upp[0], tol))
	ed_d1a1 = select_nodes(x, y, z, ids, eq(y, rs_low[1], tol) & eq(x, rs_low[0], tol) &
						   neq(z, rs_low[2], tol) & neq(z, rs_upp[2], tol))
	# vertical edges (x == rs_low/upp and z == rs_low/upp), y between bounds
	ed_aa1 = select_nodes(x, y, z, ids, eq(x, rs_low[0], tol) & eq(z, rs_upp[2], tol) &
						  neq(y, rs_low[1], tol) & neq(y, rs_upp[1], tol))
	ed_bb1 = select_nodes(x, y, z, ids, eq(x, rs_upp[0], tol) & eq(z, rs_upp[2], tol) &
						  neq(y, rs_low[1], tol) & neq(y, rs_upp[1], tol))
	ed_cc1 = select_nodes(x, y, z, ids, eq(x, rs_upp[0], tol) & eq(z, rs_low[2], tol) &
						  neq(y, rs_low[1], tol) & neq(y, rs_upp[1], tol))
	ed_dd1 = select_nodes(x, y, z, ids, eq(x, rs_low[0], tol) & eq(z, rs_low[2], tol) &
						  neq(y, rs_low[1], tol) & neq(y, rs_upp[1], tol))
	# vertics
	# ---------- vertices ----------
	vrt1 = select_nodes(x, y, z, ids, eq(x, rs_low[0], tol) & eq(y, rs_upp[1], tol) & eq(z, rs_upp[2], tol))
	vrt2 = select_nodes(x, y, z, ids, eq(x, rs_upp[0], tol) & eq(y, rs_upp[1], tol) & eq(z, rs_upp[2], tol))
	vrt3 = select_nodes(x, y, z, ids, eq(x, rs_upp[0], tol) & eq(y, rs_upp[1], tol) & eq(z, rs_low[2], tol))
	vrt4 = select_nodes(x, y, z, ids, eq(x, rs_low[0], tol) & eq(y, rs_upp[1], tol) & eq(z, rs_low[2], tol))
	vrt5 = select_nodes(x, y, z, ids, eq(x, rs_low[0], tol) & eq(y, rs_low[1], tol) & eq(z, rs_upp[2], tol))
	vrt6 = select_nodes(x, y, z, ids, eq(x, rs_upp[0], tol) & eq(y, rs_low[1], tol) & eq(z, rs_upp[2], tol))
	vrt7 = select_nodes(x, y, z, ids, eq(x, rs_upp[0], tol) & eq(y, rs_low[1], tol) & eq(z, rs_low[2], tol))
	vrt8 = select_nodes(x, y, z, ids, eq(x, rs_low[0], tol) & eq(y, rs_low[1], tol) & eq(z, rs_low[2], tol))

	return {
		"faces": dict(rs=rs, ls=ls, ts=ts, ds=ds, fs=fs, bs=bs),
		"edges": dict(ed_ab=ed_ab, ed_bc=ed_bc, ed_cd=ed_cd, ed_da=ed_da, ed_a1b1=ed_a1b1, ed_b1c1=ed_b1c1,
					  ed_c1d1=ed_c1d1, ed_d1a1=ed_d1a1, ed_aa1=ed_aa1, ed_bb1=ed_bb1, ed_cc1=ed_cc1, ed_dd1=ed_dd1),
		"vertices": dict(vrt1=vrt1, vrt2=vrt2, vrt3=vrt3, vrt4=vrt4, vrt5=vrt5, vrt6=vrt6, vrt7=vrt7, vrt8=vrt8)
	}


def node_set(node_coords: np.ndarray, rs_low: np.ndarray, rs_upp: np.ndarray, ins_name: str) -> dict:
	"""
	Generate Abaqus node sets for periodic boundary conditions (PBCs).

	Parameters
	----------
	node_coords : np.ndarray
		Array of node coordinates.
	rs_low : np.ndarray
		Lower bounds of the RVE.
	rs_upp : np.ndarray
		Upper bounds of the RVE.
	ins_name : str
		Name of the instance in Abaqus.

	Returns
	-------
	list
		List of strings to insert into the Abaqus input file defining node sets.
	dict
		Node groups dictionary as returned by `classify_nodes`.

	Notes
	-----
	- Creates node sets for faces, edges, and vertices.
	- Adds reference points (RPs) for each periodic direction.
	- Handles distance-based matching of opposing nodes for periodic mapping.
	"""
	x, y, z = node_coords[:, 1], node_coords[:, 2], node_coords[:, 3]
	tol = 1e-3

	# ----------------------------- Reference points -----------------------------
	#
	add_line_0 = []
	for i in range(3):
		rp_coord = [0., 0., 0.]
		rp_coord[i] = rs_upp[i] * 1.1
		add_line_0 += ["*Node\n", f"    {i + 1},        {rp_coord[0]},        {rp_coord[1]},        {rp_coord[2]}\n"]
	#
	node_ids = [1, 2, 3]
	add_line_17 = [f'*Nset, nset=set-rp-{i}\n {nid},\n' for i, nid in enumerate(node_ids, 1)]

	# ----------------------------- Node on the surfaces -----------------------------
	#
	node_groups = classify_nodes(node_coords, rs_low, rs_upp, tol=tol)

	# initialize lists
	add_line_1, add_line_2, add_line_15, add_line_16, add_line_18, add_line_19 = [], [], [], [], [], []

	# ---------------- Right & Left ----------------
	for iset, ind in enumerate(node_groups['faces']['rs'], 1):
		add_line_18.append(f'*Nset, nset={ins_name}-set-rs-{iset}, instance={ins_name}\n {ind},\n')
		ls_ids = np.array(node_groups['faces']['ls'])
		pt_y, pt_z = y[ind - 1], z[ind - 1]
		ls_y, ls_z = y[ls_ids - 1], z[ls_ids - 1]
		dist = np.sqrt((pt_y - ls_y) ** 2 + (pt_z - ls_z) ** 2)
		jnd = ls_ids[np.argmin(dist)]
		add_line_16.append(f'*Nset, nset={ins_name}-set-ls-{iset}, instance={ins_name}\n {jnd},\n')

	# ---------------- Top & Down ----------------
	for iset, ind in enumerate(node_groups['faces']['ts'], 1):
		add_line_19.append(f'*Nset, nset={ins_name}-set-ts-{iset}, instance={ins_name}\n {ind},\n')
		ds_ids = np.array(node_groups['faces']['ds'])
		pt_x, pt_z = x[ind - 1], z[ind - 1]
		ls_x, ls_z = x[ds_ids - 1], z[ds_ids - 1]
		dist = np.sqrt((pt_x - ls_x) ** 2 + (pt_z - ls_z) ** 2)
		jnd = ds_ids[np.argmin(dist)]
		add_line_2.append(f'*Nset, nset={ins_name}-set-ds-{iset}, instance={ins_name}\n {jnd},\n')

	# ---------------- Front & Back ----------------
	for iset, ind in enumerate(node_groups['faces']['fs'], 1):
		add_line_15.append(f'*Nset, nset={ins_name}-set-fs-{iset}, instance={ins_name}\n {ind},\n')
		bs_ids = np.array(node_groups['faces']['bs'])
		pt_x, pt_y = x[ind - 1], y[ind - 1]
		ls_x, ls_y = x[bs_ids - 1], y[bs_ids - 1]
		dist = np.sqrt((pt_x - ls_x) ** 2 + (pt_y - ls_y) ** 2)
		jnd = bs_ids[np.argmin(dist)]
		add_line_1.append(f'*Nset, nset={ins_name}-set-bs-{iset}, instance={ins_name}\n {jnd},\n')

	#
	add_line_3, add_line_4, add_line_5, add_line_6, add_line_7, add_line_8 = [], [], [], [], [], []
	add_line_9, add_line_10, add_line_11, add_line_12, add_line_13, add_line_14 = [], [], [], [], [], []

	# -------- Edge group 1: NdEdab --------
	for iset, ind in enumerate(node_groups['edges']['ed_ab'], 1):
		add_line_5.append(f'*Nset, nset={ins_name}-set-ed_ab-{iset}, instance={ins_name}\n {ind},\n')
		# find matching nodes in corresponding edges
		for edge_name, target_list in [('ed_cd', add_line_11), ('ed_c1d1', add_line_9), ('ed_a1b1', add_line_3)]:
			edge_nodes = node_groups['edges'][edge_name]
			cond = np.abs(x[ind - 1] - x[edge_nodes - 1]) < tol
			if np.any(cond):
				jnd = edge_nodes[np.argmax(cond)]
				target_list.append(f'*Nset, nset={ins_name}-set-{edge_name}-{iset}, instance={ins_name}\n {jnd},\n')

	# -------- Edge group 2: NdEdBC --------
	for iset, ind in enumerate(node_groups['edges']['ed_bc'], 1):
		add_line_8.append(f'*Nset, nset={ins_name}-set-ed_bc-{iset}, instance={ins_name}\n {ind},\n')
		for edge_name, target_list in [('ed_da', add_line_13), ('ed_b1c1', add_line_6), ('ed_d1a1', add_line_12)]:
			edge_nodes = node_groups['edges'][edge_name]
			cond = np.abs(z[ind - 1] - z[edge_nodes - 1]) < tol
			if np.any(cond):
				jnd = edge_nodes[np.argmax(cond)]
				target_list.append(f'*Nset, nset={ins_name}-set-{edge_name}-{iset}, instance={ins_name}\n {jnd},\n')

	# -------- Edge group 3: NdEdBB1 --------
	for iset, ind in enumerate(node_groups['edges']['ed_bb1'], 1):
		add_line_7.append(f'*Nset, nset={ins_name}-set-ed_bb1-{iset}, instance={ins_name}\n {ind},\n')
		for edge_name, target_list in [('ed_aa1', add_line_4), ('ed_cc1', add_line_10), ('ed_dd1', add_line_14)]:
			edge_nodes = node_groups['edges'][edge_name]
			cond = np.abs(y[ind - 1] - y[edge_nodes - 1]) < tol
			if np.any(cond):
				jnd = edge_nodes[np.argmax(cond)]
				target_list.append(f'*Nset, nset={ins_name}-set-{edge_name}-{iset}, instance={ins_name}\n {jnd},\n')

	add_line_20 = []
	nd_vrt = [node_groups['vertices']['vrt1'], node_groups['vertices']['vrt2'], node_groups['vertices']['vrt3'],
			  node_groups['vertices']['vrt4'], node_groups['vertices']['vrt5'], node_groups['vertices']['vrt6'],
			  node_groups['vertices']['vrt7'], node_groups['vertices']['vrt8']]
	for i, vrt in enumerate(nd_vrt, 1):
		add_line_20.append(f'*Nset, nset={ins_name}-set-vrt-{i}, instance={ins_name}\n {vrt[0]},\n')
	# -----------------------------  ------------------------------
	#
	add_line_s = (add_line_0 + add_line_1 + add_line_2 + add_line_3 + add_line_4 + add_line_5 + add_line_6 + add_line_7
				  + add_line_8 + add_line_9 + add_line_10 + add_line_11 + add_line_12 + add_line_13 + add_line_14
				  + add_line_15 + add_line_16 + add_line_18 + add_line_19 + add_line_20 + add_line_17)

	return add_line_s, node_groups


def pbc_equations(rs_low: np.ndarray, rs_upp: np.ndarray, job_name: str, ins_name: str,
                  part_name: str, disp_ep: float = 0, anal_type='elastic') -> None:
	"""
    Applies periodic boundary condition (PBC) equations and reference point boundary conditions
    to an Abaqus input (.inp) file for a specified part instance.

    Parameters
    ----------
    rs_low : np.ndarray
        Lower bounds of the representative volume element (RVE) in x, y, z directions.
    rs_upp : np.ndarray
        Upper bounds of the RVE in x, y, z directions.
    job_name : str
        Name of the Abaqus job/input file (.inp) to modify.
    ins_name : str
        Name of the instance within the Abaqus assembly.
    part_name : str
        Part name corresponding to the instance.
    anal_type : str, optional
        Type of analysis: 'elastic', 'thermal_expansion', or 'thermal_conductivity'. Default is 'elastic'.

    Returns
    -------
    None
        The function modifies the input file in-place, adding node sets, PBC equations, reference points,
        and boundary conditions appropriate for the specified analysis type.

    Notes
    -----
    - Reads the original .inp file, identifies the node coordinates for the given instance, and defines
      surface node sets.
    - For elastic analysis, defines displacement-based PBCs; for thermal analyses, defines temperature-based PBCs.
    - Generates Abaqus steps for each directional displacement or temperature condition.
    - Adds output requests for both field and history outputs.
    - Uses helper functions such as `node_coordinates()` and `node_set()` to organize node information.
    """
	if anal_type == 'thermal_expansion':
		pbc_disp = np.array([0, 0, 0])
	else:
		pbc_disp = rs_upp - rs_low

	#----------------------------- Open the inp file ------------------------------
	#
	with open(f'{job_name}.inp', 'r') as f1:
		lines = f1.readlines()

	#------------------------------- Node ncoordinates -----------------------------
	#
	node_coords = node_coordinates(job_name, ins_name, part_name)

	#------------------------------- Surface node sets -----------------------------
	#
	add_line_set, node_groups = node_set(node_coords, rs_low, rs_upp, ins_name)

	# ------------------------------ periodic equations -----------------------------
	#
	equation_groups = [
		('ed_a1b1', 'ed_c1d1', 'set-rp-3'),
		('ed_aa1', 'ed_dd1', 'set-rp-3'),
		('ed_ab', 'ed_cd', 'set-rp-3'),
		('ed_b1c1', 'ed_d1a1', 'set-rp-1'),
		('ed_bb1', 'ed_aa1', 'set-rp-1'),
		('ed_bc', 'ed_da', 'set-rp-1'),
		('ed_cc1', 'ed_dd1', 'set-rp-1'),
		('ed_cd', 'ed_c1d1', 'set-rp-2'),
		('ed_da', 'ed_d1a1', 'set-rp-2'),
		('fs', 'bs', 'set-rp-3'),
		('rs', 'ls', 'set-rp-1'),
		('ts', 'ds', 'set-rp-2'),
	]

	vertex_pairs = [
		(1, 4, 'set-rp-3'),
		(3, 4, 'set-rp-1'),
		(2, 3, 'set-rp-3'),
		(6, 5, 'set-rp-1'),
		(5, 8, 'set-rp-3'),
		(7, 8, 'set-rp-1'),
		(4, 8, 'set-rp-2')
	]

	add_line_eq = []
	if anal_type != "thermal_conductivity":
		dir_map = {0: 'x', 1: 'y', 2: 'z'}
		for idx, (nset1, nset2, rp_set) in enumerate(equation_groups):
			# assume each group has N edges/faces
			# replace range(len(...)) with the actual number of sets
			if idx < 9:
				num_sets = len(node_groups['edges'][f'{nset1}'])
			else:
				num_sets = len(node_groups['faces'][f'{nset1}'])
			for icrd in range(3):
				di = dir_map[icrd]
				for inum in range(1, num_sets + 1):
					add_line_eq.append(f'** Constraint: equation-{nset1}-{nset2}-{di}-{inum}\n')
					add_line_eq.append('*Equation\n3\n')
					add_line_eq.append(f'{ins_name}-set-{nset1}-{inum}, {icrd + 1}, 1.\n')
					add_line_eq.append(f'{ins_name}-set-{nset2}-{inum}, {icrd + 1}, -1.\n')
					add_line_eq.append(f'{rp_set}, {icrd + 1}, -1.\n')


		for idx, (v1, v2, rp_set) in enumerate(vertex_pairs, 1):
			for icrd in range(3):
				di = dir_map[icrd]
				add_line_eq.append(f'** Constraint: equation-vrt-{di}-{idx}\n')
				add_line_eq.append('*Equation\n3\n')
				add_line_eq.append(f'{ins_name}-set-vrt-{v1}, {icrd + 1}, 1.\n')
				add_line_eq.append(f'{ins_name}-set-vrt-{v2}, {icrd + 1}, -1.\n')
				add_line_eq.append(f'{rp_set}, {icrd + 1}, -1.\n')

		#----------------------------- Combine the file ------------------------------
		#
		sta_id = lines.index('*End Instance\n') + 2
		lines = lines[:sta_id] + add_line_set + lines[sta_id:sta_id+4] + add_line_eq + lines[sta_id+4:]

		#----------------------------- Initial BCs ------------------------------
		#
		add_line_bc = []
		add_line_bc.append('** \n')
		add_line_bc.append('** BOUNDARY CONDITIONS\n')
		add_line_bc.append('** \n')
		add_line_bc.append('** Name: BC-0 Type: Displacement/Rotation\n')
		add_line_bc.append('*Boundary\n')
		add_line_bc.append(f'{ins_name}-set-vrt-8, 1, 1\n')
		add_line_bc.append(f'{ins_name}-set-vrt-8, 2, 2\n')
		add_line_bc.append(f'{ins_name}-set-vrt-8, 3, 3\n')
		add_line_bc.append('** ----------------------------------------------------------------\n')

		#----------------------------- PBCs -----------------------------
		#
		if anal_type.lower() == "elastic":
			steps = [
				# step_name, (RP1, RP2, RP3): (x, y, z)
				("Step-1", [(pbc_disp[0], 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]),
				("Step-2", [(0.0, 0.0, 0.0), (0.0, pbc_disp[1], 0.0), (0.0, 0.0, 0.0)]),
				("Step-3", [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, pbc_disp[2])]),
				("Step-4", [(0.0,pbc_disp[0] / 2, 0.0), (pbc_disp[1] / 2, 0.0, 0.0), (0.0, 0.0, 0.0)]),
				("Step-5", [(0.0, 0.0, pbc_disp[0] / 2), (0.0, 0.0, 0.0), (pbc_disp[2] / 2, 0.0, 0.0)]),
				("Step-6", [(0.0, 0.0, 0.0), (0.0, 0.0, pbc_disp[1] / 2), (0.0, pbc_disp[2] / 2, 0.0)]),
			]

			for step_idx, (step_name, rp_disps) in enumerate(steps, start=1):
				add_line_bc.append('** \n')
				add_line_bc.append(f'** STEP: {step_name}\n')
				add_line_bc.append('** \n')
				add_line_bc.append(f'*Step, name={step_name}, nlgeom=NO, perturbation\n')
				add_line_bc.append('*Static\n')
				add_line_bc.append('** \n')
				add_line_bc.append('** BOUNDARY CONDITIONS\n')
				add_line_bc.append('** \n')

				for rp_idx, (ux, uy, uz) in enumerate(rp_disps, start=1):
					add_line_bc.append(f'** Name: BC-{(step_idx - 1) * 3 + rp_idx} Type: Displacement/Rotation\n')
					add_line_bc.append('*Boundary\n')
					if ux != 0.0:
						add_line_bc.append(f'set-rp-{rp_idx}, 1, 1, {ux}\n')
					else:
						add_line_bc.append(f'set-rp-{rp_idx}, 1, 1\n')
					if uy != 0.0:
						add_line_bc.append(f'set-rp-{rp_idx}, 2, 2, {uy}\n')
					else:
						add_line_bc.append(f'set-rp-{rp_idx}, 2, 2\n')
					if uz != 0.0:
						add_line_bc.append(f'set-rp-{rp_idx}, 3, 3, {uz}\n')
					else:
						add_line_bc.append(f'set-rp-{rp_idx}, 3, 3\n')

				add_line_bc.append('** \n')
				add_line_bc.append('** OUTPUT REQUESTS\n')
				add_line_bc.append('** \n')
				add_line_bc.append('** \n')
				add_line_bc.append('** FIELD OUTPUT: F-Output-1\n')
				add_line_bc.append('** \n')
				add_line_bc.append('*Output, field, frequency=99999\n')
				add_line_bc.append('*Node Output\n')
				add_line_bc.append('RF, U\n')
				add_line_bc.append('*Element Output, directions=YES\n')
				add_line_bc.append('E, EVOL, IVOL, S\n')
				add_line_bc.append('** \n')
				add_line_bc.append('** HISTORY OUTPUT: H-Output-1\n')
				add_line_bc.append('** \n')
				add_line_bc.append('*Output, history, variable=PRESELECT\n')
				add_line_bc.append('*End Step\n')
				add_line_bc.append('** ----------------------------------------------------------------\n')
		elif anal_type.lower() == 'elasto_plastic':
			# ---------------------- thermal_expansion_PBCs -------------------------
			add_line_bc = ['** \n',
				'** BOUNDARY CONDITIONS\n',
				'** \n',
				'** Name: BC-4 Type: Displacement / Rotation\n',
				'* Boundary\n',
				'Part-1-1-set-vrt-8, 1, 1\n',
				'Part-1-1-set-vrt-8, 2, 2\n',
				'Part-1-1-set-vrt-8, 3, 3\n',
				'** ----------------------------------------------------------------\n',
				'** \n',
				'** STEP: Step-1\n',
				'** \n',
				'*Step, name=Step-1, nlgeom=NO\n',
				'*Static\n',
				'0.01, 1., 1e-05, 0.02\n',
				'** \n',
				'** BOUNDARY CONDITIONS\n',
				'** \n',
				'** Name: BC-1 Type: Displacement/Rotation\n',
				'*Boundary\n',
				f'set-rp-1, 1, 1, {disp_ep}\n',
				'set-rp-1, 2, 2\n',
				'set-rp-1, 3, 3\n',
				'** Name: BC-2 Type: Displacement/Rotation\n',
				'*Boundary\n',
				'set-rp-2, 1, 1\n',
				'set-rp-2, 3, 3\n',
				'** Name: BC-3 Type: Displacement/Rotation\n',
				'*Boundary\n',
				'set-rp-3, 1, 1\n',
				'set-rp-3, 2, 2\n',
				'** \n',
				'** OUTPUT REQUESTS\n',
				'** \n',
				'*Restart, write, frequency=0\n',
				'** \n',
				'** FIELD OUTPUT: F-Output-1\n',
				'** \n',
				'*Output, field, variable=PRESELECT\n',
				'*Node Output\n',
				'RF, U\n',
				'*Element Output, directions=YES\n',
				'E, EVOL, IVOL, S\n',
				'** \n',
				'** HISTORY OUTPUT: H-Output-1\n',
				'** \n',
				'*Output, history, variable=PRESELECT\n',
				'*End Step\n'
			]
		else:
			# ---------------------- thermal_expansion_PBCs -------------------------
			add_line_bc = ['** \n',
				'** BOUNDARY CONDITIONS\n',
				'** \n',
				'** Name: BC-4 Type: Displacement / Rotation\n',
				'* Boundary\n',
				'Part-1-1-set-vrt-8, 1, 1\n',
				'Part-1-1-set-vrt-8, 2, 2\n',
				'Part-1-1-set-vrt-8, 3, 3\n',
				'** \n',
				'** PREDEFINED FIELDS\n',
				'** \n',
				'** Name: Predefined Field-1   Type: Temperature\n',
				'*Initial Conditions, type=TEMPERATURE\n',
				'set-t, 0.\n',
				'** ----------------------------------------------------------------\n',
				'** \n',
				'** STEP: Step-1\n',
				'** \n',
				'*Step, name=Step-1, nlgeom=NO\n',
				'*Static\n',
				'1., 1., 1e-05, 1.\n',
				'** \n',
				'** BOUNDARY CONDITIONS\n',
				'** \n',
				'** Name: BC-1 Type: Displacement/Rotation\n',
				'*Boundary\n',
				'set-rp-1, 2, 2\n',
				'set-rp-1, 3, 3\n',
				'** Name: BC-2 Type: Displacement/Rotation\n',
				'*Boundary\n',
				'set-rp-2, 1, 1\n',
				'set-rp-2, 3, 3\n',
				'** Name: BC-3 Type: Displacement/Rotation\n',
				'*Boundary\n',
				'set-rp-3, 1, 1\n',
				'set-rp-3, 2, 2\n',
				'** \n',
				'** PREDEFINED FIELDS\n',
				'** \n',
				'** Name: Predefined Field-2   Type: Temperature\n',
				'*TEMPERATURE\n',
				'set-t, 1.\n',
				'** \n',
				'** OUTPUT REQUESTS\n',
				'** \n',
				'*Restart, write, frequency=0\n',
				'** \n',
				'** FIELD OUTPUT: F-Output-1\n',
				'** \n',
				'*Output, field, frequency=99999\n',
				'*Node Output\n',
				'RF, U\n',
				'*Element Output, directions=YES\n',
				'E, EVOL, IVOL, S\n',
				'** \n',
				'** HISTORY OUTPUT: H-Output-1\n',
				'** \n',
				'*Output, history, variable=PRESELECT\n',
				'*End Step\n'
			]
	else:
		for idx, (nset1, nset2, rp_set) in enumerate(equation_groups):
			if idx < 9:
				num_sets = len(node_groups['edges'][f'{nset1}'])
			else:
				num_sets = len(node_groups['faces'][f'{nset1}'])
			for inum in range(1, num_sets + 1):
				add_line_eq.append(f'** Constraint: equation-{nset1}-{nset2}-{inum}\n')
				add_line_eq.append('*Equation\n3\n')
				add_line_eq.append(f'{ins_name}-set-{nset1}-{inum}, 11, 1.\n')
				add_line_eq.append(f'{ins_name}-set-{nset2}-{inum}, 11, -1.\n')
				add_line_eq.append(f'{rp_set}, 11, -1.\n')

		for idx, (v1, v2, rp_set) in enumerate(vertex_pairs, 1):
			add_line_eq.append(f'** Constraint: equation-vrt-{idx}\n')
			add_line_eq.append('*Equation\n3\n')
			add_line_eq.append(f'{ins_name}-set-vrt-{v1}, 11, 1.\n')
			add_line_eq.append(f'{ins_name}-set-vrt-{v2}, 11, -1.\n')
			add_line_eq.append(f'{rp_set}, 11, -1.\n')

		# ----------------------------- Combine the file ------------------------------
		#
		sta_id = lines.index('*End Instance\n') + 2
		lines = lines[:sta_id] + add_line_set + lines[sta_id:sta_id+4] + add_line_eq + lines[sta_id+4:]

		# ----------------------------- Initial BCs ------------------------------
		#
		add_line_bc = []
		add_line_bc.append('**\n')
		add_line_bc.append('** BOUNDARY CONDITIONS\n')
		add_line_bc.append('**\n')
		add_line_bc.append('** Name: BC-10  Type: Temperature\n')
		add_line_bc.append('*Boundary\n')
		add_line_bc.append('Part-1-1-set-vrt-8, 11, 11\n')

		# ----------------------------- Thermal PBC Steps -----------------------------
		# each tuple: (step_name, [(RP1 temperature), (RP2 temperature), (RP3 temperature)])
		steps = [
			# step_name, (RP1, RP2, RP3): temperature
			("Step-1", [pbc_disp[0], 0.0, 0.0]),
			("Step-2", [0.0, pbc_disp[1], 0.0]),
			("Step-3", [0.0, 0.0, pbc_disp[2]]),
		]

		for step_idx, (step_name, rp_temps) in enumerate(steps, start=1):
			add_line_bc.append('** ----------------------------------------------------------------\n')
			add_line_bc.append('** \n')
			add_line_bc.append(f'** STEP: {step_name}\n')
			add_line_bc.append('** \n')
			add_line_bc.append(f'*Step, name={step_name}, nlgeom=NO\n')
			add_line_bc.append('*Heat Transfer, steady state, deltmx=0.\n')
			add_line_bc.append('1., 1., 1e-05, 1.\n')
			add_line_bc.append('** \n')
			add_line_bc.append('** BOUNDARY CONDITIONS\n')
			add_line_bc.append('** \n')

			if step_idx > 1:
				for rp_idx, temp in enumerate(rp_temps, start=1):
					add_line_bc.append(f'** Name: BC-{(step_idx - 2) * 3 + rp_idx}  Type: Temperature\n')
					add_line_bc.append('*Boundary, op = NEW\n')
				#
				for rp_idx, temp in enumerate(rp_temps, start=1):
					add_line_bc.append(f'** Name: BC-{(step_idx - 1) * 3 + rp_idx} Type: Temperature\n')
					add_line_bc.append('*Boundary, op = NEW\n')
					if temp != 0.0:
						add_line_bc.append(f'set-rp-{rp_idx}, 11, 11, {temp}\n')
					else:
						add_line_bc.append(f'set-rp-{rp_idx}, 11, 11\n')

				add_line_bc.append('** Name: BC-10 Type: Temperature\n')
				add_line_bc.append('*Boundary, op=NEW\n')
				add_line_bc.append('Part-1-1-set-vrt-8, 11, 11\n')
			else:
				# apply temperature BCs for three reference points
				for rp_idx, temp in enumerate(rp_temps, start=1):
					add_line_bc.append(f'** Name: BC-{(step_idx - 1) * 3 + rp_idx} Type: Temperature\n')
					add_line_bc.append('*Boundary\n')
					if temp != 0.0:
						add_line_bc.append(f'set-rp-{rp_idx}, 11, 11, {temp}\n')
					else:
						add_line_bc.append(f'set-rp-{rp_idx}, 11, 11\n')

			# output requests
			add_line_bc.append('** \n')
			add_line_bc.append('** OUTPUT REQUESTS\n')
			add_line_bc.append('** \n')
			add_line_bc.append('*Restart, write, frequency=0\n')
			add_line_bc.append('** \n')
			add_line_bc.append('** FIELD OUTPUT: F-Output-1\n')
			add_line_bc.append('** \n')
			add_line_bc.append('*Output, field, frequency=99999\n')
			add_line_bc.append('*Node Output\n')
			add_line_bc.append('COORD, NT\n')
			add_line_bc.append('*Element Output, directions=YES\n')
			add_line_bc.append('COORD, IVOL, EVOL, HFL\n')
			add_line_bc.append('*Output, history, variable=PRESELECT\n')
			add_line_bc.append('*End Step\n')


	#----------------------------- Combine the file ------------------------------
	#
	lines = lines + add_line_bc


	#----------------------------- Save the file ------------------------------
	#
	with open(f'{job_name}.inp', mode='w') as f:
		f.writelines(lines)