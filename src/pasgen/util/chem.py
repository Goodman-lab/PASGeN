from __future__ import annotations

import numpy as np
import glob
from typing import Tuple, Union, Optional, List
from pathlib import Path
import torch
import json
import os
from torch_geometric.data import Data
from rdkit import Chem
from pasgen.util.nist_util import log_debug, log_error, calc_geom_xtb, write_xyz_file
import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)

SYMBOL_TO_ATOM_NUM = {
    'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Ne': 10,
    'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17, 'Ar': 18, 'K': 19, 'Ca': 20,
    'Sc': 21, 'Ti': 22, 'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29, 'Zn': 30,
    'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36, 'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40,
    'Nb': 41, 'Mo': 42, 'Tc': 43, 'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50,
    'Sb': 51, 'Te': 52, 'I': 53, 'Xe': 54, 'Cs': 55, 'Ba': 56, 'La': 57, 'Ce': 58, 'Pr': 59, 'Nd': 60,
    'Pm': 61, 'Sm': 62, 'Eu': 63, 'Gd': 64, 'Tb': 65, 'Dy': 66, 'Ho': 67, 'Er': 68, 'Tm': 69, 'Yb': 70,
    'Lu': 71, 'Hf': 72, 'Ta': 73, 'W': 74, 'Re': 75, 'Os': 76, 'Ir': 77, 'Pt': 78, 'Au': 79, 'Hg': 80,
    'Tl': 81, 'Pb': 82, 'Bi': 83, 'Po': 84, 'At': 85, 'Rn': 86, 'Fr': 87, 'Ra': 88, 'Ac': 89, 'Th': 90,
    'Pa': 91, 'U': 92, 'Np': 93, 'Pu': 94, 'Am': 95, 'Cm': 96, 'Bk': 97, 'Cf': 98, 'Es': 99, 'Fm': 100,
}
ATOM_NUM_TO_SYMBOL = {v: k for k, v in SYMBOL_TO_ATOM_NUM.items()}
cat_hbd = ['SP', 'SP2', 'SP3', 'SP3D', 'SP3D2']
cat_fc = ['-4', '-3', '-2', '-1', '0', '1', '2', '3', '4']
cat_bond_types = ['UNSPECIFIED', 'SINGLE', 'DOUBLE', 'TRIPLE', 'QUADRUPLE',
                  'QUINTUPLE', 'HEXTUPLE', 'ONEANDAHALF', 'TWOANDAHALF', 'THREEANDAHALF',
                  'FOURANDAHALF', 'FIVEANDAHALF', 'AROMATIC', 'IONIC', 'HYDROGEN',
                  'THREECENTER', 'DATIVEONE', 'DATIVE', 'DATIVEL', 'DATIVER',
                  'OTHER', 'ZERO', 'SELF']


def load_elem_attrs(path_elem_attr):
    with open(path_elem_attr) as json_file:
        elem_attr = json.load(json_file)

    return np.vstack([elem_attr[elem] for elem in SYMBOL_TO_ATOM_NUM.keys()])

def load_xyz_positions(path):
    data = np.genfromtxt(path, skip_header=2, dtype=str)
    atomic_nums = [SYMBOL_TO_ATOM_NUM[symbol] for symbol in data[:, 0]]
    coords = data[:, 1:4].astype(np.float32)
    return atomic_nums, coords

def load_gaussian_positions(path):
    """
    Not implemented yet
    """
    raise NotImplementedError('Extraction of geometry from Gaussian output is not implemented yet')

def get_one_hot_feat(hot_category, categories):
    one_hot_feat = dict()
    for cat in categories:
        one_hot_feat[cat] = 0

    if hot_category in categories:
        one_hot_feat[hot_category] = 1

    return np.array(list(one_hot_feat.values()))


def _load_conformer_xyzs(
    ir_id: str,
    *,
    conf_dir: str | Path,
    conf_glob: str,
) -> list[Data]:
    """
    Load every conformer XYZ matching *conf_glob* inside *conf_dir*.

    Returns a list of `torch_geometric.data.Data(z, pos)`.  
    Any file that fails to parse is silently skipped.
    """
    log_debug(f'Conf dir: {conf_dir}', logger)
    conf_dir = Path(conf_dir)
    pattern  = conf_glob.format(ir_id=ir_id)  # e.g. "{ir_id}conf*.xyz"
    xyz_paths = sorted(conf_dir.glob(pattern))
    log_debug(f'XYZ paths: {xyz_paths}', logger)

    datas: list[Data] = []
    log_debug(f'Loading {len(xyz_paths)} conformers for {ir_id}', logger)
    for p in xyz_paths:
        try:
            atomic_nums, coords = load_xyz_positions(str(p))
            log_debug(f'Loaded conformer {p} for {ir_id}', logger)
        except Exception:
            continue

        d = Data(
            z=torch.tensor(atomic_nums, dtype=torch.long),
            pos=torch.tensor(coords, dtype=torch.float),
        )
        datas.append(d)

    return datas

def build_2d_graph(mol: Chem.Mol, elem_attrs: np.ndarray) -> Optional[Data]:
    """
    Construct a 2D graph Data with atomic features, edge_index, edge_attr,
    and concat-based message features.
    Returns None if molecule is invalid or has no bonds.
    """
    mol = Chem.AddHs(mol)

    log_debug(f'Building 2D graph', logger)

    # node features
    atom_feats = []
    for atom in mol.GetAtoms():
        elem = elem_attrs[atom.GetAtomicNum() - 1]
        hbd = get_one_hot_feat(str(atom.GetHybridization()), cat_hbd)
        fc  = get_one_hot_feat(str(atom.GetFormalCharge()),    cat_fc)
        atom_feats.append(np.hstack([elem, hbd, fc,
                                      int(atom.GetIsAromatic()),
                                      atom.GetDegree(),
                                      atom.GetTotalNumHs()]))
    atom_feats = torch.tensor(np.vstack(atom_feats), dtype=torch.float)

    # edges
    edge_list, edge_feat_list = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feat = get_one_hot_feat(str(bond.GetBondType()), cat_bond_types)
        edge_list += [(i, j), (j, i)]
        edge_feat_list += [feat, feat]

    if not edge_list:
        log_debug(f'No edges found', logger)
        return None

    # self-loops
    for i in range(len(atom_feats)):
        edge_list.append((i, i))
        edge_feat_list.append(get_one_hot_feat('SELF', cat_bond_types))

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    edge_attr  = torch.tensor(np.vstack(edge_feat_list), dtype=torch.float)

    concat_feats, srt_batch, end_batch = [], [], []
    for i in range(len(atom_feats)):
        mask = edge_index[0] == i
        neighbors = edge_index[1][mask]
        feats_i = atom_feats[i].unsqueeze(0).repeat(len(neighbors), 1)
        bond_feats = edge_attr[mask]
        concat = torch.cat([feats_i, bond_feats], dim=1)
        concat_feats.append(concat)
        srt_batch.append(torch.full((len(neighbors),), i, dtype=torch.long))
        end_batch.append(neighbors)
    concat_feats = torch.cat(concat_feats, dim=0)
    srt_concat_batch = torch.cat(srt_batch, dim=0)
    end_concat_batch = torch.cat(end_batch, dim=0)
    num_concat_feats = torch.tensor([[concat_feats.size(0)]], dtype=torch.long)

    log_debug(f'2D graph built', logger)
    log_debug(f'Atom features: {atom_feats.shape}', logger)

    return Data(
        x=atom_feats,
        edge_index=edge_index,
        edge_attr=edge_attr,
        concat_feats=concat_feats,
        srt_concat_batch=srt_concat_batch,
        end_concat_batch=end_concat_batch,
        num_concat_feats=num_concat_feats
    )


def build_3d_graph(
        mol: Union[Chem.Mol, Tuple[np.ndarray, np.ndarray]],
        geom_dir: Union[str, Path],
        ir_id: str,
        calc_geom: bool,
        chemprop: bool = False
    ) -> Optional[Data]:
    """
    Construct a 3D graph Data with z, pos fields.
    Attempts to load from tuple, then disk, then computes if calc_geom=True.
    """
    atomic_nums, coords = None, None

    if not chemprop:
        file_name = f"{ir_id}conf001opt.xyz"
    else:
        # find a random xyz file of the format {ir_id}_{conf_num}_freq.xyz, conf_num can be any number
        matches = glob.glob(f"{ir_id}*.xyz")
        if len(matches) == 0:
            log_error(f'No xyz files found for {ir_id}', logger)
            return None
        file_name = matches[0]
        log_debug(f'Found xyz file {file_name} for {ir_id}', logger)

    if geom_dir:
        log_debug(f'Loading 3D geometry from disk for {ir_id}', logger)
        xyz_path = Path(geom_dir) / file_name
        log_debug(f'XYZ path: {xyz_path}', logger)
        if xyz_path.exists():
            print(f'Loading geometry from {xyz_path} for {ir_id}')
            atomic_nums, coords = load_xyz_positions(str(xyz_path))
    
    if not atomic_nums and not coords and calc_geom:
        if not os.path.exists(geom_dir):
            os.makedirs(geom_dir, exist_ok=True)
        log_debug(f'Calculating geometry for {ir_id}', logger)
        # write the mol to an xyz file
        print('Calculating geometry using MMFF...')
        geom_path = write_xyz_file(mol, geom_dir, ir_id)
        # # calculate the geometry using xtb
        # geom_path = calc_geom_xtb(mol, geom_dir, ir_id)
        # load the geometry from the xyz file
        print(f'Loading geometry from {geom_path} for {ir_id}')
        atomic_nums, coords = load_xyz_positions(geom_path)
        log_debug(f'Geometry calculated for {ir_id}', logger)

    if atomic_nums is None or coords is None:
        log_error(f'Geometry not found for {ir_id}', logger)
        return None

    return Data(
        z=torch.tensor(atomic_nums, dtype=torch.long),
        pos=torch.tensor(coords,       dtype=torch.float)
    )


def get_mol_graph(
    mol_or_path: Union[str, Path, Chem.Mol, Tuple[np.ndarray, np.ndarray]],
    elem_attrs: np.ndarray,
    *,
    add_hydrogen: bool = True,
    use_3d: bool = False,
    consensus: bool = False,
    geom_dir: Optional[Union[str, Path]] = None,
    ir_id: Optional[str] = None,
    calc_geom: bool = False,
    all_conformers: bool = False,
    conf_glob: str = "{ir_id}*.xyz",
    chemprop: bool = False
) -> Union[Data, List[Data], None]:
    """
    Returns:
      - single 2D Data if use_3d=False and consensus=False
      - single 3D Data if use_3d=True  and consensus=False
      - single Data with both sets of fields if consensus=True
      - list[Data] if all_conformers=True
    """
    # multi-conformer case
    if chemprop:
        log_debug(f'Using chemprop to load conformers for {ir_id}', logger)
        conf_glob = f"{ir_id}_*_freq.xyz"
    
    log_debug(f'Conf glob: {conf_glob}', logger)
    log_debug(f'All conformers: {all_conformers}', logger)
    log_debug(f'Use 3d: {use_3d}', logger)
    log_debug(f'Consensus: {consensus}', logger)
    log_debug(f'all_conformers and (use_3d or consensus): {all_conformers and (use_3d or consensus)}', logger)
    if all_conformers and (use_3d or consensus):
        log_debug(f'Loading all 3D conformers for {ir_id}', logger)
        return _load_conformer_xyzs(ir_id=ir_id, conf_dir=geom_dir, conf_glob=conf_glob)

    if isinstance(mol_or_path, (str, Path)):
        mol = Chem.MolFromMolFile(str(mol_or_path), removeHs=not add_hydrogen)
        log_debug(f'Mol is path, loaded from {mol_or_path}', logger)
        if mol is None:
            return None
    elif isinstance(mol_or_path, tuple):
        mol = mol_or_path
        log_debug(f'Mol is tuple, loaded from {mol_or_path}', logger)
    else:
        mol = mol_or_path

    # build graphs
    graph2d = build_2d_graph(mol, elem_attrs) if (not use_3d or consensus) else None
    graph3d = build_3d_graph(mol_or_path, geom_dir, ir_id, calc_geom) if (use_3d or consensus) else None

    if consensus:
        if graph2d is None or graph3d is None:
            return None
        # merge both into one Data
        data = graph2d
        data.z   = graph3d.z
        data.pos = graph3d.pos
        return data

    return graph3d or graph2d
