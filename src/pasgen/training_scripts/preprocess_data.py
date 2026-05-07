import dotenv
import os
from pathlib import Path

dotenv.load_dotenv()

from pasgen.paths import repo_root

REPO_ROOT = repo_root()
pasgen_dir = Path(os.getenv('PASGEN_DIR', REPO_ROOT)).resolve()
calculations_dir = os.getenv('CALCULATIONS_DIR')
processed_data_dir = os.getenv('PROCESSED_DATA_DIR') or str(pasgen_dir / 'data' / 'processed')

import pandas
import random
import numpy
import json
import torch
import torch.utils.data
import matplotlib.pyplot as plt
from tqdm import tqdm
from itertools import chain
from rdkit.Chem import MolFromMolFile, MolFromSmiles
from scipy import interpolate
from torch_geometric.data import Batch, Data
from pasgen.util.chem import get_mol_graph
from pasgen.util.ir_mask_utils import build_mask, get_preparation_method
from pasgen.util.nist_util import (
    log_info,
    log_debug,
    log_warning,
    check_if_salt,
    check_allowed_atoms,
    contains_carbon,
    get_organic_fragment_salt,
)
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pasgen.util.chem import load_elem_attrs
import argparse

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

MOL_FILE_DIR = f'{calculations_dir}/mols' if calculations_dir else ''

STATE_LABELS = {
    'solid': ['solid', 'Solid', 'SOLID', 'film', 'Film', 'FILM'],
    'liquid': ['liquid', 'Liquid', 'LIQUID', 'melt', 'Melt', 'MELT', 'solution', 'Solution', 'SOLUTION'],
    'gas': ['gas', 'Gas', 'GAS', 'vapor', 'Vapor', 'VAPOR', 'calculated_gas']
}

class IRData:
    def __init__(self, data_id, inchi, cas, inchikey, mol_graphs, state_encoding, wavenumbers, transmittances, mask, prep_method='default'):
        self.data_id = data_id
        self.inchi = inchi
        self.cas = cas
        self.inchikey = inchikey
        self.state_encoding = torch.tensor(state_encoding, dtype=torch.long)
        self.wavenumbers = numpy.asarray(wavenumbers, dtype=float)
        trans_arr = numpy.asarray(transmittances, dtype=float)
        mask_arr = numpy.asarray(mask, dtype=float) if mask is not None else numpy.ones_like(trans_arr)

        if trans_arr.shape != mask_arr.shape:
            raise ValueError('transmittances and mask must have the same shape')

        self.transmittances = trans_arr
        self.prep_method = prep_method
        self.transmittances_savgol = torch.tensor(trans_arr, dtype=torch.float)
        mask_tensor = torch.tensor(mask_arr, dtype=torch.float)

        if isinstance(mol_graphs, Data):
            mol_graphs = [mol_graphs]
        self.graph_conformers: list[Data] = list(mol_graphs)

        nan_mask = torch.isnan(self.transmittances_savgol)
        if torch.count_nonzero(nan_mask).item():
            log_debug(f"Total points with NaNs: {torch.count_nonzero(nan_mask).item()}", logger)
            self.transmittances_savgol = torch.nan_to_num(self.transmittances_savgol, nan=0.0)
            mask_tensor = mask_tensor * (~nan_mask).float()

        self.mask = mask_tensor
        self.transmittances_masked = self.transmittances_savgol.clone()
        self.transmittances_masked[self.mask == 0] = 0.0


    def draw_prediction(self, path_dir, fname, pred):
        plt.figure(figsize=(10, 4))
        plt.grid(linestyle='--')
        
        # Plot the original transmittance with masked regions highlighted
        plt.plot(self.wavenumbers, self.transmittances_masked, c='gray', linestyle='--', linewidth=1)

       # Highlight masked regions
        mask = self.mask
        in_mask = False
        start_idx = None

        for i in range(len(mask)):
            if not in_mask and mask[i] == 0:
                in_mask = True
                start_idx = i
            elif in_mask and mask[i] == 1:
                in_mask = False
                plt.axvspan(self.wavenumbers[start_idx], self.wavenumbers[i-1], color='gray', alpha=0.3)
        # Handle case where masked region continues to end
        if in_mask:
            plt.axvspan(self.wavenumbers[start_idx], self.wavenumbers[-1], color='gray', alpha=0.3)
        
        plt.plot(self.wavenumbers, pred, c='r', linestyle='--', linewidth=1)
        plt.xlim([self.wavenumbers[0], self.wavenumbers[-1]])
        plt.ylim([0, 1])
        plt.title('Data ID: {}\nState: {}\nPrep: {}\n{}'.format(
            self.data_id, self.state_encoding.tolist(), self.prep_method, self.inchi))

        if not os.path.exists(path_dir):
            os.makedirs(path_dir)

        plt.savefig(path_dir + '/' + fname, bbox_inches='tight')
        plt.close()


class IRDataset(torch.utils.data.Dataset):
    def __init__(self, data, train: bool = True, consistency: bool = False, augment: bool = False):
        self.data = data
        self.train = train
        self.consistency = consistency
        self.augment = augment

        if self.train and self.augment:
            from pasgen.util.augment import SpectralAugmentor
            self.augmentor = SpectralAugmentor()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        d = self.data[idx]
        
        if self.train:
            # pick a single conformer
            g = random.choice(d.graph_conformers)
        else:
            # use the first conformer
            g = d.graph_conformers[0]
        
        # secondary graph for consistency check
        if self.train and self.consistency:
            log_debug("Using secondary graph for consistency check", logger)
            g2 = random.choice(d.graph_conformers)
        else:
            g2 = g

        if self.train and self.augment:
            log_debug("Augmenting data", logger)
            aug_list = self.augmentor(d.transmittances_masked, d.mask)
            y, mask = aug_list[numpy.random.randint(len(aug_list))]
        else:
            y = d.transmittances_masked
            mask = d.mask

        return (g, 
                g2,
                d.state_encoding, 
                y,
                mask,
                d.prep_method
            )

    @property
    def dim_node_feat(self):
        return self.data[0].graph_conformers[0].x.shape[1]

    @property
    def dim_edge_feat(self):
        return self.data[0].graph_conformers[0].edge_attr.shape[1]

    @property
    def dim_state_encoding(self):
        return self.data[0].state_encoding.shape[0]

    @property
    def len_spect(self):
        return self.data[0].transmittances_savgol.shape[0]

    def split(self, ratio_train, random_seed):
        n_train = int(ratio_train * len(self.data))

        if random_seed is not None:
            numpy.random.seed(random_seed)

        idx_rand = numpy.random.permutation(len(self.data))
        dataset_train = IRDataset([self.data[idx] for idx in idx_rand[:n_train]], augment=self.augment, train=True, consistency=True)
        dataset_test = IRDataset([self.data[idx] for idx in idx_rand[n_train:]], train=False, consistency=False)

        return dataset_train, dataset_test

    def get_k_folds(self, num_folds, random_seed):
        if random_seed is not None:
            numpy.random.seed(random_seed)

        idx_rand = numpy.array_split(numpy.random.permutation(len(self.data)), num_folds)
        sub_datasets = list()
        for i in range(0, num_folds):
            sub_datasets.append([self.data[idx] for idx in idx_rand[i]])

        k_folds = list()
        for i in range(0, num_folds):
            dataset_train = IRDataset(list(chain.from_iterable(sub_datasets[:i] + sub_datasets[i+1:])))
            dataset_test = IRDataset(sub_datasets[i])
            k_folds.append([dataset_train, dataset_test])

        return k_folds


def get_state_encoding(str_state):
    label_pos = numpy.full(3, fill_value=1e+9)
    encoding = numpy.zeros(3)

    for i, state in enumerate(STATE_LABELS.keys()):
        for label in STATE_LABELS[state]:
            pos = str_state.find(label)
            if pos > -1:
                label_pos[i] = pos

    if numpy.sum(label_pos) < 3e+9:
        encoding[numpy.argmin(label_pos)] = 1

    return encoding

def load_dataset(
    path_metadata,
    path_ir_spect,
    idx_inchi,
    idx_ir_id,
    idx_cas,
    idx_inchikey,
    idx_smiles,
    elem_attrs,
    use_3d=False,
    geom_dir=None,
    all_conformers=False,
    consensus=False,
    augment=False,
    wavenum_min=500,
    wavenum_max=3500,
    chemprop=False,
    geom_tag: str = "xtb",
    allowed_ids=None,
):
    if allowed_ids is not None:
        allowed_ids = {str(x) for x in allowed_ids}
    try:
        if path_metadata.endswith('.xlsx'):
            metadata = pandas.read_excel(path_metadata).values.tolist()
        else:
            metadata = pandas.read_csv(path_metadata).values.tolist()
    except Exception as e:
        log_debug(f"Error loading metadata file: {e}", logger)
        return IRDataset([])
        
    try:
        metadata.sort(key=lambda row: int(row[idx_ir_id]))
    except Exception:
        metadata.sort(key=lambda row: str(row[idx_ir_id]))

    geom_tag = (geom_tag or "xtb").strip()
    geom_tag_key = geom_tag.lower().replace(" ", "_")
    data = list()
    skipped_count = 0
    valid_count = 0
    filtered_count = 0

    # suppress RDKit warnings
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')

    len_metadata = len(metadata)

    data_type = 'chemprop' if chemprop else 'nist'
    dimension = 'fused'

    if geom_tag_key != "xtb":
        processed_subdir = Path(processed_data_dir) / dimension / f"{data_type}_{geom_tag_key}"
        registry_filename = f'processed_data_{data_type}_{geom_tag_key}.json'
    else:
        processed_subdir = Path(processed_data_dir) / dimension / data_type
        registry_filename = f'processed_data_{data_type}.json'

    processed_subdir.mkdir(parents=True, exist_ok=True)

    registry_path = Path(pasgen_dir) / 'training_scripts' / registry_filename
    if registry_path.exists():
        with open(registry_path, 'r') as f:
            processed_data = set(json.load(f))
    else:
        processed_data = set()


    for i in tqdm(range(0, len_metadata), desc="Loading dataset", file=sys.stdout):
        ir_id = str(metadata[i][idx_ir_id])

        if allowed_ids is not None and ir_id not in allowed_ids:
            filtered_count += 1
            continue

        # skip if id in processed_data
        if ir_id in processed_data:
            log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) already processed, skipping', logger)
            skipped_count += 1
            continue
        else:
            pt_path = processed_subdir / f"{ir_id}.pt"
            print(f'PT file {pt_path} does not exist, processing...')
        
        try:
            # Skip if IR ID is missing
            if idx_ir_id >= len(metadata[i]) or pandas.isnull(metadata[i][idx_ir_id]):
                log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is not a valid IR ID, skipping', logger)
                skipped_count += 1
                continue
            else:
                log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is a valid IR ID', logger)

            # create molecule from the original sdf file
            if not chemprop:
                mol_path = os.path.join(MOL_FILE_DIR, str(metadata[i][idx_ir_id]) + 'conf001.sdf')
                if not os.path.isfile(mol_path):
                    log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is missing a sdf file, skipping', logger)
                    skipped_count += 1
                    continue
                else:
                    log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is a valid sdf file', logger)

                mol = MolFromMolFile(mol_path)
            else:
                smiles = metadata[i][idx_smiles]
                mol = MolFromSmiles(smiles)
                log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is a smiles: {smiles}', logger)
            if mol is None:
                log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is not a valid molecule, skipping', logger)
                skipped_count += 1
                continue

            # check mol contains at least one carbon atom
            if not contains_carbon(mol):
                log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) does not contain a carbon atom, skipping', logger)
                skipped_count += 1
                continue
            else:
                log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) contains a carbon atom', logger)

            # determine if molecule is a salt
            salt = check_if_salt(mol)
            # if salt, return just the organic fragment and its charge
            if salt:
                mol = get_organic_fragment_salt(mol)
                log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is a salt, using organic fragment', logger)
                if mol is None:
                    skipped_count += 1
                    continue
            else:
                log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is not a salt', logger)
            
            # check if mol contains excluded elements
            if not check_allowed_atoms(mol):
                log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) contains excluded elements, skipping', logger)
                skipped_count += 1
                continue
            else:
                log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) contains allowed elements', logger)

            # Try to create molecular graph - skip if it fails
            try:
                mol_graph_3d = get_mol_graph(mol,
                    elem_attrs, 
                    add_hydrogen=True, 
                    use_3d=True, 
                    geom_dir=geom_dir, 
                    ir_id=metadata[i][idx_ir_id],
                    all_conformers=all_conformers,
                    conf_glob='{ir_id}conf*.xyz',
                    consensus=consensus,
                    chemprop=chemprop
                )

                mol_graph_2d = get_mol_graph(mol,
                    elem_attrs, 
                    add_hydrogen=True, 
                    use_3d=False, 
                    geom_dir=None, 
                    ir_id=metadata[i][idx_ir_id],
                    all_conformers=False,
                    conf_glob=None,
                    consensus=False,
                    chemprop=chemprop
                )

                if mol_graph_3d is None or mol_graph_2d is None:
                    log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is not a valid graph, skipping', logger)
                    skipped_count += 1
                    continue
                else:
                    log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is a valid graph', logger)
            except Exception as e:
                log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) failed to create molecular graph: {e}', logger)
                skipped_count += 1
                continue

            # # Check if JSON file exists
            # json_path = os.path.join(path_ir_spect, f"{metadata[i][idx_ir_id]}.json")
            # if not os.path.isfile(json_path):
            #     log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is missing a JSON file, skipping', logger)
            #     skipped_count += 1
            #     continue

            # # Load IR data
            # try:
            #     with open(json_path, 'r') as f:
            #         ir_spect = json.load(f)
            # except Exception as e:
            #     log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) failed to load JSON file: {e}', logger)
            #     skipped_count += 1
            #     continue

            # # check if state is available
            # if 'state' not in ir_spect.keys():
            #     log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is missing a state, skipping', logger)
            #     skipped_count += 1
            #     continue

            # # Process state encoding
            # state_encoding = get_state_encoding(ir_spect['state'])
            # if numpy.sum(state_encoding) == 0:
            #     log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is missing a state, skipping', logger)
            #     skipped_count += 1
            #     continue

            # # Handle wavenumber and transmittance data
            try:
            #     # Check if required keys exist
            #     if 'wavenumber' not in ir_spect or 'transmittance' not in ir_spect:
            #         log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is missing wavenumber or transmittance, skipping', logger)
            #         skipped_count += 1
            #         continue
                    
            #     x = numpy.asarray(ir_spect['wavenumber'], dtype=float)
            #     y = numpy.asarray(ir_spect['transmittance'], dtype=float)
            #     mask_json = ir_spect.get('mask')

            #     if x.size == 0 or y.size == 0:
            #         log_warning(f"{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is missing wavenumber or transmittance, skipping", logger)
            #         skipped_count += 1
            #         continue

            #     if x.shape[0] != y.shape[0]:
            #         log_warning(f"{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) has mismatched wavenumber and transmittance array sizes, skipping", logger)
            #         skipped_count += 1
            #         continue

            #     prep_method_json = ir_spect.get('preparation_method')
            #     if isinstance(prep_method_json, dict):
            #         prep_method = {k: [tuple(r) for r in ranges] for k, ranges in prep_method_json.items()}
            #     elif prep_method_json is not None:
            #         prep_method = prep_method_json
            #     else:
            #         prep_method = get_preparation_method(ir_spect['state'])

            #     if mask_json is not None:
            #         mask_array = numpy.asarray(mask_json, dtype=float)
            #         if mask_array.shape != x.shape:
            #             log_warning(f"{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) mask shape mismatch, skipping", logger)
            #             skipped_count += 1
            #             continue
            #         wavenumbers = x
            #         transmittance = y
            #         mask = mask_array
            #     else:
            #         f_interpol = interpolate.interp1d(x, y, bounds_error=False, fill_value=numpy.nan)
            #         base_wavenumbers = numpy.arange(500, 3501, step=4)
            #         wavenumbers = numpy.linspace(wavenum_min, wavenum_max, num=base_wavenumbers.size, endpoint=True)
            #         transmittance = f_interpol(wavenumbers)
            #         if numpy.all(numpy.isnan(transmittance)):
            #             log_info(f"{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) has all NaN values, skipping", logger)
            #             skipped_count += 1
            #             continue
            #         transmittance = numpy.clip(transmittance, 1e-10, 1)
            #         transmittance = transmittance / numpy.nanmax(transmittance)
            #         mask = build_mask(wavenumbers, prep_method).astype(float)
            #         mask = mask * numpy.isfinite(transmittance)

            #     transmittance = numpy.nan_to_num(transmittance, nan=0.0)
            #     mask = numpy.clip(numpy.asarray(mask, dtype=float), 0.0, 1.0)
            #     if not numpy.any(mask):
            #         log_warning(f"{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) mask removed all points", logger)
            #         skipped_count += 1
            #         continue
            #     transmittance[mask == 0] = 0.0
                
                # Create and add data point with preparation method if needed
                # data.append(IRData(
                #     metadata[i][idx_ir_id], 
                #     metadata[i][idx_inchi], 
                #     metadata[i][idx_cas],
                #     metadata[i][idx_inchikey],
                #     mol_graph, 
                #     state_encoding, 
                #     wavenumbers, 
                #     transmittance,
                #     mask,
                #     prep_method
                # ))
                # save the molecular graph as a .pt file
                
                # add the 2d information to every 3d molecular graph so batching sees consistent attrs
                conformer_graphs = mol_graph_3d if isinstance(mol_graph_3d, list) else [mol_graph_3d]
                two_d_attrs = list(mol_graph_2d.keys())

                for graph in conformer_graphs:
                    for attr in two_d_attrs:
                        value = getattr(mol_graph_2d, attr)
                        if torch.is_tensor(value):
                            value = value.clone()
                        setattr(graph, attr, value)

                save_path = processed_subdir / f"{ir_id}.pt"
                log_debug(f'Saving molecular graph to {save_path}', logger)
                torch.save(mol_graph_3d, save_path)
                valid_count += 1
                processed_data.add(ir_id)
                log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) processed successfully', logger)
                with open(registry_path, 'w') as f:
                    json.dump(list(processed_data), f)
                
            except Exception as e:
                log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) failed to process data: {e}', logger)
                skipped_count += 1
                continue
                
        except Exception as e:
            log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) failed to process data: {e}', logger)
            skipped_count += 1
            continue

    if allowed_ids is not None:
        log_info(f"Dataset loading complete: {valid_count} valid entries, {skipped_count} skipped, {filtered_count} filtered by allowed ID set", logger)
    else:
        log_info(f"Dataset loading complete: {valid_count} valid entries, {skipped_count} skipped", logger)
    return IRDataset(data)

def collate(batch):
    mol_graphs = list()
    alt_mol_graphs = list()
    state_encodings = list()
    transmittances = list()
    masks = list()
    prep_methods = list()

    for b in batch:
        mol_graphs.append(b[0])
        alt_mol_graphs.append(b[1])
        state_encodings.append(torch.argmax(b[2]))
        transmittances.append(b[3].unsqueeze(0))
        masks.append(b[4].unsqueeze(0))
        prep_methods.append(b[5])
        
    mol_graphs = Batch.from_data_list(mol_graphs)
    alt_mol_graphs = Batch.from_data_list(alt_mol_graphs)
    state_encodings = torch.tensor(state_encodings, dtype=torch.long)
    transmittances = torch.cat(transmittances, dim=0)
    masks = torch.cat(masks, dim=0)

    return mol_graphs, alt_mol_graphs, state_encodings, transmittances, masks, prep_methods

def main():
    log_debug('Starting preprocess_data', logger)
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--metadata', type=str, required=True)
    argparser.add_argument('--spectra_dir', type=str, required=True)
    argparser.add_argument('--elem_attr', type=str, required=True)
    argparser.add_argument('--encoder', type=str, required=True)
    argparser.add_argument('--geom_dir', type=str, required=True)
    argparser.add_argument('--all_conformers', action='store_true')
    argparser.add_argument('--consensus', action='store_true')
    argparser.add_argument('--augment', action='store_true')
    argparser.add_argument('--wavenum_min', type=int, required=True)
    argparser.add_argument('--wavenum_max', type=int, required=True)
    argparser.add_argument('--chemprop', action='store_true')
    argparser.add_argument('--geom-tag', type=str, default='xtb',
                           help='Label for geometry source (used for output directories/registries).')
    argparser.add_argument('--restrict-to-dir', type=str, default=None,
                           help='If provided, only process IDs whose PT files exist in this directory.')
    args = argparser.parse_args()
    elem_attrs = load_elem_attrs(args.elem_attr)
    allowed_ids = None
    if args.restrict_to_dir:
        restrict_path = Path(args.restrict_to_dir)
        if not restrict_path.exists():
            raise FileNotFoundError(f"--restrict-to-dir path does not exist: {restrict_path}")
        allowed_ids = {p.stem for p in restrict_path.glob('*.pt')}
        log_info(f"Restricting preprocessing to {len(allowed_ids)} IDs derived from {restrict_path}", logger)
    load_dataset(
        path_metadata=args.metadata,
        path_ir_spect=args.spectra_dir,
        idx_inchi=3, idx_ir_id=0, idx_cas=1, idx_inchikey=4,
        idx_smiles=5,
        elem_attrs=elem_attrs,
        use_3d=(args.encoder=='schnet3d' or args.encoder=='dimenet' or args.encoder=='cascade' or args.encoder=='painn'),
        geom_dir=args.geom_dir,
        all_conformers=args.all_conformers,
        consensus=args.consensus,
        augment=args.augment,
        wavenum_min=args.wavenum_min,
        wavenum_max=args.wavenum_max,
        chemprop=args.chemprop,
        geom_tag=args.geom_tag,
        allowed_ids=allowed_ids,
    )
    log_debug('Preprocess_data complete', logger)

if __name__ == '__main__':
    main()
