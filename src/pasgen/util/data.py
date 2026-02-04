import pandas
import random
from collections import OrderedDict
import numpy
import json
import os
import time
import torch
import torch.utils.data
import matplotlib.pyplot as plt
from tqdm import tqdm
from itertools import chain
from rdkit.Chem import MolFromMolFile, MolFromSmiles
from scipy import interpolate
from pathlib import Path
from torch_geometric.data import Batch, Data
from pasgen.paths import repo_root
from pasgen.util.ir_mask_utils import build_mask, get_preparation_method
from pasgen.util.spectra import normalize_pracht as normalize_pracht_array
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
import dotenv
from concurrent.futures import ProcessPoolExecutor, as_completed

dotenv.load_dotenv()

REPO_ROOT = repo_root()
PASGEN_DIR = Path(os.getenv('PASGEN_DIR', REPO_ROOT)).resolve()
CALCULATIONS_DIR = os.getenv('CALCULATIONS_DIR')
PROCESSED_DATA_DIR = os.getenv('PROCESSED_DATA_DIR')
processed_data_dir = PROCESSED_DATA_DIR or str(PASGEN_DIR / 'data' / 'processed')

logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)

MOL_FILE_DIR = f'{CALCULATIONS_DIR}/mols' if CALCULATIONS_DIR else ''

STATE_LABELS = {
    'solid': ['solid', 'Solid', 'SOLID', 'film', 'Film', 'FILM'],
    'liquid': ['liquid', 'Liquid', 'LIQUID', 'melt', 'Melt', 'MELT', 'solution', 'Solution', 'SOLUTION'],
    'gas': ['gas', 'Gas', 'GAS', 'vapor', 'Vapor', 'VAPOR', 'calculated_gas']
}

SANITIZED_GRAPH_PATHS: set[str] = set()

class IRData:
    def __init__(self, data_id, inchi, cas, inchikey, graph_path, state_encoding, wavenumbers, transmittances, mask, prep_method='default'):
        self.data_id = data_id
        self.inchi = inchi
        self.cas = cas
        self.inchikey = inchikey
        self.graph_path = graph_path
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

        nan_mask = torch.isnan(self.transmittances_savgol)
        if torch.count_nonzero(nan_mask).item():
            log_debug(f"Total points with NaNs: {torch.count_nonzero(nan_mask).item()}", logger)
            self.transmittances_savgol = torch.nan_to_num(self.transmittances_savgol, nan=0.0)
            mask_tensor = mask_tensor * (~nan_mask).float()

        self.mask = mask_tensor
        self.transmittances_masked = self.transmittances_savgol.clone()
        self.transmittances_masked[self.mask == 0] = 0.0


    def draw_prediction(self, path_dir, fname, pred, true):
        plt.figure(figsize=(10, 4))
        plt.grid(linestyle='--')
        
        # Plot the original transmittance with masked regions highlighted
        plt.plot(self.wavenumbers, true, c='gray', linestyle='--', linewidth=1)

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
        plt.title('Data ID: {}\nState: {}\nPrep: {}\n{}'.format(
            self.data_id, self.state_encoding.tolist(), self.prep_method, self.inchi))

        if not os.path.exists(path_dir):
            os.makedirs(path_dir)

        plt.savefig(path_dir + '/' + fname, bbox_inches='tight')
        plt.close()
    
    @staticmethod
    def normalize_pracht(x, y, mask):
        """Compatibility shim around util.spectra.normalize_pracht."""
        return normalize_pracht_array(x, y, mask)


class IRDataset(torch.utils.data.Dataset):
    def __init__(self, data, train: bool = True, consistency: bool = False, augment: bool = False, bohr: bool = False, cache_size: int = 10000, profile_io: bool = False, first_conf_only: bool = False):
        self._REQUIRED_KEYS = ("x", "edge_index", "edge_attr")
        self._DROP_KEYS = (
            "concat_feats",
            "srt_concat_batch",
            "end_concat_batch",
            "num_concat_feats",
        )
        self.BOHR_TO_ANG = 0.529177210903
        self.bohr = bohr
        
        self.data = data
        self.train = train
        self.consistency = consistency
        print(f'Consistency setting: {self.consistency}')
        self.augment = augment
        self.first_conf_only = first_conf_only
        print(f'Using first conformer only: {self.first_conf_only}')

        if self.train and self.augment:
            from pasgen.util.augment import SpectralAugmentor
            self.augmentor = SpectralAugmentor()
        
        self._cache = OrderedDict()
        self._cache_size = cache_size

        # Optional lightweight I/O profiling (torch.load timings, cache stats)
        self._profile_io = bool(profile_io or os.environ.get('PASGEN_PROFILE', '0') == '1')
        self._io_loads = 0
        self._io_time = 0.0
        self._io_bytes = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._sanitized_paths = SANITIZED_GRAPH_PATHS

    def __len__(self):
        return len(self.data)
    
    def _load_graphs(self, path):
        g = self._cache.get(path)
        # if g is not None:
        #     print(f'g from cache: {hasattr(g, "x")}')
        #     if self._profile_io:
        #         self._cache_hits += 1
        #     return g

        if self._profile_io:
            t0 = time.perf_counter()
        g = torch.load(path, weights_only=False)
        if self._profile_io:
            dt = time.perf_counter() - t0
            self._io_time += dt
            self._io_loads += 1
            try:
                self._io_bytes += os.path.getsize(path)
            except Exception:
                pass
            self._cache_misses += 1

        orig_is_list = isinstance(g, list)
        if not orig_is_list:
            g = [g]

        modified = False
        if self._strip_optional_keys(g):
            modified = True
        if self._copy_missing_attrs_from_first(g):
            modified = True

        if modified and path not in self._sanitized_paths:
            torch.save(g if orig_is_list else g[0], path)
            self._sanitized_paths.add(path)

        self._cache[path] = g
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return g

    def _strip_optional_keys(self, graphs):
        modified = False
        for graph in graphs:
            for key in self._DROP_KEYS:
                if hasattr(graph, key):
                    delattr(graph, key)
                    modified = True
        return modified

    def _copy_missing_attrs_from_first(self, graphs):
        if not graphs:
            return False

        base = graphs[0]
        updated = False
        for key in self._REQUIRED_KEYS:
            if key not in base:
                continue
            base_val = getattr(base, key)
            for graph in graphs[1:]:
                if key in graph:
                    continue
                value = base_val.clone() if torch.is_tensor(base_val) else base_val
                setattr(graph, key, value)
                updated = True

        for graph in graphs:
            if 'x' not in graph or 'edge_attr' not in graph:
                raise KeyError('Missing required 2D attributes after propagation')
        return updated

    def __getitem__(self, idx):
        d = self.data[idx]
        # load the graph from the saved file
        graph_conformers = self._load_graphs(d.graph_path)
        if not isinstance(graph_conformers, list):
            graph_conformers = [graph_conformers]
        
        if self.bohr:
            for graph_conformer in graph_conformers:
                # Avoid double-scaling the same cached object
                if not getattr(graph_conformer, '_bohr_scaled', False):
                    graph_conformer.pos = graph_conformer.pos * self.BOHR_TO_ANG
                    try:
                        setattr(graph_conformer, '_bohr_scaled', True)
                    except Exception:
                        pass
        
        if self.train and not self.first_conf_only:
            # pick a single conformer
            g = random.choice(graph_conformers)
        else:
            # use the first conformer
            g = graph_conformers[0]
        
        # secondary graph for consistency check
        if self.train and self.consistency:
            log_debug("Using secondary graph for consistency check", logger)
            g2 = random.choice(graph_conformers)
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
        # try first sample; if missing, scan for one with x
        for d in self.data:
            g_list = self._load_graphs(d.graph_path)
            g0 = g_list[0] if isinstance(g_list, list) else g_list
            x = getattr(g0, 'x', None)
            if x is not None:
                return x.shape[1]
        raise RuntimeError("Could not infer dim_node_feat: no graph with .x found (ensure /2d/ PTs exist).")

    @property
    def dim_edge_feat(self):
        for d in self.data:
            g_list = self._load_graphs(d.graph_path)
            g0 = g_list[0] if isinstance(g_list, list) else g_list
            ea = getattr(g0, 'edge_attr', None)
            if ea is not None:
                return ea.shape[1]
        raise RuntimeError("Could not infer dim_edge_feat: no graph with .edge_attr found (ensure /2d/ PTs exist).")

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
        dataset_train = IRDataset([self.data[idx] for idx in idx_rand[:n_train]], augment=self.augment, train=True, consistency=self.consistency, bohr=self.bohr, first_conf_only=self.first_conf_only)
        dataset_test = IRDataset([self.data[idx] for idx in idx_rand[n_train:]], train=False, consistency=False, bohr=self.bohr, first_conf_only=self.first_conf_only)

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
            dataset_train = IRDataset(list(chain.from_iterable(sub_datasets[:i] + sub_datasets[i+1:])), bohr=self.bohr)
            dataset_test = IRDataset(sub_datasets[i], bohr=self.bohr)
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
    dimension='2d',
    geom_dir=None,
    all_conformers=False,
    consensus=False,
    augment=False,
    wavenum_min=500,
    wavenum_max=3500,
    chemprop=False,
    total_limit=None,
    bohr=False,
    first_conf_only=False,
    baseline_corr=False,
    consistency=True,
    geometry_tag=None,
):

    print(f'Setting first_conf_only: {first_conf_only}')
    try:
        if path_metadata.endswith('.xlsx'):
            metadata = pandas.read_excel(path_metadata).values.tolist()
        else:
            metadata = pandas.read_csv(path_metadata).values.tolist()
    except Exception as e:
        log_debug(f"Error loading metadata file: {e}", logger)
        return IRDataset([])
        
    data = list()
    skipped_count = 0
    valid_count = 0

    # suppress RDKit warnings
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')

    try:
        metadata.sort(key=lambda row: int(row[idx_ir_id]))
    except Exception:
        metadata.sort(key=lambda row: str(row[idx_ir_id]))

    len_metadata = len(metadata)
    data_type = 'chemprop' if chemprop else 'nist'
    geom_key = (geometry_tag or '').strip().lower()
    if geom_key and geom_key not in ('', 'xtb'):
        subdir = f"{data_type}_{geom_key}"
    else:
        subdir = data_type
    processed_root = os.path.join(processed_data_dir, dimension)
    base_dir = os.path.join(processed_root, subdir)
    if not os.path.isdir(base_dir):
        log_warning(f'Processed data directory does not exist: {base_dir}', logger)

    for i in tqdm(range(0, len_metadata), desc="Loading dataset", smoothing=0.05):
        pt_path = os.path.join(base_dir, f"{metadata[i][idx_ir_id]}.pt")
        # if the last bit of the pt_path starts with 'exp', skip
        if pt_path.split('/')[-1].startswith('exp'):
            log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is an experimental spectrum, skipping', logger)
            skipped_count += 1
            continue
        if not os.path.isfile(pt_path):
            log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is missing a .pt file, skipping', logger)
            log_debug(f'{pt_path} does not exist', logger)
            skipped_count += 1
            continue

        # # load the graph from the saved file
        # graph_conformers = torch.load(pt_path, weights_only=False)
        # if not isinstance(graph_conformers, list):
        #     graph_conformers = [graph_conformers]
        # if len(graph_conformers) == 0:
        #     log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) has an empty graph, skipping', logger)
        #     skipped_count += 1
        #     continue
        
        try:
            # # Skip if IR ID is missing
            # if idx_ir_id >= len(metadata[i]) or pandas.isnull(metadata[i][idx_ir_id]):
            #     log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is not a valid IR ID, skipping', logger)
            #     skipped_count += 1
            #     continue
            # else:
            #     log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is a valid IR ID', logger)

            # # create molecule from the original sdf file
            # if not chemprop:
            #     mol_path = os.path.join(MOL_FILE_DIR, str(metadata[i][idx_ir_id]) + 'conf001.sdf')
            #     if not os.path.isfile(mol_path):
            #         log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is missing a sdf file, skipping', logger)
            #         skipped_count += 1
            #         continue
            #     else:
            #         log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is a valid sdf file', logger)

            #     mol = MolFromMolFile(mol_path)
            # else:
            #     smiles = metadata[i][idx_smiles]
                
            #     mol = MolFromSmiles(smiles)
            #     log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is a smiles: {smiles}', logger)
            # if mol is None:
            #     log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is not a valid molecule, skipping', logger)
            #     skipped_count += 1
            #     continue

            # # check mol contains at least one carbon atom
            # if not contains_carbon(mol):
            #     log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) does not contain a carbon atom, skipping', logger)
            #     skipped_count += 1
            #     continue
            # else:
            #     log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) contains a carbon atom', logger)

            # # determine if molecule is a salt
            # salt = check_if_salt(mol)
            # # if salt, return just the organic fragment and its charge
            # if salt:
            #     mol = get_organic_fragment_salt(mol)
            #     log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is a salt, using organic fragment', logger)
            #     if mol is None:
            #         skipped_count += 1
            #         continue
            # else:
            #     log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is not a salt', logger)
            
            # # check if mol contains excluded elements
            # if not check_allowed_atoms(mol):
            #     log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) contains excluded elements, skipping', logger)
            #     skipped_count += 1
            #     continue
            # else:
            #     log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) contains allowed elements', logger)

            # Check if JSON file exists
            json_path = os.path.join(path_ir_spect, f"{metadata[i][idx_ir_id]}.json")
            if not os.path.isfile(json_path):
                log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is missing a JSON file, skipping', logger)
                skipped_count += 1
                continue

            # Load IR data
            try:
                with open(json_path, 'r') as f:
                    ir_spect = json.load(f)
            except Exception as e:
                log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) failed to load JSON file: {e}', logger)
                skipped_count += 1
                continue

            # check if state is available
            if 'state' not in ir_spect.keys():
                log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is missing a state, skipping', logger)
                skipped_count += 1
                continue

            # Process state encoding
            state_encoding = get_state_encoding(ir_spect['state'])
            if numpy.sum(state_encoding) == 0:
                log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is missing a state, skipping', logger)
                skipped_count += 1
                continue

            # Handle wavenumber and transmittance data
            try:
                # Check if required keys exist
                # if 'wavenumber' not in ir_spect or 'transmittance' not in ir_spect:
                #     log_warning(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) is missing wavenumber or transmittance, skipping', logger)
                #     skipped_count += 1
                #     continue
                    
                x = numpy.asarray(ir_spect['wavenumber'], dtype=float)
                y = numpy.asarray(ir_spect['transmittance'], dtype=float)
                mask_json = ir_spect.get('mask')
                if mask_json is None:
                    log_warning(
                        f"{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) spectrum missing 'mask' field;"
                        " re-run preprocess/convert_jdx_mol.py to regenerate fully preprocessed spectra.",
                        logger
                    )

                prep_method_json = ir_spect.get('preparation_method')
                if isinstance(prep_method_json, dict):
                    prep_method = {k: [tuple(rng) for rng in ranges] for k, ranges in prep_method_json.items()}
                elif prep_method_json is not None:
                    prep_method = prep_method_json
                else:
                    prep_method = get_preparation_method(ir_spect.get('state', ''))

                # choose your canonical grid
                desired = numpy.arange(wavenum_min, wavenum_max + 1e-9, 4)  # e.g. 500..3500 → 751

                # interpolate spectrum
                f_y = interpolate.interp1d(x, y, bounds_error=False, fill_value=numpy.nan)
                transmittance = f_y(desired)
                transmittance = numpy.clip(transmittance, 1e-10, 1)
                if numpy.all(numpy.isnan(transmittance)):
                    log_info(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) has all NaN values, skipping', logger)
                    skipped_count += 1
                    continue
                transmittance = transmittance / numpy.nanmax(transmittance)

                # interpolate/construct mask onto the same grid
                if mask_json is not None:
                    mask_in = numpy.asarray(mask_json, dtype=float)
                    f_m = interpolate.interp1d(
                        x, mask_in, kind='nearest', bounds_error=False, fill_value=0.0
                    )
                    mask = (f_m(desired) > 0.5).astype(float)
                else:
                    prep_method = ir_spect.get('preparation_method') or get_preparation_method(
                        ir_spect.get('state', '')
                    )
                    mask = build_mask(desired, prep_method).astype(float)

                wavenumbers = desired
                valid = numpy.isfinite(transmittance)
                mask = numpy.clip(mask * valid, 0.0, 1.0)
                transmittance[mask == 0] = 0.0


                # Create and add data point with preparation method
                graph_path = os.path.join(processed_data_dir, f'{dimension}/{data_type}', f'{metadata[i][idx_ir_id]}.pt')
                data.append(IRData(
                    metadata[i][idx_ir_id], 
                    metadata[i][idx_inchi], 
                    metadata[i][idx_cas],
                    metadata[i][idx_inchikey],
                    graph_path,
                    state_encoding, 
                    wavenumbers, 
                    transmittance,
                    mask,
                    prep_method
                ))
                valid_count += 1
                if total_limit is not None and valid_count >= total_limit:
                    break
                
            except Exception as e:
                log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) failed to process data: {e}', logger)
                skipped_count += 1
                continue
                
        except Exception as e:
            log_debug(f'{metadata[i][idx_ir_id]} ({metadata[i][idx_cas]}) failed to process data: {e}', logger)
            skipped_count += 1
            continue

    log_info(f"Dataset loading complete: {valid_count} valid entries, {skipped_count} skipped", logger)
    return IRDataset(data, augment=augment, bohr=bohr, first_conf_only=first_conf_only, consistency=consistency)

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

    # ---- Optional I/O profiling helpers ---------------------------------
    def reset_profile(self):
        self._io_loads = 0
        self._io_time = 0.0
        self._io_bytes = 0
        self._cache_hits = 0
        self._cache_misses = 0

    def get_profile_stats(self):
        if not self._profile_io:
            return None
        avg_ms = (self._io_time / max(1, self._io_loads)) * 1000.0
        hit_rate = self._cache_hits / max(1, (self._cache_hits + self._cache_misses))
        mb = self._io_bytes / (1024.0 * 1024.0)
        mbps = (mb / self._io_time) if self._io_time > 0 else None
        return {
            'loads': int(self._io_loads),
            'time_s': float(self._io_time),
            'avg_ms_per_load': float(avg_ms),
            'bytes': int(self._io_bytes),
            'mb': float(mb),
            'throughput_mb_s': float(mbps) if mbps is not None else None,
            'cache_hits': int(self._cache_hits),
            'cache_misses': int(self._cache_misses),
            'cache_hit_rate': float(hit_rate),
        }
