import os
import sys
from pathlib import Path
import dotenv
dotenv.load_dotenv()

from pasgen.paths import repo_root

pasgen_dir = Path(os.getenv('PASGEN_DIR', repo_root())).resolve()
calculations_dir = os.getenv('CALCULATIONS_DIR')
raw_data_dir = os.getenv('RAW_DATA_DIR')

import matplotlib.pyplot as plt
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
from rdkit import Chem
import jcamp
import argparse
import logging
from pasgen.util.nist_util import log_info, log_error, log_warning, log_debug

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Paths
mol_dir = f'{calculations_dir}/mols'
dataset_metadata = f'{calculations_dir}/mols_done.csv'
jdx_dir = f'{raw_data_dir}/jdx'
output_dir = f'{pasgen_dir}/data/ir/nist/refined'
os.makedirs(output_dir, exist_ok=True)

def check_reasonable_data(x, y):
    """NO CHECKING FOR NOW"""
    return True

# Function to parse JDX file and convert to the required JSON format
def parse_jdx(jdx_path):
    try:
        jdx_data = jcamp.jcamp_readfile(jdx_path)
        
        # Extract wavenumber and transmittance/absorbance
        x = np.array(jdx_data['x'])
        y = np.array(jdx_data['y'])
        
        # Validate arrays have matching dimensions
        if len(x) != len(y):
            log_error(f"Dimension mismatch in {jdx_path}: x shape {x.shape}, y shape {y.shape}", logger)
            return None
        
        # Check if data is absorbance and convert to transmittance if needed
        y_units = jdx_data.get('yunits', '').upper()
        y_factor = jdx_data.get('yfactor', 1)
        # apply yfactor to y
        epsilon = 1e-10
        y = y * y_factor
        if 'TRANSMITTANCE' in y_units:
            log_debug(f"Converting transmittance to absorbance for {jdx_path}", logger)
            # set minimum transmittance to epsilon - negative values are non physical
            y = np.clip(y, epsilon, float('inf'))
            y = -np.log10(y)
        elif 'ABSORBANCE' not in y_units:
            # skip files where yunits is not transmittance or absorbance
            log_warning(f"Skipping {jdx_path} because yunits is not transmittance or absorbance", logger)
            return None
        
        # clip absorbances above 4 to 4
        # set all negative or 0 values to epsilon (negative values are non physical)
        y = np.clip(y, epsilon, 4)
        
        # convert xunits to wavenumbers
        x_units = jdx_data.get('xunits', '').upper()
        x_factor = jdx_data.get('xfactor', 1)
        # apply xfactor to x
        x = x * x_factor
        if 'MICROMETERS' in x_units:
            log_debug(f'Converting micrometers to wavenumbers for {jdx_path}', logger)
            x = 1e4 / x

        # normalise the data to the max transmittance
        y = y / np.max(y)

        # check if the full range of wavenumbers has reasonable data
        reasonable = check_reasonable_data(x, y)
        if not reasonable:
            log_error(f"Data is not reasonable for {jdx_path}", logger)
            return None
        
        # Get state information
        state = jdx_data.get('state', '')
        
        # Return the data in the expected format
        return {
            'wavenumber': x.tolist(),
            'transmittance': y.tolist(),
            'state': state
        }
    except Exception as e:
        log_error(f"Error processing {jdx_path}: {str(e)}", logger)
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot', action='store_true', help='Plot the data')
    args = parser.parse_args()
    # Collect all files
    metadata = []

    failed_mols = [] # (mol_file, reason)
    done_mols = pd.read_csv(dataset_metadata)
    id_number_to_cas = dict(zip(done_mols['id_number'], done_mols['cas']))

    for mol_file in tqdm(os.listdir(mol_dir), desc="Processing files"):
        if not mol_file.endswith('conf001.sdf'):
            failed_mols.append((mol_file, "not a sdf file"))
            continue
            
        id_number = int(mol_file.split('conf')[0])
            
        cas_number = id_number_to_cas[id_number]
        mol_path = os.path.join(mol_dir, mol_file)
        
        # Look for corresponding JDX file
        jdx_file = f"{cas_number}-IR.jdx"
        jdx_path = os.path.join(jdx_dir, jdx_file)
        
        if not os.path.exists(jdx_path):
            log_debug(f'jdx file not found at {jdx_path}', logger)
            failed_mols.append((mol_file, "no corresponding JDX file"))
            continue
        
        # Get inchi from mol file
        mol = Chem.MolFromMolFile(mol_path)
        if not mol:
            failed_mols.append((mol_file, "failed to get mol"))
            continue
        inchi = Chem.MolToInchi(mol)
        inchikey = Chem.MolToInchiKey(mol)
        if not inchi or not inchikey:
            failed_mols.append((mol_file, "failed to get InChI"))
            continue
        
        # Parse JDX file
        ir_data = parse_jdx(jdx_path)
        if not ir_data:
            failed_mols.append((mol_file, "failed to parse JDX file"))
            continue
        
        # Save IR data as JSON
        with open(f"{output_dir}/{id_number}.json", 'w') as f:
            json.dump(ir_data, f)
        
        # # plot the data and save to the output directory
        if args.plot:
            plt.plot(ir_data['wavenumber'], ir_data['transmittance'])
            plt.savefig(f"{output_dir}/{id_number}.png")
            plt.close()
        
        # Add to metadata
        metadata.append({
            'ID': id_number, 
            'CAS': cas_number,
            'NAME': '', 
            'InChI': inchi,
            'inchikey': inchikey
        })

    # Save metadata as csv
    metadata_df = pd.DataFrame(metadata)
    metadata_df.to_csv(f"{output_dir}/metadata.csv", index=False)

    # save failed mols as a csv
    failed_mols_df = pd.DataFrame(failed_mols, columns=['mol_file', 'reason'])
    failed_mols_df.to_csv(f"{output_dir}/failed_mols.csv", index=False)

    log_info(f"Conversion complete! {len(metadata)} records processed.", logger)
    log_info(f"Metadata saved to {output_dir}/metadata.csv", logger)
    log_info(f"IR data saved to {output_dir}/*.json", logger) 
    log_info(f"Failed mols saved to {output_dir}/failed_mols.csv", logger)
