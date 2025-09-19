import os
import re
import requests
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch_geometric.data import Data

import dgl
from dgl import DGLGraph
from dgl.data.utils import save_graphs, load_graphs

from Bio.PDB import PDBParser, DSSP, NeighborSearch, Selection

from sklearn.model_selection import train_test_split, StratifiedKFold
from imblearn.over_sampling import RandomOverSampler

from plm_embed.esm_embedding import generate_esm_embeddings

parent_dir = os.path.abspath(os.path.dirname(__file__))
parent_parent_dir = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))



################
#download PDB
################
def fetch_uniprot_sequence(uniprot_id):
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
    response = requests.get(url)
    if response.status_code == 200:
        lines = response.text.strip().split('\n')
        seq = ''.join(lines[1:]) 
    else:
        seq = None  
    return seq

def download_alphafold_structure(uniprot_id, save_dir="pdbs"):
    os.makedirs(save_dir, exist_ok=True)
    file_path = os.path.join(save_dir, f"{uniprot_id}.pdb")
    if os.path.exists(file_path):
        return None
    url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_v4.pdb"
    response = requests.get(url)
    if response.status_code == 200:
        with open(file_path, "wb") as f:
            f.write(response.content)
        return None
    else:
        print(f"Failed to download structure for UniProt ID: {uniprot_id}")
        return uniprot_id


def batch_download_alphafold_structure(task_name="ASD", dataset_dir='task', uniprot_id_column='pdb_uniprot'):
    task_dir = f"{parent_dir}/{dataset_dir}/{task_name}"
    df = pd.read_csv(f"{task_dir}/{task_name}.csv", sep='\t')
    uniprot_ids = list(set(df[uniprot_id_column].to_list()))
    error_uniprot_ids = []
    for uniprot_id in uniprot_ids:
        rst = download_alphafold_structure(uniprot_id, 'pdbs')
        if rst is not None:
            error_uniprot_ids.append(rst)
    with open(f'error_uniprot_ids.txt', 'w') as f:
        for item in error_uniprot_ids:
            f.write(f"{item}\n")
    print(error_uniprot_ids)


################
#esm embedding
################

def generate_esm_embeddings_local(task_name, dataset_dir='task', esm_model_name='esm2_t6_8M_UR50D', 
                                  esm_model_simple_name='ESM-2b', batch_size=20):
    task_dir = f"{parent_dir}/{dataset_dir}/{task_name}"
    df = pd.read_csv(f"{task_dir}/{task_name}.csv", sep='\t')
    seq_ls = list(df[f'Sequence'])
    names = list(df['UniprotID'])
    tuple_ls = list(zip(names, seq_ls))
    save_path = parent_dir+f'/{dataset_dir}/{task_name}/{esm_model_simple_name}_seq_embed.npz'
    if not os.path.exists(f"{task_dir}/{esm_model_simple_name}_aa_embed/"): os.makedirs(f"{task_dir}/{esm_model_simple_name}_aa_embed/")
    features = generate_esm_embeddings(tuple_ls, esm_model_name, batch_size, save_dir=f"{task_dir}/{esm_model_simple_name}_aa_embed/")
    np.savez(save_path, data=features)

################
#build graph
################

aa_list = list("ACDEFGHIKLMNPQRSTVWY") + ["X"]
aa_to_idx = {aa: i for i, aa in enumerate(aa_list)}
ss_list = ['H', 'B', 'E', 'G', 'I', 'T', 'S', '-']
ss_to_idx = {ss: i for i, ss in enumerate(ss_list)}
def one_hot(idx, length):
    v = np.zeros(length, dtype=int)
    v[idx] = 1
    return v
def get_sidechain_vector(residue):
    if "CA" not in residue:
        return np.array([0.0, 0.0, 0.0])

    ca_coord = residue["CA"].coord
    sidechain_atoms = [atom for atom in residue if atom.get_id() not in ("N", "CA", "C", "O")]
    
    if not sidechain_atoms: 
        return np.array([0.0, 0.0, 0.0])
    
    sc_coords = np.array([atom.coord for atom in sidechain_atoms])
    sc_center = np.mean(sc_coords, axis=0)
    vector = sc_center - ca_coord
    return vector

def compute_centralities(residues, threshold=8.0):
    n = len(residues)
    ca_coords = [res["CA"].coord if "CA" in res else None for res in residues]
    degree_centrality = np.zeros(n, dtype=int)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        if ca_coords[i] is None:
            continue
        for j in range(i + 1, n):
            if ca_coords[j] is None:
                continue
            dist = np.linalg.norm(ca_coords[i] - ca_coords[j])
            if dist <= threshold:
                degree_centrality[i] += 1
                degree_centrality[j] += 1
                G.add_edge(i, j)
        eig_cent_dict = nx.eigenvector_centrality_numpy(G, max_iter=5000)
        eigenvector_centrality = np.array([eig_cent_dict[i] for i in range(n)])
    return degree_centrality, eigenvector_centrality

def protein_common_embedding(pdb_path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("struct", pdb_path)
    model = structure[0]
    dssp = DSSP(model, pdb_path)
    residues = [model[chain_id][res_id] for (chain_id, res_id) in dssp.keys()]
    degree_centrality, eigenvector_centrality = compute_centralities(residues, threshold=8.0)
    embeddings = []
    coords = []
    for idx, k in enumerate(dssp.keys()):
        chain_id, res_id = k
        residue = model[chain_id][res_id]
        aa = dssp[k][1]
        ss = dssp[k][2]
        acc = dssp[k][3]
        bfactor = residue["CA"].get_bfactor() if "CA" in residue else 0.0
        sc_vector = get_sidechain_vector(residue)
        if aa not in aa_to_idx:
            aa = "X"
        if ss not in ss_to_idx:
            ss = "-"
        aa_onehot = one_hot(aa_to_idx[aa], len(aa_list))
        ss_onehot = one_hot(ss_to_idx[ss], len(ss_list))
        embedding = np.concatenate([
            aa_onehot, ss_onehot, [acc, bfactor/100], sc_vector,
            [degree_centrality[idx], eigenvector_centrality[idx]]
        ])
        ca_coord = residue["CA"].coord if "CA" in residue else np.array([0.0, 0.0, 0.0])
        coords.append(ca_coord)
        embeddings.append(embedding)
    return np.array(embeddings), np.array(coords)

def process_pdb(input_path, output_path):
    with open(input_path) as f:
        lines = f.readlines()
    cryst1_lines = [line for line in lines if line.startswith("CRYST1")]
    start_idx = 0
    for i, line in enumerate(lines):
        if line.startswith("MODEL"):
            start_idx = i
            break

    with open(output_path, "w") as out:
        for line in cryst1_lines:
            out.write(line)
        for line in lines[start_idx:]:
            out.write(line)

def task_protein_common_embedding(task_name):            
    input_folder = f"/task/{task_name}/pdbs/"
    input_noheader_folder = f"/task/{task_name}/pdbs_noheader/"
    save_folder = f"/task/{task_name}/pdb_embeddings/"
    error_ls = []
    for file in os.listdir(input_folder):
        try:
            process_pdb(f"{input_folder}/{file}", f"{input_noheader_folder}/{file}")
            embeddings,coords =  protein_common_embedding(f"{input_noheader_folder}/{file}")
            output_path = os.path.join(f"{save_folder}/{file.split('.')[0]}.npz")
            np.savez(output_path, embeddings=embeddings, coords=coords)
        except:
            error_ls.append(file)
    print(error_ls)


def extract_residues_and_coords(pdb_file):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("struct", pdb_file)
    residues, ca_coords = [], []
    for model in structure:
        for chain in model:
            for res in chain:
                if res.id[0] != " ":
                    continue
                if "CA" not in res:
                    continue
                residues.append(res)
                ca_coords.append(res["CA"].coord)
    return residues, np.array(ca_coords)


def build_local_subgraph(residues, ca_coords, center_idx, threshold=8.0):
    center_coord = ca_coords[center_idx]
    neighbor_idx = []
    for i, coord in enumerate(ca_coords):
        dist = np.linalg.norm(center_coord - coord)
        if dist <= threshold:
            neighbor_idx.append(i)
    mapping = {old: new for new, old in enumerate(neighbor_idx)}
    g = dgl.graph(([], []), num_nodes=len(neighbor_idx))
    for i in neighbor_idx:
        for j in neighbor_idx:
            if i >= j:
                continue
            dist = np.linalg.norm(ca_coords[i] - ca_coords[j])
            if dist <= threshold:
                g.add_edges(mapping[i], mapping[j])
                g.add_edges(mapping[j], mapping[i])
    return g, mapping


def batch_build_local_graph(task_name):
    save_folder = f"task/{task_name}/dgl_subs"
    os.makedirs(save_folder, exist_ok=True)
    df = pd.read_csv(f"task/{task_name}/{task_name}.csv", sep='\t')
    subgraphs = []
    for _, row in df.iterrows():
        uniprot_id = row['UniprotID']
        emb_data = np.load(f"task/{task_name}/pdb_embeddings/{uniprot_id}.npz")['embeddings']
        pdb = f"task/{task_name}/pdbs/{uniprot_id}.pdb"
        residues, ca_coords = extract_residues_and_coords(pdb)
        Positive_Labels = [int(i) - 1 for i in row['Positive_Label'].split('_')]
        Negative_Labels = [int(i) - 1 for i in row['Negative_Label'].split('_')]
        for idx in Positive_Labels:
            if idx < len(residues):
                g, mapping = build_local_subgraph(residues, ca_coords, idx, threshold=8.0)
                node_feats = torch.tensor(np.array([emb_data[m] for m in mapping]), dtype=torch.float32)
                g.ndata['feat'] = node_feats
                dgl.save_graphs(os.path.join(save_folder, f"{uniprot_id}_pos_{idx}.dgl"), [g])
        for idx in Negative_Labels:
            if idx < len(residues):
                g, mapping = build_local_subgraph(residues, ca_coords, idx, threshold=8.0)
                node_feats = torch.tensor(np.array([emb_data[m] for m in mapping]), dtype=torch.float32)
                g.ndata['feat'] = node_feats
                dgl.save_graphs(os.path.join(save_folder, f"{uniprot_id}_neg_{idx}.dgl"), [g])

if __name__ == "__main__":
    generate_esm_embeddings_local(task_name='ASD_AS')
    batch_download_alphafold_structure(task_name="ASD_AS")
    batch_build_local_graph('ASD_AS')
