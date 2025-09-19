import os
import torch
from torch.utils.data import Dataset
import dgl
import pandas as pd
import numpy as np

class SubgraphDataset(Dataset):
    def __init__(self, task_name, subgraph_folder=None):
        self.task_name = task_name
        df = pd.read_csv(f"task/{task_name}/{task_name}.csv", sep='\t')
        uniprot_ids = df['uniprot_id'].to_list()
        self.embeddings_dict = {}
        for uniprot_id in uniprot_ids:
            self.embeddings_dict[uniprot_id] = torch.from_numpy(
                np.load(f"task/{task_name}/ESM-2b_aa_embed/{uniprot_id}.npz")['data']
            )
        self.subgraph_folder = subgraph_folder or f"task/{task_name}/dgl_subs"
        self.graph_files = [f for f in os.listdir(self.subgraph_folder) if f.endswith(".dgl")]
        self.graph_files.sort()

    def __len__(self):
        return len(self.graph_files)

    def __getitem__(self, idx):
        file = self.graph_files[idx]
        path = os.path.join(self.subgraph_folder, file)
        graphs, _ = dgl.load_graphs(path)
        g = graphs[0]
        label = 1 if "_pos_" in file else 0
        uniprot_id = file.split('_')[0]
        seq_feat = self.embeddings_dict[uniprot_id]

        seq_len = seq_feat.shape[0] 
        num_nodes = g.num_nodes()   

        return g, label, seq_feat, seq_len, num_nodes


def collate_fn(batch):
    graphs, labels, seqs, seq_lens, num_nodes_list = zip(*batch)
    batched_graph = dgl.batch(graphs)
    labels = torch.tensor(labels, dtype=torch.long)
    return batched_graph, labels, list(seqs), list(seq_lens), list(num_nodes_list)

