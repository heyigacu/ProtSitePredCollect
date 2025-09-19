import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from dgl.nn import GraphConv
from dgl.nn.pytorch.glob import AvgPooling

class DGLGCN(nn.Module):
    def __init__(self, in_feats, hidden_feats, out_feats):
        super(DGLGCN, self).__init__()
        self.conv1 = GraphConv(in_feats, hidden_feats, allow_zero_in_degree=True)
        self.conv2 = GraphConv(hidden_feats, out_feats, allow_zero_in_degree=True)

    def forward(self, g, x):
        g = dgl.add_self_loop(g)
        x = F.relu(self.conv1(g, x))
        x = F.relu(self.conv2(g, x))
        return x  
    

class AttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(AttentionBlock, self).__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x, y=None, z=None):
        if y is None or z is None:
            y = z = x
        attn_output, _ = self.attn(x, y, z)
        x = self.norm1(x + attn_output)
        x = self.norm2(x + self.ffn(x))
        return x

class BiDirectionCrossAttentionPredictor(nn.Module):
    def __init__(self, seq_dim, gcn_in, gcn_hidden, gcn_out, embed_dim, num_heads):
        super(BiDirectionCrossAttentionPredictor, self).__init__()
        self.gcn = DGLGCN(gcn_in, gcn_hidden, gcn_out)
        self.seq_fc = nn.Linear(seq_dim, embed_dim)
        self.cross_attn_seq2graph = AttentionBlock(embed_dim, num_heads)
        self.cross_attn_graph2seq = AttentionBlock(embed_dim, num_heads)
        self.classifier = nn.Linear(2 * embed_dim, 2)

    def forward(self, seq_list, g, len_seqs, len_gs):
        gcn_feat = self.gcn(g, g.ndata['feat'])
        pooled = []
        g_offset = 0
        for seq_i, l_seq, l_g in zip(seq_list, len_seqs, len_gs):
            seq_emb = self.seq_fc(seq_i)          
            seq_emb_unsq = seq_emb.unsqueeze(1)    
            g_emb = gcn_feat[g_offset:g_offset+l_g]
            g_offset += l_g
            g_emb_unsq = g_emb.unsqueeze(1)     
            out1 = self.cross_attn_seq2graph(seq_emb_unsq, g_emb_unsq, g_emb_unsq).mean(dim=0)
            out2 = self.cross_attn_graph2seq(g_emb_unsq, seq_emb_unsq, seq_emb_unsq).mean(dim=0)
            pooled.append(torch.cat([out1, out2], dim=-1))
        pooled = torch.cat(pooled, dim=0)
        pred = self.classifier(pooled)
        return pred



class CrossAndSelfAttentionPredictor(nn.Module):
    def __init__(self, seq_dim, gcn_in, gcn_hidden, gcn_out, embed_dim, num_heads):
        super(CrossAndSelfAttentionPredictor, self).__init__()
        self.gcn = DGLGCN(gcn_in, gcn_hidden, gcn_out)
        self.seq_fc = nn.Linear(seq_dim, embed_dim)
        self.cross_attn = AttentionBlock(embed_dim, num_heads)
        self.self_attn = AttentionBlock(embed_dim, num_heads)
        self.classifier = nn.Linear(embed_dim, 2)

    def forward(self, seq_list, g, len_seqs, len_gs):
        gcn_feat = self.gcn(g, g.ndata['feat'])
        pooled = []
        g_offset = 0
        for seq_i, l_seq, l_g in zip(seq_list, len_seqs, len_gs):
            seq_emb = self.seq_fc(seq_i)
            seq_emb_unsq = seq_emb.unsqueeze(1)
            g_emb = gcn_feat[g_offset:g_offset+l_g]
            g_offset += l_g
            g_emb_unsq = g_emb.unsqueeze(1)
            cross_out = self.cross_attn(seq_emb_unsq, g_emb_unsq, g_emb_unsq)
            self_out = self.self_attn(cross_out)
            graph_embed = self_out.mean(dim=0)
            pooled.append(graph_embed)
        pooled = torch.cat(pooled, dim=0)
        pred = self.classifier(pooled)
        return pred



class CrossAttentionPredictor(nn.Module):
    def __init__(self, seq_dim, gcn_in, gcn_hidden, gcn_out, embed_dim, num_heads):
        super(CrossAttentionPredictor, self).__init__()
        self.gcn = DGLGCN(gcn_in, gcn_hidden, gcn_out)
        self.seq_fc = nn.Linear(seq_dim, embed_dim)
        self.cross_attn = AttentionBlock(embed_dim, num_heads)
        self.classifier = nn.Linear(embed_dim, 2)

    def forward(self, seq_list, g, len_seqs, len_gs):
        gcn_feat = self.gcn(g, g.ndata['feat'])
        pooled = []
        g_offset = 0
        for seq_i, l_seq, l_g in zip(seq_list, len_seqs, len_gs):
            seq_emb = self.seq_fc(seq_i)
            seq_emb_unsq = seq_emb.unsqueeze(1)
            g_emb = gcn_feat[g_offset:g_offset+l_g]
            g_offset += l_g
            g_emb_unsq = g_emb.unsqueeze(1)
            cross_out = self.cross_attn(seq_emb_unsq, g_emb_unsq, g_emb_unsq)
            graph_embed = cross_out.mean(dim=0)
            pooled.append(graph_embed)
        pooled = torch.cat(pooled, dim=0)
        pred = self.classifier(pooled)
        return pred
