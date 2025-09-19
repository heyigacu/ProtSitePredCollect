import torch
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
import torch.nn as nn
from dataset import SubgraphDataset, collate_fn
from model import CrossAndSelfAttentionPredictor

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dataset = SubgraphDataset('ASD_AS')
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
train_loader = DataLoader(train_dataset, batch_size=20, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=20, shuffle=False, collate_fn=collate_fn)

model = CrossAndSelfAttentionPredictor(seq_dim=320, gcn_in=36, gcn_hidden=64, gcn_out=128, embed_dim=128, num_heads=4).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()
best_val_loss = float('inf')
patience = 10
counter = 0

for epoch in range(100):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for batched_graph, labels, seq_list, len_seqs, len_gs in train_loader:
        batched_graph = batched_graph.to(device)
        labels = labels.to(device)
        seq_list = [s.to(device) for s in seq_list]
        optimizer.zero_grad()
        out = model(seq_list, batched_graph, len_seqs, len_gs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        preds = torch.argmax(out, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    train_loss = total_loss / len(train_loader)
    train_acc = correct / total

    model.eval()
    val_loss = 0
    correct_val = 0
    total_val = 0
    with torch.no_grad():
        for batched_graph, labels, seq_list, len_seqs, len_gs in val_loader:
            batched_graph = batched_graph.to(device)
            labels = labels.to(device)
            seq_list = [s.to(device) for s in seq_list]
            out = model(seq_list, batched_graph, len_seqs, len_gs)
            val_loss += criterion(out, labels).item()
            preds = torch.argmax(out, dim=1)
            correct_val += (preds == labels).sum().item()
            total_val += labels.size(0)
    val_loss /= len(val_loader)
    val_acc = correct_val / total_val
    print(f"Epoch {epoch+1}, Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        counter = 0
        torch.save(model.state_dict(), 'best_model.pt')
    else:
        counter += 1
        if counter >= patience:
            break
