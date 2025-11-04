import torch
import torch.nn as nn
import torch.nn.functional as F
F.gumbel_softmax

Tensor = torch.Tensor


class GCM(nn.Module):
    def __init__(self, gnn, in_feats, out_feats, num_nodes, num_edges, num_inds=None, num_cls=None, num_samples=None, net_type='subject', use_init_struc=False, init_struc=None, structure_learning=False, batch_size=32):
        super(GCM, self).__init__()
        self.num_edges = int(num_edges / 100 * num_nodes * (num_nodes - 1) / 2)
        self.gnn = gnn
        self.net_type = net_type
        net_type_dict = {'subject': num_inds, 'group': num_cls, 'sample': num_samples, 'project': 1}
        self.num_nets = net_type_dict[self.net_type]
        self.use_init_struc = use_init_struc
        self.train_flag = structure_learning
        if self.use_init_struc == True:
            self.nets = nn.Parameter(torch.tensor(init_struc, dtype=torch.float32))
        else:
            self.nets = nn.Parameter(torch.randn(self.num_nets, num_nodes, num_nodes))
        self.batch_size = batch_size
        self.linear = nn.Linear(out_feats, num_cls)
        self.grad_weight = num_samples // self.num_nets

    def forward(self, data, net_index):
        x = data
        if self.net_type == 'project':
            current_batch_size = x.shape[0]
            selected_nets = self.nets.repeat([current_batch_size, 1, 1])
        else:
            selected_nets = self.nets[net_index]
        if self.train_flag == False:
            adj_matrix = selected_nets
        else:
            if self.net_type == 'project':
                network_structure = selected_nets
            else:
                network_structure = torch.squeeze(selected_nets)
            network_structure = torch.sigmoid(network_structure)
            adj_matrix = self.gumbel_softkmax(network_structure, k=self.num_edges, hard=True)
        embeddings = self.gnn(x, adj_matrix / self.grad_weight)
        output = self.linear(embeddings)
        return output, embeddings, adj_matrix# , alpha

    def gumbel_softkmax(self, logits: Tensor, tau: float = 1, k: int = 20, hard: bool = False) -> Tensor:
        gumbels = (
            -torch.empty_like(logits, memory_format=torch.legacy_contiguous_format).exponential_().log()
        )  # ~Gumbel(0,1)
        gumbels = (logits + gumbels) / tau  # ~Gumbel(logits,tau)
        y_soft = torch.sigmoid((gumbels + gumbels.transpose(1, 2))/2).view(logits.shape[0], -1).view_as(logits) #.softmax(-1)
        k = (y_soft-torch.diag_embed(torch.diagonal(y_soft, dim1=-2, dim2=-1))/2).sum(dim=(-2, -1)).int()
        if hard:
            B, N, M = y_soft.shape
            device = y_soft.device
            batch_flat = y_soft.view(B, -1)
            sorted_values, sorted_indices = torch.sort(batch_flat, dim=1, descending=True)  # 形状 (B, N*M)
            range_indices = torch.arange(N*M, device=device).unsqueeze(0).expand(B, -1)  # 形状 (B, N*M)
            k_expand = k.unsqueeze(1)
            mask = range_indices < k_expand
            output_flat = torch.zeros_like(batch_flat)
            # topk_values = sorted_values * mask.float()
            output_flat.scatter_(1, sorted_indices, 1.0)
            y_hard = output_flat.view_as(logits)
            ret = y_hard - y_soft.detach() + y_soft
        else:
            # Reparametrization trick.
            ret = y_soft
        return ret