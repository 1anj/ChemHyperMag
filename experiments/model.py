import torch
import torch.nn.functional as F
import dgl
from dgl.readout import sum_nodes
from dgl.nn.pytorch.conv import GraphConv
from dgl.nn.pytorch import SAGEConv
from torch import nn
import torch.nn.init as init
from .chebnet import ChebnetIILayer
from .modules import MagneticChebNetEncoder

class InputProjector(nn.Module):
    def __init__(self, atom_input_dim, hyperedge_input_dim, output_dim):
        super(InputProjector, self).__init__()
        self.atom_encoder = nn.Linear(atom_input_dim, output_dim)
        self.hyperedge_encoder = nn.Linear(hyperedge_input_dim, output_dim)
        self.atom_input_dim = atom_input_dim
        self.hyperedge_input_dim = hyperedge_input_dim
        self.proj = nn.LayerNorm(output_dim)

    def forward(self, batched_graph, feats):
        is_hyperedge = batched_graph.ndata['is_hyperedge'].bool()
        is_atom = ~is_hyperedge

        # Process atoms and hyperedges separately, then concatenate
        projected_blocks = []
        index_blocks = []

        if is_atom.any():
            atom_feats = feats[is_atom][:, :self.atom_input_dim]
            projected_atoms = self.atom_encoder(atom_feats)
            projected_blocks.append(projected_atoms)
            index_blocks.append(is_atom.nonzero(as_tuple=True)[0])

        if is_hyperedge.any():
            hyperedge_feats = feats[is_hyperedge][:, :self.hyperedge_input_dim]
            projected_hyperedges = self.hyperedge_encoder(hyperedge_feats)
            projected_blocks.append(projected_hyperedges)
            index_blocks.append(is_hyperedge.nonzero(as_tuple=True)[0])

        # Reconstruct in original order without inplace operations
        h = torch.zeros(
            feats.shape[0],
            self.atom_encoder.out_features,
            device=feats.device,
            dtype=feats.dtype,
        )
        all_projected = torch.cat(projected_blocks, dim=0)
        all_indices = torch.cat(index_blocks, dim=0)
        h = h.index_copy(0, all_indices, all_projected)

        h = self.proj(h)
        h = F.relu(h)
        return h

class ResGCNLayer(nn.Module):
    def __init__(self, in_features, out_features, activation=F.relu, residual=True, batchnorm=True):
        super(ResGCNLayer, self).__init__()

        self.activation = activation
        self.graph_conv_layer = GraphConv(in_features, out_features, bias=True, activation=activation, allow_zero_in_degree=True)
        self.residual = residual
        if residual:
            self.res_connection = nn.Linear(in_features, out_features)

        self.bn = batchnorm
        if batchnorm:
            self.bn_layer = nn.BatchNorm1d(out_features)

    def forward(self, batched_graph, node_features):
        new_feats = self.graph_conv_layer(batched_graph, node_features)
        if self.residual:
            res_feats = self.activation(self.res_connection(node_features))
            new_feats = new_feats + res_feats
        if self.bn:
            new_feats = self.bn_layer(new_feats)
        return new_feats


class NewResGCNLayer(nn.Module):
    def __init__(self, in_features, out_features, activation=F.relu, residual=True, batchnorm=True,
                 dynamic_residual=False, use_attention=False, feature_dropout=0.0):
        super(NewResGCNLayer, self).__init__()

        self.activation = activation
        self.graph_conv_layer = GraphConv(in_features, out_features, bias=True, activation=activation, allow_zero_in_degree=True)
        self.residual = residual
        self.dynamic_residual = dynamic_residual
        self.use_attention = use_attention
        self.feature_dropout = feature_dropout

        if residual:
            self.res_connection = nn.Linear(in_features, out_features)

        self.bn = batchnorm
        if batchnorm:
            self.bn_layer = nn.BatchNorm1d(out_features)

        if use_attention:
            self.attention_layer = nn.Linear(out_features, 1)

    def forward(self, batched_graph, node_features):
        new_feats = self.graph_conv_layer(batched_graph, node_features)
        if self.residual:
            if self.dynamic_residual:
                res_weights = torch.sigmoid(self.res_connection(node_features))
                res_feats = self.activation(self.res_connection(node_features)) * res_weights
            else:
                res_feats = self.activation(self.res_connection(node_features))
            new_feats = new_feats + res_feats

        if self.feature_dropout > 0.0:
            new_feats = F.dropout(new_feats, p=self.feature_dropout, training=self.training)

        if self.use_attention:
            attention_weights = torch.sigmoid(self.attention_layer(new_feats))
            new_feats = new_feats * attention_weights
        if self.bn:
            new_feats = self.bn_layer(new_feats)

        return new_feats

class GraphSAGELayer(nn.Module):
    def __init__(self, in_features, out_features, activation=F.relu, residual=True, batchnorm=True):
        super(GraphSAGELayer, self).__init__()
        self.activation = activation
        self.sage_conv = SAGEConv(in_features, out_features, 'mean')
        self.residual = residual
        if residual:
            self.res_connection = nn.Linear(in_features, out_features)
        self.bn = batchnorm
        if batchnorm:
            self.bn_layer = nn.BatchNorm1d(out_features)

    def forward(self, batched_graph, node_features):
        new_feats = self.sage_conv(batched_graph, node_features)
        if self.residual:
            res_feats = self.activation(self.res_connection(node_features))
            new_feats = new_feats + res_feats
        if self.bn:
            new_feats = self.bn_layer(new_feats)

        return new_feats



class WeightAndSum(nn.Module):
    def __init__(self, in_features, task_num=1, attention=True, return_weight=False):
        super(WeightAndSum, self).__init__()
        self.attention = attention
        self.in_features = in_features
        self.task_num = task_num
        self.return_weight=return_weight
        self.atom_weighting_specific = nn.ModuleList([self.atom_weight(self.in_features) for _ in range(self.task_num)])
        self.shared_weighting = self.atom_weight(self.in_features)
    def forward(self, batched_graph, feats):
        feat_list = []
        atom_list = []
        # Calculate specific feats
        for i in range(self.task_num):
            with batched_graph.local_scope():
                batched_graph.ndata['h'] = feats
                weight = self.atom_weighting_specific[i](feats)
                batched_graph.ndata['w'] = weight
                specific_feats_sum = sum_nodes(batched_graph, 'h', 'w')
                atom_list.append(batched_graph.ndata['w'])
            feat_list.append(specific_feats_sum)

        # Calculate shared feats
        with batched_graph.local_scope():
            batched_graph.ndata['h'] = feats
            batched_graph.ndata['w'] = self.shared_weighting(feats)
            shared_feats_sum = sum_nodes(batched_graph, 'h', 'w')
        if self.attention:
            if self.return_weight:
                return feat_list, atom_list
            else:
                return feat_list
        else:
            return shared_feats_sum

    def atom_weight(self, in_features):
        return nn.Sequential(
            nn.Linear(in_features, 1),
            nn.Sigmoid()
            )




class ChemHyperMag(nn.Module):
    def __init__(self, primary_task_index, in_features, hidden_features, device, out_features=64, molecular_embedding_dim=128, num_tasks=None, return_weight=False,
                 classifier_hidden_features=128, dropout=0.5,
                 use_chebnet=False, chebnet_K=2,
                 hyperedge_in_features=7, use_magnetic=False, magnetic_q=0.1, teleport_tau=0.15,
                 use_primary_centered_gate=True, use_dynamic_task_selection=True, similarity_threshold=0.7, min_aux_tasks=2,
                 use_hypergraph=True):
        super(ChemHyperMag, self).__init__()
        self.primary_task_index = primary_task_index
        self.device = device
        self.num_tasks = num_tasks
        self.return_weight = return_weight
        self.use_chebnet = use_chebnet
        self.use_magnetic = use_magnetic
        self.magnetic_q = magnetic_q
        self.teleport_tau = teleport_tau
        self.use_hypergraph = use_hypergraph
        
        # Gate and Task Parameters
        self.use_primary_centered_gate = use_primary_centered_gate
        self.use_dynamic_task_selection = use_dynamic_task_selection
        self.similarity_threshold = similarity_threshold
        self.min_aux_tasks = min_aux_tasks

        self.weighted_sum_readout = WeightAndSum(out_features, self.num_tasks, return_weight=self.return_weight)
        
        # Input Projector
        self.input_projector = InputProjector(in_features, hyperedge_in_features, hidden_features)
        
        if use_magnetic:
            # Use Magnetic ChebNet layers
            self.magnetic_encoder = MagneticChebNetEncoder(
                in_features=hidden_features,
                hidden_features=hidden_features,
                molecular_embedding_dim=molecular_embedding_dim,
                out_features=out_features,
                q=magnetic_q,
                teleport_tau=teleport_tau,
                K=chebnet_K
            )
            self.conv1 = None
            self.conv2 = None
            self.conv3 = None
        elif use_chebnet:
            # Use ChebnetII layers
            self.magnetic_encoder = None
            self.conv1 = ChebnetIILayer(hidden_features, hidden_features, K=chebnet_K)
            self.conv2 = ChebnetIILayer(hidden_features, molecular_embedding_dim, K=chebnet_K)
            self.conv3 = ChebnetIILayer(molecular_embedding_dim, out_features, K=chebnet_K)
        else:
            # Default ResGCN layers
            self.magnetic_encoder = None
            self.conv1 = ResGCNLayer(hidden_features, hidden_features)
            self.conv2 = ResGCNLayer(hidden_features, molecular_embedding_dim)
            self.conv3 = ResGCNLayer(molecular_embedding_dim, out_features)
        
  
        # Gating network for primary task-centered feature fusion
        self.gates = nn.ModuleList()
        
        for task_index in range(self.num_tasks):
            if task_index == self.primary_task_index:
                self.gates.append(None)
            else:
                self.gates.append(nn.Linear(out_features, 2))
        

        self.fc_in_feats = out_features
        self.fc_layers1 = nn.ModuleList([self.fc_layer(dropout, self.fc_in_feats, classifier_hidden_features) for _ in range(self.num_tasks)])
        self.fc_layers2 = nn.ModuleList(
            [self.fc_layer(dropout, classifier_hidden_features, classifier_hidden_features) for _ in range(self.num_tasks)])
        self.output_layer1 = nn.ModuleList(
            [self.output_layer(classifier_hidden_features, 1) for _ in range(self.num_tasks)])

        self.init_model()

    
    def init_model(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    m.bias.data.fill_(0.0)

    def _remove_hyperedge_nodes(self, batched_graph, node_features):
        """Drop hyperedge nodes while preserving graph-level batches."""
        batched_graph = batched_graph.to(node_features.device)
        if not self.use_hypergraph:
            graphs = dgl.unbatch(batched_graph)
            processed_graphs = []
            processed_feats = []
            node_offset = 0
            for graph in graphs:
                num_nodes = graph.num_nodes()
                graph_feats = node_features[node_offset:node_offset + num_nodes]
                is_atom = ~graph.ndata['is_hyperedge'].bool()
                processed_graphs.append(dgl.node_subgraph(graph, is_atom))
                processed_feats.append(graph_feats[is_atom])
                node_offset += num_nodes
            batched_graph = dgl.batch(processed_graphs).to(node_features.device)
            node_features = torch.cat(processed_feats, dim=0)
        return batched_graph, node_features

    def _extract_magnetic_properties(self, batched_graph, raw_node_feats):
        """Extract charge and electronegativity channels used by the magnetic encoder."""
        if not self.use_magnetic:
            return None, None

        electronegativity = torch.zeros(
            raw_node_feats.shape[0],
            device=raw_node_feats.device,
            dtype=raw_node_feats.dtype,
        )
        gasteiger_charge = torch.zeros_like(electronegativity)
        is_atom = ~batched_graph.ndata['is_hyperedge'].bool()
        if is_atom.any() and raw_node_feats.shape[1] >= 42:
            atom_indices = is_atom.nonzero(as_tuple=True)[0]
            atom_feats = raw_node_feats[is_atom]
            gasteiger_charge = gasteiger_charge.index_copy(0, atom_indices, atom_feats[:, 40])
            electronegativity = electronegativity.index_copy(0, atom_indices, atom_feats[:, 41] * 4.0)
        return electronegativity, gasteiger_charge

    def _encode_node_features(self, batched_graph, raw_node_feats, perturbation=0.0, q=None):
        batched_graph, raw_node_feats = self._remove_hyperedge_nodes(batched_graph, raw_node_feats)
        electronegativity, gasteiger_charge = self._extract_magnetic_properties(batched_graph, raw_node_feats)
        node_features = self.input_projector(batched_graph, raw_node_feats)

        if self.use_magnetic:
            node_features = self.magnetic_encoder(
                batched_graph,
                node_features,
                electronegativity,
                gasteiger_charge,
                perturbation=perturbation,
                q=q,
            )
        else:
            node_features = self.conv1(batched_graph, node_features)
            node_features = self.conv2(batched_graph, node_features)
            node_features = self.conv3(batched_graph, node_features)
        return batched_graph, node_features

    def forward(self, batched_graph, node_features, return_embedding=False, perturbation=0.0, return_logits_and_embedding=False):
        batched_graph, node_features = self._encode_node_features(batched_graph, node_features, perturbation=perturbation)

        task_embeddings = self.weighted_sum_readout(batched_graph, node_features)
        if isinstance(task_embeddings, tuple):
            task_embeddings = task_embeddings[0]
             
        if return_embedding:
            return task_embeddings[self.primary_task_index]

        candidate_indices = None
        if self.use_dynamic_task_selection and self.num_tasks > 1:
            candidate_indices = [self.primary_task_index]
            primary_feats = task_embeddings[self.primary_task_index]
            similarity_scores = []
            for task_index in range(self.num_tasks):
                if task_index == self.primary_task_index:
                    continue
                similarity = F.cosine_similarity(
                    primary_feats,
                    task_embeddings[task_index],
                    dim=1,
                ).mean().item()
                similarity_scores.append((task_index, similarity))

            similarity_scores.sort(key=lambda item: item[1], reverse=True)
            added_auxiliary_tasks = 0
            for task_index, score in similarity_scores:
                if score > self.similarity_threshold or added_auxiliary_tasks < self.min_aux_tasks:
                    candidate_indices.append(task_index)
                    added_auxiliary_tasks += 1

        fused_primary_embedding = self.compute_gating(
            batched_graph,
            node_features,
            task_embeddings,
            subset_indices=candidate_indices,
        )

        predictions = []
        for task_index in range(self.num_tasks):
            if task_index == self.primary_task_index and self.use_primary_centered_gate:
                mol_feats = fused_primary_embedding
            else:
                mol_feats = task_embeddings[task_index]

            h1 = self.fc_layers1[task_index](mol_feats)
            h2 = self.fc_layers2[task_index](h1)
            prediction = self.output_layer1[task_index](h2)
            predictions.append(prediction)
        predictions = torch.cat(predictions, dim=1)
        
        if return_logits_and_embedding:
            return predictions, task_embeddings[self.primary_task_index]
            
        return predictions

    def get_embedding(self, batched_graph, node_features, q=None):
        """Return the primary-task molecular embedding for raw node features."""
        batched_graph, node_features = self._encode_node_features(batched_graph, node_features, q=q)
        task_embeddings = self.weighted_sum_readout(batched_graph, node_features)
        if isinstance(task_embeddings, tuple):
            task_embeddings = task_embeddings[0]
        return task_embeddings[self.primary_task_index]

    def forward_contrastive(self, view1_data, view2_data):
        """
        Compute embeddings for two augmented views for contrastive learning.
        
        Args:
            view1_data, view2_data: Dicts containing 'batched_graph', 'node_features', 'q', etc.
            
        Returns:
            z1, z2: Embeddings for view 1 and view 2
        """
        z1 = self._compute_view_embedding(view1_data)
        z2 = self._compute_view_embedding(view2_data)
        return z1, z2

    def _compute_view_embedding(self, view_data):
        batched_graph = view_data['batched_graph'].to(self.device)
        node_features = view_data['node_features'].to(self.device)
        q_value = view_data.get('q', self.magnetic_q)
        if q_value is None:
            q_value = self.magnetic_q
        return self.get_embedding(batched_graph, node_features, q=q_value)

    def fc_layer(self, dropout, in_features, hidden_features):
        return nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, hidden_features),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_features)
            )

    def output_layer(self, hidden_features, out_features):
        return nn.Sequential(
                nn.Linear(hidden_features, out_features)
            )

    def atom_weight(self, in_features):
        return nn.Sequential(
            nn.Linear(in_features, 1),
            nn.Sigmoid()
            )

    def compute_gating(self, batched_graph, node_features, task_embeddings, subset_indices=None):
        """
        Primary task-centered gating fusion mechanism
        """
        fused_embeddings = []
        with batched_graph.local_scope():
            batched_graph.ndata['h'] = node_features
            graph_embedding = dgl.mean_nodes(batched_graph, 'h')

        primary_embedding = task_embeddings[self.primary_task_index]
        primary_embedding_expanded = torch.unsqueeze(primary_embedding, dim=1)

        if self.num_tasks == 1:
            return primary_embedding

        loop_indices = subset_indices if subset_indices is not None else range(self.num_tasks)

        for task_index in loop_indices:
            if task_index == self.primary_task_index:
                continue
            
            if task_index >= len(task_embeddings):
                continue

            auxiliary_embedding = task_embeddings[task_index]
            auxiliary_embedding_expanded = torch.unsqueeze(auxiliary_embedding, dim=1)

            gate_inputs = torch.cat(
                (auxiliary_embedding_expanded, primary_embedding_expanded),
                dim=1,
            )
            gate = self.gates[task_index](graph_embedding)
            gate = F.softmax(gate, dim=-1)
            gate = torch.unsqueeze(gate, dim=-1)

            fused_embeddings.append(torch.sum(gate_inputs * gate, dim=1))

        if len(fused_embeddings) == 0:
            return primary_embedding

        return sum(fused_embeddings)
    

