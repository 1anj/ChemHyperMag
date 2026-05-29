# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F

class InfoNCELoss(nn.Module):
    """
    InfoNCE Contrastive Loss
    
    Implements equations (3.19)-(3.23) from preliminaries.tex:
    - Cosine similarity: sim(u, v) = <u, v> / (||u||_2 * ||v||_2)
    - Symmetric InfoNCE loss with temperature parameter tau
    
    Args:
        temperature (float): Temperature parameter tau for scaling similarities
    """
    def __init__(self, temperature=0.07):
        super(InfoNCELoss, self).__init__()
        self.temperature = temperature
        
    def forward(self, embeddings_1, embeddings_2):
        """
        Compute symmetric InfoNCE loss for a batch of embedding pairs.
        
        Args:
            embeddings_1: Tensor of shape (B, p) - embeddings from view 1
            embeddings_2: Tensor of shape (B, p) - embeddings from view 2
            
        Returns:
            loss: Scalar tensor - symmetric InfoNCE loss
        """
        batch_size = embeddings_1.shape[0]
        
        # Normalize embeddings for cosine similarity (eq 3.19)
        embeddings_1 = F.normalize(embeddings_1, dim=1)
        embeddings_2 = F.normalize(embeddings_2, dim=1)
        
        # Compute similarity matrices (eq 3.21)
        # s_{ij}^{12} = sim(h_i^{(1)}, h_j^{(2)})
        sim_12 = torch.matmul(embeddings_1, embeddings_2.T) / self.temperature
        
        # s_{ij}^{21} = sim(h_i^{(2)}, h_j^{(1)})
        sim_21 = torch.matmul(embeddings_2, embeddings_1.T) / self.temperature
        
        # Create labels - diagonal elements are positive pairs
        labels = torch.arange(batch_size, device=embeddings_1.device)
        
        # Compute loss for view 1 -> view 2 (eq 3.22)
        # l_i^{(1)} = -log(exp(s_{ii}^{12}) / sum_j exp(s_{ij}^{12}))
        loss_12 = F.cross_entropy(sim_12, labels)
        
        # Compute loss for view 2 -> view 1 (eq 3.23)
        # l_i^{(2)} = -log(exp(s_{ii}^{21}) / sum_j exp(s_{ij}^{21}))
        loss_21 = F.cross_entropy(sim_21, labels)
        
        # Symmetric InfoNCE loss (eq 3.20)
        # L_NCE = (1 / 2B) * sum_i (l_i^{(1)} + l_i^{(2)})
        loss = (loss_12 + loss_21) / 2.0
        
        return loss


class MolecularAugmentation(nn.Module):
    """
    Molecular Augmentation for Contrastive Learning
    
    As described in preliminaries.tex (end of Section 3.4):
    "T perturbs Ξ^(q) while keeping the molecular hypergraph H=(V,E) fixed"
    
    Augmentation strategies:
    1. Perturb magnetic phase factor q
    2. Feature dropout
    3. Keep hypergraph structure unchanged
    
    Args:
        q_perturb_ratio (float): Ratio for perturbing magnetic phase parameter q
        feature_dropout (float): Dropout probability for node features
        perturb_mode (str): 'additive' or 'multiplicative' perturbation
    """
    def __init__(self, q_perturb_ratio=0.1, feature_dropout=0.1, perturb_mode='additive'):
        super(MolecularAugmentation, self).__init__()
        self.q_perturb_ratio = q_perturb_ratio
        self.feature_dropout = feature_dropout
        self.perturb_mode = perturb_mode
        self.dropout = nn.Dropout(p=feature_dropout)
        
    def perturb_q(self, q):
        """
        Perturb the magnetic phase scaling factor q.
        
        Args:
            q (float): Original magnetic phase parameter
            
        Returns:
            q_perturbed (float): Perturbed q value
        """
        if not self.training:
            return q
            
        if self.perturb_mode == 'additive':
            # Additive perturbation: q' = q + epsilon
            epsilon = torch.randn(1).item() * self.q_perturb_ratio
            q_perturbed = q + epsilon
        else:
            # Multiplicative perturbation: q' = q * (1 + epsilon)
            epsilon = torch.randn(1).item() * self.q_perturb_ratio
            q_perturbed = q * (1 + epsilon)
            
        # Ensure q stays positive
        q_perturbed = max(0.01, q_perturbed)
        
        return q_perturbed
    
    def augment_features(self, node_features):
        """
        Apply feature dropout augmentation.
        
        Args:
            node_features: Node feature tensor
            
        Returns:
            Augmented node features
        """
        if not self.training:
            return node_features
            
        return self.dropout(node_features)
    
    def forward(self, batched_graph, node_features, q=None, electronegativity=None, gasteiger_charge=None):
        """
        Generate two augmented views of the molecular graph.
        
        Args:
            batched_graph: DGL batched graph
            node_features: Node feature tensor
            q: Magnetic phase parameter (optional, for magnetic encoder)
            electronegativity: Electronegativity tensor (optional, for magnetic encoder)
            gasteiger_charge: Gasteiger charge tensor (optional, for magnetic encoder)
            
        Returns:
            Tuple of (view1_data, view2_data) where each is a dict containing:
                - 'batched_graph': graph (same for both views)
                - 'node_features': augmented features
                - 'q': perturbed q (if provided)
                - 'electronegativity': electronegativity (if provided)
                - 'gasteiger_charge': gasteiger charge (if provided)
        """
        # View 1: First augmentation
        view1_feats = self.augment_features(node_features)
        view1_q = self.perturb_q(q) if q is not None else None
        
        # View 2: Second augmentation (independent)
        view2_feats = self.augment_features(node_features)
        view2_q = self.perturb_q(q) if q is not None else None
        
        view1_data = {
            'batched_graph': batched_graph,
            'node_features': view1_feats,
            'q': view1_q,
            'electronegativity': electronegativity,
            'gasteiger_charge': gasteiger_charge
        }
        
        view2_data = {
            'batched_graph': batched_graph,
            'node_features': view2_feats,
            'q': view2_q,
            'electronegativity': electronegativity,
            'gasteiger_charge': gasteiger_charge
        }
        
        return view1_data, view2_data

class AutomaticWeightedLoss(nn.Module):
    def __init__(self, num=2, use_uncertainty=True, PRIMARY_TASK_INDEX=0, primary_task_weight=1.2,
                 use_contrastive=False, contrastive_base_weight=0.5):
        super(AutomaticWeightedLoss, self).__init__()
        self.use_uncertainty = use_uncertainty
        print("use multi uncertainty loss ", self.use_uncertainty)
        
        self.use_contrastive = use_contrastive
        self.contrastive_base_weight = contrastive_base_weight
        self.num_tasks = num
        
        total_params = num + (1 if use_contrastive else 0)
        params = torch.ones(total_params, requires_grad=True)
        self.params = torch.nn.Parameter(params)
        
        self.PRIMARY_TASK_INDEX = PRIMARY_TASK_INDEX
        self.primary_task_weight = primary_task_weight
        self.contrastive_index = num if use_contrastive else None

    def forward(self, *x, contrastive_loss=None):
        loss_sum = 0
        losses = x[0] if isinstance(x[0], (list, tuple)) else x
        
        if self.use_uncertainty:
            # Supervised tasks
            for i, loss in enumerate(losses):
                if i == self.PRIMARY_TASK_INDEX:
                    loss_sum += (self.primary_task_weight * 0.5 / (self.params[i] ** 2) ) * loss + torch.log(1 + self.params[i] ** 2)
                else:
                    loss_sum += 0.5 / (self.params[i] ** 2) * loss + torch.log(1 + self.params[i] ** 2)
            
            # Contrastive loss (if included)
            if self.use_contrastive and contrastive_loss is not None:
                idx = self.contrastive_index
                loss_sum += (self.contrastive_base_weight * 0.5 / (self.params[idx] ** 2)) * contrastive_loss + torch.log(1 + self.params[idx] ** 2)
                
        else:
            loss_sum = sum(losses)
            if self.use_contrastive and contrastive_loss is not None:
                loss_sum += self.contrastive_base_weight * contrastive_loss
                
        return loss_sum

if __name__ == '__main__':
    awl = AutomaticWeightedLoss(2)
    print(f"uncertainty weight params values: {[param.data.cpu().numpy() for param in awl.parameters()]}")
    
