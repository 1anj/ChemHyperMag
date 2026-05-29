"""
ChebNet layer for DGL compatibility.

Provides ChebnetII layer adapted for use with DGL graphs.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from dgl.nn.pytorch import GraphConv


def cheby(i: int, x: float) -> float:
    """
    Evaluate Chebyshev polynomial of the first kind T_i(x).
    
    Uses the recurrence relation:
    T_0(x) = 1
    T_1(x) = x
    T_{i+1}(x) = 2*x*T_i(x) - T_{i-1}(x)
    
    Args:
        i: Polynomial order (non-negative integer)
        x: Point at which to evaluate
        
    Returns:
        Value of T_i(x)
    """
    if i == 0:
        return 1.0
    elif i == 1:
        return x
    else:
        T_prev2 = 1.0  # T_0
        T_prev1 = x    # T_1
        for _ in range(2, i + 1):
            T_curr = 2 * x * T_prev1 - T_prev2
            T_prev2 = T_prev1
            T_prev1 = T_curr
        return T_prev1


class ChebnetIILayer(nn.Module):
    """
    ChebnetII layer adapted for DGL graphs.
    
    The layer computes spectral convolution using Chebyshev polynomials on
    the normalized graph Laplacian L = I - D^{-1/2}AD^{-1/2}.
    
    Args:
        in_features: Input feature dimension
        out_feats: Output feature dimension  
        K: Order of Chebyshev polynomial (number of hops)
        bias: Whether to include a bias term
        init_coeffs: Whether to initialize coefficients with Chebyshev nodes
    """
    
    def __init__(
        self,
        in_features: int,
        out_feats: int,
        K: int = 2,
        bias: bool = True,
        init_coeffs: bool = False,
        activation=F.relu,
        residual: bool = True,
        batchnorm: bool = True
    ):
        super(ChebnetIILayer, self).__init__()
        
        self.K = K
        self.in_features = in_features
        self.out_feats = out_feats
        self.activation = activation
        self.residual = residual
        
        # Linear transformation
        self.linear = nn.Linear(in_features, out_feats, bias=False)
        
        # Learnable Chebyshev filter coefficients
        self.temp = nn.Parameter(torch.Tensor(K + 1))
        self._init_coeffs = init_coeffs
        self.reset_parameters()
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_feats))
        else:
            self.register_parameter('bias', None)
        
        if residual:
            self.res_connection = nn.Linear(in_features, out_feats)
        
        if batchnorm:
            self.bn = nn.BatchNorm1d(out_feats)
        else:
            self.bn = None
    
    def reset_parameters(self):
        """Initialize filter coefficients."""
        self.temp.data.fill_(1.0)
        
        if self._init_coeffs:
            # Initialize with Chebyshev node values
            for j in range(self.K + 1):
                x_j = math.cos((self.K - j + 0.5) * math.pi / (self.K + 1))
                self.temp.data[j] = x_j ** 2
    
    def forward(self, batched_graph, node_features):
        """
        Forward pass through ChebnetII layer.
        
        Args:
            batched_graph: DGL batched graph
            node_features: Node features tensor of shape (N, in_features)
            
        Returns:
            Updated node features of shape (N, out_feats)
        """
        # Apply linear transformation first
        x = self.linear(node_features)
        
        # Compute filter coefficients
        coe_tmp = F.relu(self.temp)
        coe = coe_tmp.clone()
        
        for i in range(self.K + 1):
            coe[i] = coe_tmp[0] * cheby(i, math.cos((self.K + 0.5) * math.pi / (self.K + 1)))
            for j in range(1, self.K + 1):
                x_j = math.cos((self.K - j + 0.5) * math.pi / (self.K + 1))
                coe[i] = coe[i] + coe_tmp[j] * cheby(i, x_j)
            coe[i] = 2 * coe[i] / (self.K + 1)
        
        # Compute normalized Laplacian propagation using DGL message passing
        # L = I - D^{-1/2}AD^{-1/2}, L_tilde = L - I = -D^{-1/2}AD^{-1/2}
        
        with batched_graph.local_scope():
            # Compute D^{-1/2}
            degs = batched_graph.in_degrees().float().clamp(min=1)
            norm = torch.pow(degs, -0.5)
            norm = norm.to(x.device).unsqueeze(1)
            
            # T_0 = x
            Tx_0 = x
            out = coe[0] / 2 * Tx_0
            
            if self.K >= 1:
                # T_1 = L_tilde * x = -D^{-1/2}AD^{-1/2}x
                # For simplicity, we use the approximation via message passing
                batched_graph.ndata['h'] = x * norm
                batched_graph.update_all(dgl.function.copy_u('h', 'm'), dgl.function.sum('m', 'neigh'))
                Tx_1 = -norm * batched_graph.ndata['neigh']
                out = out + coe[1] * Tx_1
                
                # Higher order Chebyshev polynomials
                for k in range(2, self.K + 1):
                    batched_graph.ndata['h'] = Tx_1 * norm
                    batched_graph.update_all(dgl.function.copy_u('h', 'm'), dgl.function.sum('m', 'neigh'))
                    Tx_2 = -2 * norm * batched_graph.ndata['neigh'] - Tx_0
                    out = out + coe[k] * Tx_2
                    Tx_0, Tx_1 = Tx_1, Tx_2
        
        # Add bias
        if self.bias is not None:
            out = out + self.bias
        
        # Apply activation
        if self.activation is not None:
            out = self.activation(out)
        
        # Residual connection
        if self.residual:
            res_feats = self.activation(self.res_connection(node_features)) if self.activation else self.res_connection(node_features)
            out = out + res_feats
        
        # Batch normalization
        if self.bn is not None:
            out = self.bn(out)
        
        return out


class ChebnetIIEncoder(nn.Module):
    """
    Multi-layer ChebnetII encoder.
    
    Args:
        in_features: Input feature dimension
        hidden_features: Hidden layer dimension
        conv2_out_dim: Second conv layer output dimension
        gnn_out_feats: Final output dimension
        K: Chebyshev polynomial order
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        conv2_out_dim: int,
        gnn_out_feats: int,
        K: int = 2
    ):
        super(ChebnetIIEncoder, self).__init__()
        
        self.conv1 = ChebnetIILayer(in_features, hidden_features, K=K)
        self.conv2 = ChebnetIILayer(hidden_features, conv2_out_dim, K=K)
        self.conv3 = ChebnetIILayer(conv2_out_dim, gnn_out_feats, K=K)
    
    def forward(self, batched_graph, node_features):
        """
        Forward pass through 3-layer ChebnetII encoder.
        
        Args:
            batched_graph: DGL batched graph
            node_features: Node features
            
        Returns:
            Encoded node features
        """
        node_features = self.conv1(batched_graph, node_features)
        node_features = self.conv2(batched_graph, node_features)
        node_features = self.conv3(batched_graph, node_features)
        return node_features
