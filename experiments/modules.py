"""
Magnetic Graph Neural Network Layers for ChemHyperMag.

This module implements the magnetic Laplacian-based graph convolution
as described in preliminaries.tex. Key components:

1. ChemicalPotential: Computes φ(u) = α·χ(u) + β·Q(u)
2. MarkovOperator: Builds directed Markov transition matrix with teleportation
3. MagneticAdjacency: Computes magnetic adjacency H^(q) from stationary flow
4. MagneticGCNLayer: Graph convolution using magnetic Laplacian
5. MagneticChebNetEncoder: Multi-layer encoder for molecular graphs
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from typing import Tuple, Optional
from .chebnet import cheby


class ChemicalPotential(nn.Module):
    """
    Compute chemical potential φ(u) = α·χ(u) + β·Q(u).
    
    The chemical potential biases the Markov random walk, making transitions
    more likely toward atoms with higher/lower electronegativity or charge.
    
    Args:
        init_alpha: Initial value for α (electronegativity weight)
        init_beta: Initial value for β (charge weight)
    """
    
    def __init__(self, init_alpha: float = 1.0, init_beta: float = 1.0):
        super(ChemicalPotential, self).__init__()
        self.alpha = nn.Parameter(torch.tensor(init_alpha))
        self.beta = nn.Parameter(torch.tensor(init_beta))
    
    def forward(
        self, 
        electronegativity: torch.Tensor, 
        gasteiger_charge: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute chemical potential for each atom.
        
        Args:
            electronegativity: χ(u) values, shape (N,)
            gasteiger_charge: Q(u) values, shape (N,)
            
        Returns:
            Chemical potential φ(u), shape (N,)
        """
        return self.alpha * electronegativity + self.beta * gasteiger_charge


class MarkovOperator(nn.Module):
    """
    Build ergodic Markov transition matrix with chemical potential bias.
    
    Given adjacency and chemical potentials, constructs:
    1. Base transition matrix P with potential-biased transitions
    2. Teleported matrix P^(τ) = (1-τ)P + τ·1·ν^T for ergodicity
    
    Args:
        teleport_tau: Teleportation probability τ ∈ (0, 1)
        num_power_iterations: Number of iterations to compute stationary distribution
    """
    
    def __init__(
        self, 
        teleport_tau: float = 0.15,
        num_power_iterations: int = 20
    ):
        super(MarkovOperator, self).__init__()
        self.teleport_tau = teleport_tau
        self.num_power_iterations = num_power_iterations
    
    def build_transition_matrix(
        self,
        adj: torch.Tensor,
        phi: torch.Tensor
    ) -> torch.Tensor:
        """
        Build biased transition matrix from adjacency and chemical potential.
        
        For each edge (u, v), transition probability is proportional to:
        exp(φ(v) - φ(u)) for potential-directed flow
        
        Args:
            adj: Binary adjacency matrix, shape (N, N)
            phi: Chemical potential, shape (N,)
            
        Returns:
            Row-stochastic transition matrix P, shape (N, N)
        """
        n = adj.shape[0]
        device = adj.device
        
        # Compute potential difference matrix: phi[v] - phi[u]
        phi_diff = phi.unsqueeze(0) - phi.unsqueeze(1)  # (N, N)
        
        # Biased transition weights: exp(phi[v] - phi[u]) * adj[u,v]
        # This makes transitions toward higher potential more likely
        weights = torch.exp(phi_diff) * adj  # (N, N)
        
        # Normalize to row-stochastic
        row_sums = weights.sum(dim=1, keepdim=True)
        row_sums = torch.clamp(row_sums, min=1e-10)
        P = weights / row_sums
        
        # Handle isolated nodes (no outgoing edges)
        isolated = (row_sums.squeeze() < 1e-9)
        if isolated.any():
            P[isolated] = 1.0 / n  # Uniform teleport for isolated nodes
        
        return P
    
    def apply_teleportation(self, P: torch.Tensor) -> torch.Tensor:
        """
        Apply teleportation for ergodicity: P^(τ) = (1-τ)P + τ·1·ν^T
        
        Uses uniform teleportation distribution ν = 1/n.
        
        Args:
            P: Base transition matrix, shape (N, N)
            
        Returns:
            Teleported transition matrix, shape (N, N)
        """
        n = P.shape[0]
        tau = self.teleport_tau
        
        # Uniform teleportation: ν = 1/n for all nodes
        nu = torch.ones(n, device=P.device) / n
        
        # P^(τ) = (1-τ)P + τ·1·ν^T
        P_teleport = (1 - tau) * P + tau * nu.unsqueeze(0)
        
        return P_teleport
    
    def compute_stationary(self, P: torch.Tensor) -> torch.Tensor:
        """
        Compute stationary distribution π via power iteration.
        
        π satisfies π^T P = π^T, i.e., π is the left eigenvector for eigenvalue 1.
        
        Args:
            P: Row-stochastic transition matrix, shape (N, N)
            
        Returns:
            Stationary distribution π, shape (N,)
        """
        n = P.shape[0]
        
        # Initialize uniform
        pi = torch.ones(n, device=P.device) / n
        
        # Power iteration: π ← P^T π
        for _ in range(self.num_power_iterations):
            pi = P.T @ pi
            pi = pi / pi.sum()  # Renormalize for numerical stability
        
        return pi
    
    def forward(
        self,
        adj: torch.Tensor,
        phi: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build teleported Markov operator and compute stationary distribution.
        
        Args:
            adj: Adjacency matrix, shape (N, N)
            phi: Chemical potential, shape (N,)
            
        Returns:
            Tuple of (P_teleport, pi):
            - P_teleport: Teleported transition matrix, shape (N, N)
            - pi: Stationary distribution, shape (N,)
        """
        P = self.build_transition_matrix(adj, phi)
        P_teleport = self.apply_teleportation(P)
        pi = self.compute_stationary(P_teleport)
        
        return P_teleport, pi


class MagneticAdjacency(nn.Module):
    """
    Compute magnetic adjacency matrix H^(q) from Markov operator.
    
    Steps:
    1. Stationary flow: Ã = diag(π) P
    2. Decompose: A^sym = (Ã + Ã^T)/2, A^skew = (Ã - Ã^T)/2
    3. Phase ratio: R = A^skew / (A^sym + ε)
    4. Phase map: Θ^(q) = 2πq · tanh(R)
    5. Magnetic adjacency: H^(q) = A^sym ⊙ exp(iΘ^(q))
    
    Args:
        q: Phase scaling factor (controls magnetic strength)
        epsilon: Small constant for numerical stability
    """
    
    def __init__(self, q: float = 0.1, epsilon: float = 1e-7):
        super(MagneticAdjacency, self).__init__()
        self.q = q
        self.epsilon = epsilon
    
    def forward(
        self,
        P: torch.Tensor,
        pi: torch.Tensor,
        perturbation: float = 0.0,
        q: Optional[float] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute magnetic adjacency matrix.
        
        Args:
            P: Transition matrix, shape (N, N)
            pi: Stationary distribution, shape (N,)
            perturbation: Magnitude of random noise added to phase map
            q: Optional phase scaling factor to override self.q
            
        Returns:
            Tuple of (H_mag, A_sym):
            - H_mag: Complex magnetic adjacency, shape (N, N)
            - A_sym: Symmetric part of stationary flow, shape (N, N)
        """
        # Use provided q or default to self.q
        current_q = q if q is not None else self.q
        
        # Stationary flow: Ã[u,v] = π[u] * P[u,v]
        A_tilde = torch.diag(pi) @ P
        
        # Symmetric and skew-symmetric decomposition
        A_sym = (A_tilde + A_tilde.T) / 2
        A_skew = (A_tilde - A_tilde.T) / 2
        
        # Phase ratio R = A^skew / (A^sym + ε)
        R = A_skew / (A_sym + self.epsilon)
        
        # Phase map: Θ^(q) = 2πq · tanh(R)
        Theta = 2 * math.pi * current_q * torch.tanh(R)
        
        # Apply perturbation for contrastive learning
        if perturbation > 0.0:
            # Add uniform noise in [-perturbation, perturbation]
            noise = (torch.rand_like(Theta) * 2 - 1) * perturbation
            Theta = Theta + noise
        
        # Phase factor: Ξ = exp(iΘ)
        Xi = torch.complex(torch.cos(Theta), torch.sin(Theta))
        
        # Magnetic adjacency: H^(q) = A^sym ⊙ Ξ
        H_mag = A_sym.to(Xi.dtype) * Xi
        
        return H_mag, A_sym


class MagneticLaplacian(nn.Module):
    """
    Compute normalized magnetic Laplacian.
    
    L_mag = I - D^{-1/2} H^(q) D^{-1/2}
    
    where D is the degree matrix from A^sym.
    """
    
    def __init__(self):
        super(MagneticLaplacian, self).__init__()
    
    def forward(
        self,
        H_mag: torch.Tensor,
        A_sym: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute normalized magnetic Laplacian.
        
        Args:
            H_mag: Magnetic adjacency matrix (complex), shape (N, N)
            A_sym: Symmetric adjacency for degree computation, shape (N, N)
            
        Returns:
            Normalized magnetic Laplacian L_mag (complex), shape (N, N)
        """
        n = H_mag.shape[0]
        device = H_mag.device
        dtype = H_mag.dtype
        
        # Degree from symmetric part: d[u] = sum_v A^sym[u,v]
        d = A_sym.sum(dim=1)
        d = torch.clamp(d, min=1e-10)  # Avoid division by zero
        
        # D^{-1/2}
        d_inv_sqrt = 1.0 / torch.sqrt(d)
        D_inv_sqrt = torch.diag(d_inv_sqrt.to(dtype))
        
        # Normalized magnetic adjacency: D^{-1/2} H^(q) D^{-1/2}
        H_normalized = D_inv_sqrt @ H_mag @ D_inv_sqrt
        
        # L_mag = I - normalized adjacency
        I = torch.eye(n, device=device, dtype=dtype)
        L_mag = I - H_normalized
        
        return L_mag



class MagneticChebnetLayer(nn.Module):
    """
    Magnetic Graph Neural Network Layer using ChebNetII approximation.
    
    Implements spectral convolution using Chebyshev polynomials on the 
    magnetic Laplacian L_mag = I - D^{-1/2} H^(q) D^{-1/2}.
    The normalized operator is L_tilde = L_mag - I = -D^{-1/2} H^(q) D^{-1/2}.
    
    Args:
        in_features: Input feature dimension
        out_feats: Output feature dimension
        K: Order of Chebyshev polynomial (number of hops)
        activation: Activation function (applied to real output)
        residual: Whether to use residual connection
        batchnorm: Whether to apply batch normalization
        complex_output: If True, output complex features; if False, convert to real
    """
    
    def __init__(
        self,
        in_features: int,
        out_feats: int,
        K: int = 2,
        activation=F.relu,
        residual: bool = True,
        batchnorm: bool = True,
        complex_output: bool = False,
        init_coeffs: bool = False
    ):
        super(MagneticChebnetLayer, self).__init__()
        
        self.in_features = in_features
        self.out_feats = out_feats
        self.K = K
        self.activation = activation
        self.residual = residual
        self.complex_output = complex_output
        self.init_coeffs = init_coeffs
        
        # Linear transformation
        self.linear = nn.Linear(in_features, out_feats, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_feats))
        
        # Learnable Chebyshev filter coefficients
        self.temp = nn.Parameter(torch.Tensor(K + 1))
        self.reset_parameters()
        
        if residual:
            self.res_linear = nn.Linear(in_features, out_feats)
        
        if batchnorm:
            self.bn = nn.BatchNorm1d(out_feats)
        else:
            self.bn = None

    def reset_parameters(self):
        """Initialize filter coefficients."""
        self.temp.data.fill_(1.0)
        
        if self.init_coeffs:
            # Initialize with Chebyshev node values
            for j in range(self.K + 1):
                x_j = math.cos((self.K - j + 0.5) * math.pi / (self.K + 1))
                self.temp.data[j] = x_j ** 2

    def forward(
        self,
        H_mag: torch.Tensor,
        A_sym: torch.Tensor,
        node_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through Magnetic ChebNet layer.
        
        Args:
            H_mag: Magnetic adjacency matrix (complex), shape (N, N)
            A_sym: Symmetric adjacency for degree computation, shape (N, N)
            node_features: Node features (real), shape (N, in_features)
            
        Returns:
            Updated node features, shape (N, out_feats)
        """
        device = node_features.device
        
        # Compute degree normalization from A_sym
        d = A_sym.sum(dim=1)
        d = torch.clamp(d, min=1e-10)
        d_inv_sqrt = 1.0 / torch.sqrt(d)
        
        # Apply linear transformation first
        x = self.linear(node_features)  # (N, out_feats)
        
        # Convert to complex for magnetic propagation
        x_complex = x.to(torch.complex64)
        norm = d_inv_sqrt.unsqueeze(1).to(torch.complex64)
        
        # Compute filter coefficients (ChebnetII logic)
        coe_tmp = F.relu(self.temp)
        coe = coe_tmp.clone()
        
        for i in range(self.K + 1):
            coe[i] = coe_tmp[0] * cheby(i, math.cos((self.K + 0.5) * math.pi / (self.K + 1)))
            for j in range(1, self.K + 1):
                x_j = math.cos((self.K - j + 0.5) * math.pi / (self.K + 1))
                coe[i] = coe[i] + coe_tmp[j] * cheby(i, x_j)
            coe[i] = 2 * coe[i] / (self.K + 1)
        
        # Chebyshev recurrence
        # T_0(L_tilde) x = x
        Tx_0 = x_complex
        out = coe[0].to(torch.complex64) / 2 * Tx_0
        
        if self.K >= 1:
            # T_1(L_tilde) x = L_tilde x = -D^{-1/2} H^(q) D^{-1/2} x
            # Propagate: y = D^{-1/2} H^(q) D^{-1/2} x
            h_norm = Tx_0 * norm
            h_prop = H_mag @ h_norm
            h_prop = h_prop * norm
            Tx_1 = -h_prop  # Note the minus sign for L_tilde
            
            out = out + coe[1].to(torch.complex64) * Tx_1
            
            # Higher order
            for k in range(2, self.K + 1):
                # T_k = 2 * L_tilde * T_{k-1} - T_{k-2}
                # L_tilde * T_{k-1} = - D^{-1/2} H^(q) D^{-1/2} T_{k-1}
                h_norm = Tx_1 * norm
                h_prop = H_mag @ h_norm
                h_prop = h_prop * norm
                L_tilde_Tx_1 = -h_prop
                
                Tx_2 = 2 * L_tilde_Tx_1 - Tx_0
                out = out + coe[k].to(torch.complex64) * Tx_2
                Tx_0, Tx_1 = Tx_1, Tx_2
        
        h_out = out

        # Convert to real: take magnitude or concatenate real/imag
        if not self.complex_output:
            # Use magnitude: |h| = sqrt(real^2 + imag^2)
            h_out = torch.abs(h_out)
        
        # Add bias
        h_out = h_out + self.bias
        
        # Activation (on real part)
        if self.activation is not None:
            if torch.is_complex(h_out):
                # Apply activation to magnitude, keep phase
                magnitude = torch.abs(h_out)
                phase = torch.angle(h_out)
                magnitude = self.activation(magnitude)
                h_out = magnitude * torch.exp(1j * phase)
            else:
                h_out = self.activation(h_out)
        
        # Residual connection (on real features)
        if self.residual:
            res = self.activation(self.res_linear(node_features)) if self.activation else self.res_linear(node_features)
            if torch.is_complex(h_out):
                h_out = h_out + res.to(h_out.dtype)
            else:
                h_out = h_out + res
        
        # Batch normalization (requires real input)
        if self.bn is not None:
            if torch.is_complex(h_out):
                h_out = torch.abs(h_out)
            h_out = self.bn(h_out)
        
        return h_out


class MagneticChebNetEncoder(nn.Module):
    """
    Multi-layer Magnetic ChebNet Encoder.
    
    Args:
        in_features: Input feature dimension
        hidden_features: Hidden layer dimension
        molecular_embedding_dim: Second layer output dimension
        out_features: Final output dimension
        q: Magnetic phase scaling factor
        teleport_tau: Teleportation probability
        K: Chebyshev polynomial order
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        molecular_embedding_dim: int,
        out_features: int,
        q: float = 0.1,
        teleport_tau: float = 0.15,
        K: int = 2,
        activation=F.relu
    ):
        super(MagneticChebNetEncoder, self).__init__()
        
        self.chemical_potential = ChemicalPotential()
        self.markov_operator = MarkovOperator(teleport_tau=teleport_tau)
        self.magnetic_adjacency = MagneticAdjacency(q=q)
        
        # Three-layer encoder using MagneticChebnetLayer
        self.conv1 = MagneticChebnetLayer(hidden_features, hidden_features, K=K, activation=activation)
        self.conv2 = MagneticChebnetLayer(hidden_features, molecular_embedding_dim, K=K, activation=activation)
        self.conv3 = MagneticChebnetLayer(molecular_embedding_dim, out_features, K=K, activation=activation)
    
    def forward(
        self,
        batched_graph: dgl.DGLGraph,
        node_features: torch.Tensor,
        electronegativity: torch.Tensor,
        gasteiger_charge: torch.Tensor,
        perturbation: float = 0.0,
        q: Optional[float] = None
    ) -> torch.Tensor:
        """
        Forward pass through magnetic encoder.
        """
        device = node_features.device
        batch_num_nodes = batched_graph.batch_num_nodes().tolist()
        
        # Process each graph in the batch separately
        output_list = []
        node_offset = 0
        
        for num_nodes in batch_num_nodes:
            # Extract subgraph data
            node_slice = slice(node_offset, node_offset + num_nodes)
            h = node_features[node_slice]
            chi = electronegativity[node_slice]
            Q = gasteiger_charge[node_slice]
            
            # Get edges for this subgraph
            src, dst = batched_graph.edges()
            mask = (src >= node_offset) & (src < node_offset + num_nodes)
            sub_src = src[mask] - node_offset
            sub_dst = dst[mask] - node_offset
            
            adj = torch.zeros(num_nodes, num_nodes, device=device)
            if len(sub_src) > 0:
                adj[sub_src, sub_dst] = 1.0
            
            # 1. Compute chemical potential
            phi = self.chemical_potential(chi, Q)
            
            # 2. Build Markov operator and get stationary distribution
            P, pi = self.markov_operator(adj, phi)
            
            # 3. Compute magnetic adjacency
            H_mag, A_sym = self.magnetic_adjacency(P, pi, perturbation=perturbation, q=q)
            
            # 4. Apply magnetic ChebNet layers
            h = self.conv1(H_mag, A_sym, h)
            h = self.conv2(H_mag, A_sym, h)
            h = self.conv3(H_mag, A_sym, h)
            
            output_list.append(h)
            node_offset += num_nodes
        
        # Concatenate all outputs
        output = torch.cat(output_list, dim=0)
        
        return output
