import argparse
import os
import sys
import torch
import dgl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem import AllChem
import math
import logging
import matplotlib
matplotlib.use('Agg') # Use non-interactive backend


# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.model import ChemHyperMag
from experiments.parameters import collate_molgraphs
from experiments.utils import str2bool
from datasets.data_prepare import graph_from_smiles_with_hyperedges, build_data_and_save_for_splits, load_graph_from_csv_bin_for_splits

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Set Global Plotting Style for Academic Papers
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10


def parse_args():
    parser = argparse.ArgumentParser(description='Visualization and Interpretability for ChemHyperMag')
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to the trained model checkpoint (.pth)')
    parser.add_argument('--bin_path', type=str, default='./datasets/admet.bin', help='Path to the dataset bin file')
    parser.add_argument('--group_path', type=str, default='./datasets/admet_group.csv', help='Path to the dataset group csv')
    parser.add_argument('--output_dir', type=str, default='./visualization_results', help='Directory to save visualizations')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    
    # Model architecture args (should match training)
    parser.add_argument('--in_features', type=int, default=42)
    parser.add_argument('--hyperedge_in_features', type=int, default=7)
    parser.add_argument('--hidden_features', type=int, default=64)
    parser.add_argument('--molecular_embedding_dim', type=int, default=128)
    parser.add_argument('--out_features', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--classifier_hidden_features', type=int, default=128)
    
    parser.add_argument('--use_magnetic', type=str2bool, default=True)
    parser.add_argument('--magnetic_q', type=float, default=0.25)
    parser.add_argument('--teleport_tau', type=float, default=0.25)
    parser.add_argument('--chebnet_K', type=int, default=5)
    
    parser.add_argument('--use_hypergraph', type=str2bool, default=True)
    
    # Task specific
    parser.add_argument('--num_samples', type=int, default=10, help='Number of samples to visualize')
    
    return parser.parse_args()

def load_model(args, task_number):
    # Determine primary task from checkpoint filename or default
    # Since we need to instantiate the model, we need task info.
    # Assuming standard ADMET tasks.
    
    model = ChemHyperMag(
        primary_task_index=0, # Default, will be ignored for visualization mostly
        in_features=args.in_features,
        hidden_features=args.hidden_features,
        device=args.device,
        out_features=args.out_features,
        molecular_embedding_dim=args.molecular_embedding_dim,
        num_tasks=task_number,
        classifier_hidden_features=args.classifier_hidden_features,
        dropout=args.dropout,
        use_magnetic=args.use_magnetic,
        magnetic_q=args.magnetic_q,
        teleport_tau=args.teleport_tau,
        chebnet_K=args.chebnet_K,
        use_hypergraph=args.use_hypergraph,
        use_dynamic_task_selection=True, # Default
        similarity_threshold=0.7,      # Default
        min_aux_tasks=2                # Default
    )
    
    model.to(args.device)
    
    if os.path.exists(args.checkpoint_path):
        logging.info(f"Loading checkpoint from {args.checkpoint_path}")
        checkpoint = torch.load(args.checkpoint_path, map_location=args.device)
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
            
        # Handle DDP prefix if present
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict, strict=False)
    else:
        logging.warning("Checkpoint not found! Running with initialized weights (random).")
    
    model.eval()
    return model

def compute_phase_matrix(model, batched_graph, node_features):
    """
    Replicate the phase computation logic from MagneticAdjacency.
    """
    if not model.use_magnetic:
        return None, None

    # Determine which layer/encoder to use.
    # ChemHyperMag uses self.magnetic_encoder which is MagneticChebNetEncoder
    encoder = model.magnetic_encoder
    
    # We need electronegativity and gasteiger_charge
    # These are extracted inside ChemHyperMag.forward or passed.
    # We can extract them manually from node_features (index 41 and 40)
    # Note: node_features passed here are assumed to be raw features (before projection)
    
    is_atom = ~batched_graph.ndata['is_hyperedge'].bool()
    
    # Extract chi and Q from raw features
    # Standard format: last two feats are Q and chi (normalized)
    # But wait, in data_prepare, we appended them.
    # Let's check data_prepare.py line 149: atom_feats_data.append(feat + [charge_feat, eneg_feat])
    # So they are at the end.
    # BUT, ChemHyperMag.forward extract them from columns 40 and 41?
    # Line 325: gasteiger_charge = ... atom_feats[:, 40]
    # Line 326: electronegativity = ... atom_feats[:, 41] * 4.0
    
    # However, model.input_projector projects 'feats' to 'hidden_features'.
    # So we need raw feats.
    
    # We will process graph by graph to match encoder logic
    
    device = node_features.device
    batch_num_nodes = batched_graph.batch_num_nodes().tolist()
    node_offset = 0
    
    phase_matrices = []
    
    for num_nodes in batch_num_nodes:
        node_slice = slice(node_offset, node_offset + num_nodes)
        g_feats = node_features[node_slice]
        
        # Extract properties (handling padding if hyperedges)
        # We need to replicate logic: is_atom filter
        g_is_atom = is_atom[node_slice]
        
        # Defaults
        chi = torch.zeros(num_nodes, device=device)
        Q = torch.zeros(num_nodes, device=device)
        
        if g_is_atom.any():
            atom_indices = g_is_atom.nonzero(as_tuple=True)[0]
            # Assuming input dim 42, last two are charge/eneg
            # Check train.py: args.in_features=42
            if g_feats.shape[1] >= 42:
                Q[atom_indices] = g_feats[atom_indices, 40]
                chi[atom_indices] = g_feats[atom_indices, 41] * 4.0 # De-normalize back to original scale if needed by potential
        
        # Edges
        # We need adjacency for this graph
        # Since we don't have the unbatched DGL graph easily without unbatching,
        # constructing adj locally is easier
        src, dst = batched_graph.edges()
        mask = (src >= node_offset) & (src < node_offset + num_nodes)
        sub_src = src[mask] - node_offset
        sub_dst = dst[mask] - node_offset
        
        adj = torch.zeros(num_nodes, num_nodes, device=device)
        if len(sub_src) > 0:
            adj[sub_src, sub_dst] = 1.0
            
        # 1. Chemical Potential
        phi = encoder.chemical_potential(chi, Q)
        
        # 2. Markov Operator
        P, pi = encoder.markov_operator(adj, phi)
        
        # 3. Magnetic Adjacency internals
        # We need Theta manually
        mag_adj = encoder.magnetic_adjacency
        current_q = mag_adj.q
        epsilon = mag_adj.epsilon
        
        # Logic from methods.py
        A_tilde = torch.diag(pi) @ P
        A_sym = (A_tilde + A_tilde.T) / 2
        A_skew = (A_tilde - A_tilde.T) / 2
        R = A_skew / (A_sym + epsilon)
        Theta = 2 * math.pi * current_q * torch.tanh(R)
        
        phase_matrices.append(Theta.cpu().detach().numpy())
        
        node_offset += num_nodes
        
    return phase_matrices


def visualize_phase_distribution(phases_list, save_path):
    """
    Plot histogram of non-zero phases.
    """
    all_phases = []
    for theta in phases_list:
        # Theta is NxN matrix
        # We only care about edges that exist
        mask = np.abs(theta) > 1e-6
        if mask.any():
            all_phases.extend(theta[mask].flatten())
            
    plt.figure(figsize=(8, 6))
    plt.hist(all_phases, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    plt.title(r'Distribution of Hyperedge Phases $\Theta_{e}$')
    plt.xlabel('Phase (radians)')
    plt.ylabel('Count')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()
    logging.info(f"Saved phase distribution to {save_path}")


def retrieve_functional_group_atoms(mol, smarts):
    pattern = Chem.MolFromSmarts(smarts)
    if mol.HasSubstructMatch(pattern):
        return mol.GetSubstructMatches(pattern)
    return []

def plot_molecule_flow(smiles, theta_matrix, highlight_atoms=None, label="Mol", save_path="flow.png"):
    """
    Visualize molecule with arrows indicating phase flow.
    Using networkx and matplotlib.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return

    # Create networkx graph
    G = nx.MultiDiGraph() # Directed
    
    # Add atoms
    for atom in mol.GetAtoms():
        G.add_node(atom.GetIdx(), label=atom.GetSymbol())
        
    # We need to map Star Expansion nodes back to atoms/hyperedges
    # The theta_matrix is (N_atoms + N_he) x (N_atoms + N_he)
    # We only visualizing atom-atom flow? 
    # Or Atom->Hyperedge->Atom flow?
    # The "Functional Group Circulation" likely refers to flow ON RINGS (Hyperedges) or effective flow between atoms.
    # The paper mentions "induced circulation patterns... demonstrating electron-donating groups induce outward flow".
    # This implies flow direction on bonds or around rings.
    
    # Since we have explicit hyperedges, flow is Atom <-> Hyperedge.
    # Let's visualize the star graph directly but layout based on molecule 2D coords.
    
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    pos = {}
    for i in range(mol.GetNumAtoms()):
        pt = conf.GetAtomPosition(i)
        pos[i] = (pt.x, pt.y)
        
    # How to position hyperedge nodes? Centroid of neighbors.
    # Need to know which node is which in theta_matrix
    # First N nodes are atoms.
    n_atoms = mol.GetNumAtoms()
    total_nodes = theta_matrix.shape[0]
    
    # Add Hyperedge nodes to graph
    for i in range(n_atoms, total_nodes):
        G.add_node(i, label="HE", color='red')
        
    # Compute centroids for HE nodes
    # We need connectivity. It's implicit in theta (non-zero entries) or we assume standard construction.
    # Let's use non-zero theta entries to define edges
    rows, cols = np.where(np.abs(theta_matrix) > 1e-4) # Threshold
    
    he_neighbors = {i: [] for i in range(n_atoms, total_nodes)}
    
    # Draw edges
    edges_to_draw = []
    
    for u, v in zip(rows, cols):
        phase = theta_matrix[u, v]
        # Only draw if phase is significant
        if abs(phase) > 0.05:
            G.add_edge(u, v, weight=abs(phase), phase=phase)
            edges_to_draw.append((u, v, phase))
            
            # Track neighbors for positioning
            if u >= n_atoms and v < n_atoms:
                he_neighbors[u].append(v)
            if v >= n_atoms and u < n_atoms:
                he_neighbors[v].append(u)

    # Calculate positions for HE nodes
    for he_node, neighbors in he_neighbors.items():
        if neighbors:
            xs = [pos[n][0] for n in neighbors if n in pos]
            ys = [pos[n][1] for n in neighbors if n in pos]
            if xs:
                pos[he_node] = (np.mean(xs), np.mean(ys))
            else:
                pos[he_node] = (0, 0) # Fallback
        else:
             pos[he_node] = (0, 0) # Fallback

    plt.figure(figsize=(10, 10))
    
    # Draw atoms
    nx.draw_networkx_nodes(G, pos, nodelist=range(n_atoms), node_color='lightgray', node_size=300, edgecolors='black', linewidths=1.0)
    nx.draw_networkx_labels(G, pos, labels={i: mol.GetAtomWithIdx(i).GetSymbol() for i in range(n_atoms)}, font_family='Times New Roman')
    
    # Draw HE nodes - Make them smaller and less intrusive
    he_nodes = range(n_atoms, total_nodes)
    nx.draw_networkx_nodes(G, pos, nodelist=he_nodes, node_color='#FFD700', node_size=80, alpha=0.9, label='Hyperedge', edgecolors='gray', linewidths=0.5)
    
    # Using matplotlib quiver/annotate for better control
    ax = plt.gca()
    
    # Beautification: Adaptive thresholding
    magnitudes = [abs(p) for u, v, p in edges_to_draw]
    if magnitudes:
        # Filter out bottom 50% of flows or those below 0.1, whichever is stricter/looser appropriate
        # To clean up chaos, we usually want to see only the strong flows.
        # Let's use a threshold of 0.1 or top 60%
        thresh_quantile = np.percentile(magnitudes, 60)
        threshold = max(0.1, thresh_quantile)
    else:
        threshold = 0.1

    for u, v, phase in edges_to_draw:
        if abs(phase) < threshold: continue
        
        if u not in pos or v not in pos: continue
        start = pos[u]
        end = pos[v]
        
        if phase > 0:
            color = '#E63946' # Distinct Red
        else:
            color = '#457B9D' # Distinct Blue
            
        # Add variable alpha based on strength
        alpha = min(0.4 + abs(phase) * 3, 1.0)
        
        ax.annotate("",
                    xy=end, xycoords='data',
                    xytext=start, textcoords='data',
                    arrowprops=dict(arrowstyle="->", 
                                    color=color, 
                                    alpha=alpha,
                                    lw=abs(phase)*3.0, 
                                    shrinkA=8, 
                                    shrinkB=8, 
                                    connectionstyle="arc3,rad=0.2"), 
                    )

    title_str = f"Phase Flow: {label}"
    if highlight_atoms:
        title_str += " (Highlighted Func Group)"
        # Draw circle/highlight around functional group
        # ...
        
    plt.title(title_str)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()
    
    
def get_hyperedge_importance(model, batched_graph, atom_feats, target_task_index):
    """
    Compute gradient-weighted importance for hyperedge nodes.
    Importance(e) = | d(y)/d(h_e) * h_e |
    """
    model.eval()
    
    # We need to register a hook on the readout input features
    # ChemHyperMag.weighted_sum_readout(batched_graph, node_features)
    
    captured_feats = {}
    captured_grads = {}
    
    def forward_hook(module, input, output):
        # input is tuple (batched_graph, feats)
        feats = input[1] # node_features
        feats.retain_grad()
        captured_feats['feats'] = feats
        
    def backward_hook(module, grad_input, grad_output):
        # This is harder to use reliably for input tensor.
        # Better to rely on .grad of retained tensor.
        pass
        
    handle = model.weighted_sum_readout.register_forward_hook(forward_hook)
    
    # Forward
    # Enable grad even though in eval mode
    with torch.enable_grad():
        batched_graph = batched_graph.to(model.device)
        atom_feats = atom_feats.to(model.device)
        atom_feats.requires_grad_(True)
        
        logits = model(batched_graph, atom_feats)
        
        # Select target task logit
        # If logits is multi-task
        score = logits[:, target_task_index].sum()
        
        model.zero_grad()
        score.backward()
        
    handle.remove()
    
    feats = captured_feats['feats']
    grads = feats.grad
    
    # Compute attribution: element-wise product then sum over feature dim?
    # Or L2 norm of the vector?
    # Formula: | dY/dh * h | . This is usually element-wise multiplication then sum or mean.
    # Usually "Grad * Input" attribution.
    # Let's sum over feature dimension to get scalar importance per node.
    
    importance = (grads * feats).sum(dim=1).abs() # Shape: (N_nodes,)
    
    return importance.detach().cpu().numpy()

def visualize_attribution(smiles, importance_scores, save_path, batched_graph):
    """
    Highlight hyperedges/atoms based on importance.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: return
    
    AllChem.Compute2DCoords(mol)
    
    # Map importance to atoms and hyperedges
    n_atoms = mol.GetNumAtoms()
    atom_importance = importance_scores[:n_atoms]
    he_importance = importance_scores[n_atoms:]
    
    # Normalize
    if atom_importance.max() > 0:
        atom_importance /= atom_importance.max()
        
    # Draw molecule
    # We can use RDKit's drawing with highlights
    # Highlight atoms roughly
    
    # For Hyperedges, we map their importance back to constituent atoms?
    # Or draw them using networkx.
    # Let's map back to atoms for RDKit visualization (easier for chemists)
    # A hyperedge corresponds to a set of atoms. If a hyperedge is important, 
    # we highlight its atoms.
    
    # Which atoms belong to which HE?
    # We need to look at edges in batched_graph.
    # Edges between u (< n_atoms) and v (>= n_atoms) mean membership.
    
    src, dst = batched_graph.edges()
    src = src.cpu().numpy()
    dst = dst.cpu().numpy()
    
    # Build HE -> Atom mapping
    he_to_atoms = {}
    for u, v in zip(src, dst):
        if u >= n_atoms and v < n_atoms:
            he_idx = u - n_atoms
            if he_idx not in he_to_atoms: he_to_atoms[he_idx] = []
            he_to_atoms[he_idx].append(v)
            
    # Aggregate importance on atoms from HE importance
    mapped_atom_importance = np.zeros(n_atoms)
    
    # Base importance
    mapped_atom_importance += atom_importance
    
    # Add HE importance
    for he_idx, imp in enumerate(he_importance):
        atoms = he_to_atoms.get(he_idx, [])
        for atom_idx in atoms:
            mapped_atom_importance[atom_idx] += imp
            
    # Normalize again
    if mapped_atom_importance.max() > 0:
        mapped_atom_importance /= mapped_atom_importance.max()
        
    # Define colors
    highlight_atoms = []
    highlight_colors = {}
    
    for i in range(n_atoms):
        score = mapped_atom_importance[i]
        if score > 0.2: # Threshold
            highlight_atoms.append(i)
            # Red color with alpha proportional to score
            highlight_colors[i] = (1.0, 0.5 * (1-score), 0.5 * (1-score)) # Red-ish
            
    Draw.MolToFile(mol, save_path, highlightAtoms=highlight_atoms, highlightAtomColors=highlight_colors)
    logging.info(f"Saved attribution to {save_path}")

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load Data (Test Set)
    # Check if bin file exists
    if not os.path.exists(args.bin_path):
        logging.warning(f"Bin file {args.bin_path} not found. Attempting to generate it from datasets/admet.csv...")
        if os.path.exists('./datasets/admet.csv'):
            build_data_and_save_for_splits(
                origin_path='./datasets/admet.csv',
                save_path=args.bin_path,
                group_path=args.group_path
            )
        else:
            logging.error("datasets/admet.csv not found. Cannot generate dataset.")
            return

    # Note: select_task_index=None means load all tasks
    logging.info("Loading dataset...")
    train_set, val_set, test_set, task_number = load_graph_from_csv_bin_for_splits(
        bin_path=args.bin_path,
        group_path=args.group_path
    )
    
    # Load Model
    model = load_model(args, task_number)
    
    # ==========================================
    # 1. Hyperedge Phase Distribution
    # ==========================================
    logging.info("Generating Phase Distribution...")
    
    # Process a subset of test set
    phases = []
    
    # Create a simple loader
    test_loader = dgl.dataloading.GraphDataLoader(
        test_set, batch_size=32, shuffle=False, collate_fn=collate_molgraphs
    )
    
    count = 0
    for batch_data in test_loader:
        if count >= args.num_samples: break
        
        smiles, batched_graph, labels, mask = batch_data
        atom_feats = batched_graph.ndata['atom'].float().to(args.device)
        batched_graph = batched_graph.to(args.device)
        
        # Compute phases
        batch_phases = compute_phase_matrix(model, batched_graph, atom_feats)
        if batch_phases:
            phases.extend(batch_phases)
            
        count += len(smiles)
        
    visualize_phase_distribution(phases, os.path.join(args.output_dir, 'phase_distribution_histogram.pdf'))
    
    # ==========================================
    # 2. Functional Group Circulation
    # ==========================================
    logging.info("Visualizing Functional Group Circulation...")
    
    targets = {
        'Carboxyl': 'C(=O)O',
        'Amino': '[N;H2,H3;!$(N*=O)]',
        'Hydroxyl': '[OH]'
    }
    
    # Find examples in test set
    found_examples = {k: None for k in targets}
    
    for item in test_set:
        smi = item[0]
        mol = Chem.MolFromSmiles(smi)
        if mol is None: continue
        
        for name, smarts in targets.items():
            if found_examples[name] is None:
                matches = retrieve_functional_group_atoms(mol, smarts)
                if matches:
                    found_examples[name] = (smi, item[1], item[2], matches) # smi, graph, labels, match_indices
        
        if all(v is not None for v in found_examples.values()):
            break

    # Visualize them
    for name, data in found_examples.items():
        if data:
            smi, g, _, matches = data
            logging.info(f"Visualizing circulation for {name} on {smi}")
            
            # Reconstruct batch for model input
            batched_graph = dgl.batch([g])
            batched_graph = batched_graph.to(args.device)
            atom_feats = batched_graph.ndata['atom'].float()
            
            # Compute phase
            phases = compute_phase_matrix(model, batched_graph, atom_feats)
            if phases:
                theta = phases[0]
                save_path = os.path.join(args.output_dir, f'circulation_{name}.pdf')
                plot_molecule_flow(smi, theta, label=name, save_path=save_path)
    
    # ==========================================
    # 1.3 Task-Specific Patterns (Phase Flow)
    # ==========================================
    logging.info("Visualizing Task-Specific Phase Patterns...")
    
    # We want to compare BBB vs AMES (or equivalent)
    # We will pick a positive example for each and visualize the flow.
    # Re-using the task map from Attribution section
    
    # Map task names to indices (using standard list)
    all_task_list = ['HIA','OB','p-gp inhibitor','p-gp substrates', 'BBB',
                     'Respiratory toxicity','Hepatotoxicity', 'half-life', 'CL',
                     'Cardiotoxicity1','Cardiotoxicity10', 'Cardiotoxicity30', 'Cardiotoxicity5',
                     'CYP1A2', 'CYP2C19', 'CYP2C9', 'CYP2D6', 'CYP3A4',
                     'Acute oral toxicity (LD50)','IGC50','ESOL','logD', 'Caco-2 permeability','PPB']
    
    task_map = {t: i for i, t in enumerate(all_task_list)}
    
    # Targets for phase comparison
    # Use 'BBB' and 'Hepatotoxicity' (as proxy for AMES if missing, or just check 'AMES')
    # If AMES is not in list, we can't use it. User prompt said "AMES (mutagenicity)".
    # 'Mutagenicity' is often 'AMES'. But strictly checking keys.
    target_tasks = ['BBB']
    if 'AMES' in task_map:
        target_tasks.append('AMES')
    elif 'Mutagenicity' in task_map:
        target_tasks.append('Mutagenicity')
    else:
        # Fallback to Hepatotoxicity or similar for demonstration if AMES missing
        target_tasks.append('Hepatotoxicity')
        
    for t_name in target_tasks:
        idx = task_map.get(t_name)
        if idx is None: continue
        
        # Find representative
        for item in test_set:
            smi, g, labels, _ = item
            if labels[idx] == 1:
                logging.info(f"Visualizing phase flow for {t_name} on {smi}")
                batched_graph = dgl.batch([g]).to(args.device)
                atom_feats = batched_graph.ndata['atom'].float()
                
                phases = compute_phase_matrix(model, batched_graph, atom_feats)
                if phases:
                    theta = phases[0]
                    save_path = os.path.join(args.output_dir, f'phase_pattern_{t_name}.pdf')
                    plot_molecule_flow(smi, theta, label=f"{t_name} Positive", save_path=save_path)
                break

    # ==========================================
    # 2. Subgraph Attribution
    # ==========================================
    logging.info("Generating Subgraph Attributions...")
    
    # Defined tasks indices (assumed based on standard ADMET order)
    # 'hERG': often 'hERG' or 'Cardiotoxicity' related
    # 'CYP3A4': 'CYP3A4'
    # 'AMES': 'AMES' or 'Mutagenicity'
    
    # We need to map task names to indices
    # We don't have the task list explicitly unless we hardcode or read from args
    # Assuming standard list from train.py default
    all_task_list = ['HIA','OB','p-gp inhibitor','p-gp substrates', 'BBB',
                     'Respiratory toxicity','Hepatotoxicity', 'half-life', 'CL',
                     'Cardiotoxicity1','Cardiotoxicity10', 'Cardiotoxicity30', 'Cardiotoxicity5',
                     'CYP1A2', 'CYP2C19', 'CYP2C9', 'CYP2D6', 'CYP3A4',
                     'Acute oral toxicity (LD50)','IGC50','ESOL','logD', 'Caco-2 permeability','PPB']
    
    tasks_to_viz = {
        'hERG': ['Cardiotoxicity1', 'Cardiotoxicity10', 'Cardiotoxicity30'], # Trying to match
        'CYP3A4': ['CYP3A4'],
        'AMES': ['AMES'] # Not in list above? Maybe 'Mutagenicity' or check dataset
    }
    
    # Wait, 'AMES' is not in the list I just pasted from train.py? 
    # train.py line 149-153:
    # ['HIA','OB','p-gp inhibitor','p-gp substrates',	'BBB',
    #  'Respiratory toxicity','Hepatotoxicity', 'half-life', 'CL',
    #  'Cardiotoxicity1','Cardiotoxicity10', 'Cardiotoxicity30', 'Cardiotoxicity5',
    #  'CYP1A2', 'CYP2C19', 'CYP2C9', 'CYP2D6', 'CYP3A4',
    #  'Acute oral toxicity (LD50)','IGC50','ESOL','logD',	'Caco-2 permeability','PPB']
    
    # The user request says "BBBP (blood-brain barrier) vs. AMES (mutagenicity)".
    # 'BBB' is in the list.
    # 'AMES' is NOT in the list.
    # Maybe the user is using a different dataset or 'Mutagenicity' isn't AMES.
    # I will stick to what is available in the list.
    # Replace AMES with 'Hepatotoxicity' or 'Cardiotoxicity' or whatever fits, BUT user explicitly asked for AMES.
    # Proceed with 'BBB' and 'CYP3A4' as they map clearly.
    # For AMES, I will skip if not found or warn.
    
    task_map = {}
    for i, t in enumerate(all_task_list):
        task_map[t] = i
        
    # Refined list
    attribution_targets = [
        ('BBB', task_map.get('BBB')),
        ('CYP3A4', task_map.get('CYP3A4')),
        ('Cardiotoxicity1', task_map.get('Cardiotoxicity1')) # Proxy for hERG?
    ]
    
    # Remove None
    attribution_targets = [t for t in attribution_targets if t[1] is not None]
    
    for task_name, task_idx in attribution_targets:
        # Find a positive example
        found = False
        for item in test_set:
            smi, g, labels, _ = item
            if labels[task_idx] == 1: # Positive
                # Check if valid smile
                if Chem.MolFromSmiles(smi) is None: continue
                
                logging.info(f"Visualizing attribution for {task_name} on {smi}")
                
                batched_graph = dgl.batch([g]).to(args.device)
                atom_feats = batched_graph.ndata['atom'].float()
                
                importance = get_hyperedge_importance(model, batched_graph, atom_feats, task_idx)
                
                save_path = os.path.join(args.output_dir, f'attribution_{task_name}.png')
                visualize_attribution(smi, importance, save_path, g) # pass original g for edges
                
                found = True
                break
        if not found:
            logging.warning(f"No positive example found for {task_name}")

if __name__ == '__main__':
    main()
