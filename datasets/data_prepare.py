from dgl import DGLGraph
import pandas as pd
from rdkit.Chem import MolFromSmiles
import numpy as np
from rdkit import Chem
from collections import defaultdict
from dgl.data.graph_serialize import save_graphs, load_graphs, load_labels
import torch
from torch import tensor
import dgl
import time

from .hyperedge_constructor import HyperedgeConstructor


def encode_hyperedge_type(he_type):
    """
    Encode hyperedge type as one-hot vector

    Args:
        he_type: Hyperedge type ('ring', 'brics', 'scaffold', 'bond')

    Returns:
        4-dimensional one-hot vector
    """
    type_map = {'ring': 0, 'brics': 1, 'scaffold': 2, 'bond': 3}
    encoding = [0.0] * 4
    if he_type in type_map:
        encoding[type_map[he_type]] = 1.0
    return encoding


def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception("input {0} not in allowable set{1}:".format(
            x, allowable_set))
    return [x == s for s in allowable_set]

def one_of_k_encoding_unk(x, allowable_set):
    """Maps inputs not in the allowable set to the last element."""
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set]

def atom_feats(atom, explicit_H=False, use_chirality=True):
    results = one_of_k_encoding_unk(
        atom.GetSymbol(),
        ['B','C','N','O','F','Si','P','S','Cl','As','Se','Br','Te','I','At','other']) + one_of_k_encoding(atom.GetDegree(),
                               [0, 1, 2, 3, 4, 5, 6]) + \
              [atom.GetFormalCharge(), atom.GetNumRadicalElectrons()] + \
              one_of_k_encoding_unk(atom.GetHybridization(), [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
                  Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
                  Chem.rdchem.HybridizationType.SP3D2, 'other']) + [atom.GetIsAromatic()]
    if not explicit_H:
        results = results + one_of_k_encoding_unk(atom.GetTotalNumHs(),[0, 1, 2, 3, 4])
    if use_chirality:
        try:
            results = results + one_of_k_encoding_unk(
                atom.GetProp('_CIPCode'),
                ['R', 'S']) + [atom.HasProp('_ChiralityPossible')]
        except:
            results = results + [False, False] + [atom.HasProp('_ChiralityPossible')]
    return np.array(results)


def graph_from_smiles(smiles):
    g = DGLGraph()

    # Add nodes
    mol = MolFromSmiles(smiles)
    num_atoms = mol.GetNumAtoms()
    g.add_nodes(num_atoms)
    atoms_feature_all = []
    for atom_index, atom in enumerate(mol.GetAtoms()):
        atom_feature = atom_feats(atom).tolist()
        atoms_feature_all.append(atom_feature)
    g.ndata["atom"] = torch.tensor(atoms_feature_all)
    g.ndata["is_hyperedge"] = torch.zeros(num_atoms, dtype=torch.bool)

    # Add edges
    src_list = []
    dst_list = []
    num_bonds = mol.GetNumBonds()
    for i in range(num_bonds):
        bond = mol.GetBondWithIdx(i)
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        src_list.extend([u, v])
        dst_list.extend([v, u])
    g.add_edges(src_list, dst_list)
    return g


def graph_from_smiles_with_hyperedges(smiles):
    return_timing = False
    result = _graph_from_smiles_with_hyperedges_impl(smiles, return_timing=return_timing)
    if result is None:
        return None
    g_star, hyperedge_data, _ = result
    return g_star, hyperedge_data


def graph_from_smiles_with_hyperedges_profiled(smiles):
    result = _graph_from_smiles_with_hyperedges_impl(smiles, return_timing=True)
    if result is None:
        return None
    return result


def _merge_timing_dict(total_timing, new_timing):
    for key, value in new_timing.items():
        total_timing[key] += float(value)


def _plain_timing_dict(timing):
    return {key: float(value) for key, value in timing.items()}


def _graph_from_smiles_with_hyperedges_impl(smiles, return_timing=False):
    """
    Create DGL graph with hyperedge information from functional groups.
    
    This integrates the HyperedgeConstructor to extract:
    - Ring hyperedges (SSSR rings)
    - BRICS fragment hyperedges
    - Bemis-Murcko scaffold hyperedges
    - Bond fallback hyperedges
    - Chemical potentials (electronegativity χ, Gasteiger charges Q)
    
    Args:
        smiles: SMILES string
        
    Returns:
        Tuple of (DGLGraph, hyperedge_data_dict)
    """
    timing = defaultdict(float)

    # Create Star Expansion graph (Atoms + Hyperedge Nodes)
    stage_start = time.perf_counter()
    mol = MolFromSmiles(smiles)
    timing['rdkit_parse_seconds'] += time.perf_counter() - stage_start
    if mol is None:
        return None
    
    num_atoms = mol.GetNumAtoms()
    if num_atoms == 0:
        return None
        
    # Extract atom feats
    stage_start = time.perf_counter()
    atoms_feature_all = []
    for atom in mol.GetAtoms():
        atoms_feature_all.append(atom_feats(atom).tolist())
    timing['atom_feature_extract_seconds'] += time.perf_counter() - stage_start
    
    # Get hyperedge data from constructor
    hyperedge_constructor = HyperedgeConstructor()
    if return_timing:
        hyperedge_data, constructor_timing = hyperedge_constructor.process_molecule_with_timing(smiles)
        _merge_timing_dict(timing, constructor_timing)
    else:
        hyperedge_data = hyperedge_constructor.process_molecule(smiles)
    
    # Star Expansion: Construct a Homogeneous Graph
    # Nodes: Atoms (0 to N-1) followed by Hyperedges (N to N+M-1)
    # Edges: Atom-Atom (bonds) + Atom-Hyperedge (membership)
    
    num_atoms = hyperedge_data['num_atoms']
    num_hyperedges = hyperedge_data['num_hyperedges']
    total_nodes = num_atoms + num_hyperedges
    
    stage_start = time.perf_counter()
    g_star = dgl.graph([])
    g_star.add_nodes(total_nodes)
    
    # 1. feats
    # Atom feats: [N, 40] -> [N, 42]
    # Augment with Gasteiger charge and Electronegativity
    atom_feats_data = []
    gasteiger_charges = hyperedge_data['gasteiger_charges']
    electronegativities = hyperedge_data['electronegativities']
    
    for i, feat in enumerate(atoms_feature_all):
        # Normalize/Scale these new feats to be roughly within range
        # Charge: usually -1 to 1. Eneg: 0.7 to 4.0 -> divide by 4.0
        charge_feat = gasteiger_charges[i]
        eneg_feat = electronegativities[i] / 4.0
        atom_feats_data.append(feat + [charge_feat, eneg_feat])
        
    atom_feat_tensor = torch.tensor(atom_feats_data).float()
    atom_dim = atom_feat_tensor.shape[1]  # Should be 40 + 2 = 42

    # Hyperedge feats: [M, 7] -> padded to [M, 42]
    # base type (4) + mean_charge (1) + mean_eneg (1) + size (1)
    he_feats_data = []
    
    for i, he_type in enumerate(hyperedge_data['hyperedge_types']):
        type_encoding = encode_hyperedge_type(he_type)
        
        # Calculate aggregate properties
        atoms_in_he = hyperedge_data['hyperedges'][i] # list of atom indices
        if len(atoms_in_he) > 0:
            charges = gasteiger_charges[atoms_in_he]
            enegs = electronegativities[atoms_in_he]
            mean_charge = np.mean(charges)
            mean_eneg = np.mean(enegs) / 4.0 
            size_feat = len(atoms_in_he) / 10.0 # Normalize size
        else:
            mean_charge = 0.0
            mean_eneg = 0.0
            size_feat = 0.0
            
        he_feat = type_encoding + [mean_charge, mean_eneg, size_feat]
        
        # Pad to match atom feature dimensions
        padding = [0.0] * (atom_dim - len(he_feat))
        he_feats_data.append(he_feat + padding)

    he_feats = torch.tensor(he_feats_data).float()

    # Combined feats
    all_feats = torch.cat([atom_feat_tensor, he_feats], dim=0)
    g_star.ndata['atom'] = all_feats
    
    # 2. Masks
    # is_hyperedge: 0 for atoms, 1 for hyperedges
    is_he_mask = torch.zeros(total_nodes, dtype=torch.bool)
    is_he_mask[num_atoms:] = True
    g_star.ndata['is_hyperedge'] = is_he_mask
    
    # 3. Edges
    # Atom-Atom (Bonds)
    bond_src = []
    bond_dst = []
    for u, v in hyperedge_data['bond_edges']:
        bond_src.extend([u, v])
        bond_dst.extend([v, u])
        
    # Atom-Hyperedge (Star connections)
    star_src = []
    star_dst = []
    for he_idx, he_atoms in enumerate(hyperedge_data['hyperedges']):
        global_he_idx = num_atoms + he_idx
        for atom_idx in he_atoms:
            # Bidirectional: Atom <-> Hyperedge
            star_src.extend([atom_idx, global_he_idx])
            star_dst.extend([global_he_idx, atom_idx])
            
    all_src = bond_src + star_src
    all_dst = bond_dst + star_dst
    
    g_star.add_edges(all_src, all_dst)
    
    # Add self-loops to ensure connectivity for isolated nodes (if any) and for spectral conv stability
    g_star = dgl.add_self_loop(g_star)
    timing['incidence_graph_seconds'] += time.perf_counter() - stage_start
    timing['phase_laplacian_cache_seconds'] += 0.0

    return g_star, hyperedge_data, _plain_timing_dict(timing)


def build_dataset(dataset_smiles, label_name, smiles_name, descriptor_seq, is_descriptor=True):
    dataset_gnn = []
    labels = dataset_smiles[label_name]
    smiles_list = dataset_smiles[smiles_name]
    for i, smiles in enumerate(smiles_list):
        if np.isnan(labels[i]):
            continue
        try:
            g = graph_from_smiles(smiles)
            if is_descriptor:
                molecule = [smiles, g, [labels[i]], dataset_smiles.loc[i][descriptor_seq], build_mask(labels)]
            else:
                molecule = [smiles, g, [labels[i]], build_mask(labels)]
            dataset_gnn.append(molecule)
        except Exception:
            print(f'{smiles} transformation failed!')
    return dataset_gnn


def build_mask(labels_list, mask_value=100):
    mask = []
    for i in labels_list:
        if i == mask_value:
            mask.append(0)
        else:
            mask.append(1)
    return mask


def build_multitask_dataset(dataset_smiles, labels_list, smiles_name):
    gnn_dataset = []
    failed_molecules = []
    labels = dataset_smiles[labels_list]
    split_index = dataset_smiles['group']
    smiles_list = dataset_smiles[smiles_name]
    num_molecules = len(smiles_list)
    for i, smiles in enumerate(smiles_list):
        try:
            g = graph_from_smiles(smiles)
            mask = build_mask(labels.loc[i], mask_value=123456)
            molecule = [smiles, g, labels.loc[i], mask, split_index.loc[i]]
            gnn_dataset.append(molecule)
            print(f'{i + 1}/{num_molecules} molecule is transformed!')
        except Exception:
            print(f'{smiles} transformation failed!')
            num_molecules -= 1
            failed_molecules.append(smiles)
    print(f'{failed_molecules}({len(failed_molecules)}) transformation failed!')
    return gnn_dataset


def build_multitask_dataset_with_hyperedges(dataset_smiles, labels_list, smiles_name, return_timing=False):
    """
    Build dataset with hyperedge information for functional-group hypergraphs.
    
    This enhanced version includes:
    - All hyperedge types (rings, BRICS, scaffolds, bonds)
    - Chemical potentials (electronegativity, Gasteiger charges)
    - Distance matrix for topological information
    
    Returns:
        List of [smiles, graph, labels, mask, split_index, hyperedge_data] tuples
    """
    gnn_dataset = []
    failed_molecules = []
    total_timing = defaultdict(float)
    labels = dataset_smiles[labels_list]
    split_index = dataset_smiles['group']
    smiles_list = dataset_smiles[smiles_name]
    num_molecules = len(smiles_list)
    
    for i, smiles in enumerate(smiles_list):
        try:
            if return_timing:
                result = graph_from_smiles_with_hyperedges_profiled(smiles)
            else:
                result = graph_from_smiles_with_hyperedges(smiles)
            if result is None:
                raise ValueError(f"Failed to parse SMILES: {smiles}")
            
            if return_timing:
                g, hyperedge_data, timing = result
                _merge_timing_dict(total_timing, timing)
            else:
                g, hyperedge_data = result
            mask = build_mask(labels.loc[i], mask_value=123456)
            
            # Extended molecule tuple with hyperedge data
            molecule = [smiles, g, labels.loc[i], mask, split_index.loc[i], hyperedge_data]
            gnn_dataset.append(molecule)
            print(f'{i + 1}/{num_molecules} molecule is transformed (with hyperedges)!')
        except Exception as e:
            print(f'{smiles} transformation failed! Error: {e}')
            num_molecules -= 1
            failed_molecules.append(smiles)
    
    print(f'{failed_molecules}({len(failed_molecules)}) transformation failed!')
    if return_timing:
        return gnn_dataset, _plain_timing_dict(total_timing)
    return gnn_dataset


def build_data_and_save_for_splits(
        origin_path='example.csv',
        save_path='example.bin',
        group_path='example_group.csv',
        task_list_selected=None,
        return_timing=False,
):
    """
    origin_path: str
        origin csv data set path, including molecule name, smiles, task
    save_path: str
        graph output path
    group_path: str
        group output path
    task_list_selected: list
        a list of selected task
    """
    data_origin = pd.read_csv(origin_path)
    smiles_name = 'smiles'
    data_origin = data_origin.fillna(123456)
    labels_list = [x for x in data_origin.columns if x not in ['smiles', 'group']]
    if task_list_selected is not None:
        labels_list = task_list_selected
    total_timing = defaultdict(float)
    overall_start = time.perf_counter()
    if return_timing:
        data_set_gnn, build_timing = build_multitask_dataset_with_hyperedges(
            dataset_smiles=data_origin,
            labels_list=labels_list,
            smiles_name=smiles_name,
            return_timing=True,
        )
        _merge_timing_dict(total_timing, build_timing)
    else:
        data_set_gnn = build_multitask_dataset_with_hyperedges(
            dataset_smiles=data_origin,
            labels_list=labels_list,
            smiles_name=smiles_name,
            return_timing=False,
        )

    smiles, graphs, labels, mask, split_index, hyperedge_data = map(list, zip(*data_set_gnn))
    graph_labels = {'labels': torch.tensor(labels),
                    'mask': torch.tensor(mask)
                    }
    split_index_pd = pd.DataFrame(columns=['smiles', 'group'])
    split_index_pd.smiles = smiles
    split_index_pd.group = split_index
    save_start = time.perf_counter()
    split_index_pd.to_csv(group_path, index=None, columns=None)
    total_timing['cache_save_seconds'] += time.perf_counter() - save_start
    print('Molecules graph is saved!')
    save_start = time.perf_counter()
    save_graphs(save_path, graphs, graph_labels)
    total_timing['cache_save_seconds'] += time.perf_counter() - save_start
    total_timing['total_preprocess_seconds'] += time.perf_counter() - overall_start
    if return_timing:
        return _plain_timing_dict(total_timing)


def build_2d_data_and_save_for_splits(
        origin_path='example.csv',
        save_path='example.bin',
        group_path='example_group.csv',
        task_list_selected=None,
):
    """
    Build and save baseline 2D molecular graphs without hyperedges.

    origin_path: str
        origin csv data set path, including molecule name, smiles, task
    save_path: str
        graph output path
    group_path: str
        group output path
    task_list_selected: list
        a list of selected task
    """
    data_origin = pd.read_csv(origin_path)
    smiles_name = 'smiles'
    data_origin = data_origin.fillna(123456)
    labels_list = [x for x in data_origin.columns if x not in ['smiles', 'group']]
    if task_list_selected is not None:
        labels_list = task_list_selected
    data_set_gnn = build_multitask_dataset(dataset_smiles=data_origin, labels_list=labels_list,
                                           smiles_name=smiles_name)

    smiles, graphs, labels, mask, split_index = map(list, zip(*data_set_gnn))
    graph_labels = {'labels': torch.tensor(labels),
                    'mask': torch.tensor(mask)
                    }
    split_index_pd = pd.DataFrame(columns=['smiles', 'group'])
    split_index_pd.smiles = smiles
    split_index_pd.group = split_index
    split_index_pd.to_csv(group_path, index=None, columns=None)
    print('Baseline 2D molecule graph is saved!')
    save_graphs(save_path, graphs, graph_labels)


def standardize_np(data, mean, std):
    return (data - mean) / (std + 1e-10)


def re_standardize_np(data, mean, std):
    return data * (std + 1e-10) + mean


def split_dataset_by_indices(dataset, train_index, val_index, test_index, data_type='np'):
    if data_type == 'pd':
        return pd.DataFrame(dataset[train_index]), pd.DataFrame(dataset[val_index]), pd.DataFrame(dataset[test_index])
    if data_type == 'np':
        return dataset[train_index], dataset[val_index], dataset[test_index]


def load_graph_from_csv_bin_for_splits(
        bin_path='example.bin',
        group_path='example.csv',
        select_task_index=None):
    smiles = pd.read_csv(group_path, index_col=None).smiles.values
    group = pd.read_csv(group_path, index_col=None).group.to_list()
    graphs, detailed_information = load_graphs(bin_path)
    labels = detailed_information['labels']
    mask = detailed_information['mask']
    if select_task_index is not None:
        labels = labels[:, select_task_index]
        mask = mask[:, select_task_index]
    # calculate not_use index
    notuse_mask = torch.mean(mask.float(), 1).numpy().tolist()
    not_use_index = []
    for index, notuse in enumerate(notuse_mask):
        if notuse == 0:
            not_use_index.append(index)
    train_index = []
    val_index = []
    test_index = []
    for index, group_index in enumerate(group):
        if group_index == 'training' and index not in not_use_index:
            train_index.append(index)
        if group_index == 'valid' and index not in not_use_index:
            val_index.append(index)
        if group_index == 'test' and index not in not_use_index:
            test_index.append(index)
    graph_list = []
    for g in graphs:
        graph_list.append(g)
    graphs_np = np.array(graphs)
    train_smiles, val_smiles, test_smiles = split_dataset_by_indices(smiles, train_index, val_index, test_index)
    train_labels, val_labels, test_labels = split_dataset_by_indices(labels.numpy(), train_index, val_index,
                                                                          test_index, data_type='pd')
    train_mask, val_mask, test_mask = split_dataset_by_indices(mask.numpy(), train_index, val_index, test_index,
                                                                    data_type='pd')
    train_graph, val_graph, test_graph = split_dataset_by_indices(graphs_np, train_index, val_index, test_index)

    # delete the 0_pos_label and 0_neg_label
    task_number = train_labels.values.shape[1]

    train_set = []
    val_set = []
    test_set = []
    for i in range(len(train_index)):
        molecule = [train_smiles[i], train_graph[i], train_labels.values[i], train_mask.values[i]]
        train_set.append(molecule)

    for i in range(len(val_index)):
        molecule = [val_smiles[i], val_graph[i], val_labels.values[i], val_mask.values[i]]
        val_set.append(molecule)

    for i in range(len(test_index)):
        molecule = [test_smiles[i], test_graph[i], test_labels.values[i], test_mask.values[i]]
        test_set.append(molecule)
    print(len(train_set), len(val_set), len(test_set), task_number)
    return train_set, val_set, test_set, task_number

