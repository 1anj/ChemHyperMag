"""
Functional-Group Hyperedge Constructor for ChemHyperMag.
"""

import numpy as np
from typing import Dict, List, Set, Tuple, Optional, Any
from collections import defaultdict
import time

from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, BRICS
from rdkit.Chem.Scaffolds import MurckoScaffold

from .utils import get_electronegativity, get_atom_feats, encode_atom_feats


class HyperedgeConstructor:
    """
    Construct functional-group hyperedges.
    
    Hyperedge sources:
    1. Ring hyperedges: Each SSSR ring becomes a hyperedge
    2. BRICS fragment hyperedges: BRICS decomposition fragments
    3. Scaffold hyperedges: Bemis-Murcko scaffold atoms
    4. Bond fallback: Each covalent bond as size-2 hyperedge
    
    Args:
        max_hyperedge_size: Maximum allowed hyperedge size (splits large motifs)
        include_hydrogens: Whether to include hydrogens in hyperedges
    """
    
    @staticmethod
    def _to_plain_timing_dict(timing: Dict[str, float]) -> Dict[str, float]:
        return {key: float(value) for key, value in timing.items()}

    def __init__(
        self,
        max_hyperedge_size: int = 20,
        include_hydrogens: bool = False,
    ):
        self.max_hyperedge_size = max_hyperedge_size
        self.include_hydrogens = include_hydrogens
    
    def get_ring_hyperedges(self, mol: Chem.Mol) -> List[Set[int]]:
        """
        Extract SSSR (Smallest Set of Smallest Rings) ring hyperedges.
        
        Each ring in the molecule becomes a hyperedge containing
        all atom indices that are part of that ring.
        
        Args:
            mol: RDKit molecule object
            
        Returns:
            List of sets, each containing atom indices in a ring
        """
        ring_info = mol.GetRingInfo()
        ring_hyperedges = []
        
        for ring in ring_info.AtomRings():
            ring_set = set(ring)
            # Split large rings if needed
            if len(ring_set) <= self.max_hyperedge_size:
                ring_hyperedges.append(ring_set)
            else:
                # Split large rings into overlapping chunks
                ring_list = list(ring)
                chunk_size = self.max_hyperedge_size
                for i in range(0, len(ring_list), chunk_size // 2):
                    chunk = set(ring_list[i:i + chunk_size])
                    if len(chunk) >= 2:
                        ring_hyperedges.append(chunk)
        
        return ring_hyperedges
    
    def get_brics_hyperedges(self, mol: Chem.Mol) -> List[Set[int]]:
        """
        Extract BRICS fragment hyperedges.
        
        BRICS (Breaking of Retrosynthetically Interesting Chemical Substructures)
        decomposes molecules at strategic bonds. Each fragment becomes a hyperedge.
        
        Args:
            mol: RDKit molecule object
            
        Returns:
            List of sets, each containing atom indices in a BRICS fragment
        """
        brics_hyperedges = []
        
        try:
            # Get BRICS bonds (bonds to break)
            brics_bonds = list(BRICS.FindBRICSBonds(mol))
            
            if not brics_bonds:
                # No BRICS bonds found - entire molecule is one fragment (respect size cap)
                n_atoms = mol.GetNumAtoms()
                if n_atoms <= self.max_hyperedge_size:
                    return [set(range(n_atoms))]
                brics_hyperedges = []
                for i in range(0, n_atoms, self.max_hyperedge_size):
                    chunk = set(range(i, min(i + self.max_hyperedge_size, n_atoms)))
                    if len(chunk) >= 2:
                        brics_hyperedges.append(chunk)
                return brics_hyperedges
            
            # Use connected components after removing BRICS bonds
            # Create adjacency without BRICS bonds
            adj = defaultdict(set)
            brics_bond_set = set()
            for (a1, a2), _ in brics_bonds:
                brics_bond_set.add((min(a1, a2), max(a1, a2)))
            
            for bond in mol.GetBonds():
                a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                key = (min(a1, a2), max(a1, a2))
                if key not in brics_bond_set:
                    adj[a1].add(a2)
                    adj[a2].add(a1)
            
            # Find connected components
            visited = set()
            for start in range(mol.GetNumAtoms()):
                if start in visited:
                    continue
                component = set()
                stack = [start]
                while stack:
                    node = stack.pop()
                    if node in visited:
                        continue
                    visited.add(node)
                    component.add(node)
                    for neighbor in adj[node]:
                        if neighbor not in visited:
                            stack.append(neighbor)
                
                if len(component) >= 1:
                    # Cap size and add
                    if len(component) <= self.max_hyperedge_size:
                        brics_hyperedges.append(component)
                    else:
                        # Split large fragments
                        comp_list = list(component)
                        for i in range(0, len(comp_list), self.max_hyperedge_size):
                            chunk = set(comp_list[i:i + self.max_hyperedge_size])
                            if len(chunk) >= 2:
                                brics_hyperedges.append(chunk)
        
        except Exception:
            # Fallback: return empty list if BRICS fails
            pass
        
        return brics_hyperedges
    
    def get_scaffold_hyperedges(self, mol: Chem.Mol) -> List[Set[int]]:
        """
        Extract Bemis-Murcko scaffold hyperedges.
        
        The scaffold is the core ring structure with linkers. All atoms
        belonging to the scaffold form a single hyperedge.
        
        Args:
            mol: RDKit molecule object
            
        Returns:
            List containing one set with scaffold atom indices
        """
        scaffold_hyperedges = []
        
        try:
            # Get Murcko scaffold
            core = MurckoScaffold.GetScaffoldForMol(mol)
            
            if core.GetNumAtoms() == 0:
                return []
            
            # Find matching atoms in original molecule
            match = mol.GetSubstructMatch(core)
            
            if match:
                scaffold_atoms = set(match)
                if len(scaffold_atoms) <= self.max_hyperedge_size:
                    scaffold_hyperedges.append(scaffold_atoms)
                else:
                    # Split large scaffolds based on rings
                    ring_info = core.GetRingInfo()
                    for ring in ring_info.AtomRings():
                        # Map core ring indices to mol indices
                        ring_atoms = set(match[i] for i in ring if i < len(match))
                        if len(ring_atoms) >= 2:
                            scaffold_hyperedges.append(ring_atoms)
        
        except Exception:
            # Scaffold extraction can fail for some molecules
            pass
        
        return scaffold_hyperedges
    
    def get_bond_hyperedges(self, mol: Chem.Mol) -> List[Set[int]]:
        """
        Generate bond fallback hyperedges.
        
        Each covalent bond becomes a size-2 hyperedge to preserve
        local connectivity when other hyperedge sources are sparse.
        
        Args:
            mol: RDKit molecule object
            
        Returns:
            List of sets, each containing 2 bonded atom indices
        """
        bond_hyperedges = []
        
        for bond in mol.GetBonds():
            a1 = bond.GetBeginAtomIdx()
            a2 = bond.GetEndAtomIdx()
            bond_hyperedges.append({a1, a2})
        
        return bond_hyperedges

    def get_bond_edges(self, mol: Chem.Mol) -> List[Tuple[int, int]]:
        """
        Extract covalent bond edges from the molecular graph.

        Args:
            mol: RDKit molecule object

        Returns:
            List of (u, v) atom index pairs for covalent bonds
        """
        bond_edges = []
        for bond in mol.GetBonds():
            bond_edges.append((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        return bond_edges
    
    def compute_gasteiger_charges(self, mol: Chem.Mol) -> np.ndarray:
        """
        Compute Gasteiger partial charges for all atoms.
        
        Args:
            mol: RDKit molecule object
            
        Returns:
            Array of partial charges for each atom
        """
        # Compute Gasteiger charges (modifies mol in place)
        AllChem.ComputeGasteigerCharges(mol)
        
        charges = np.zeros(mol.GetNumAtoms())
        for i, atom in enumerate(mol.GetAtoms()):
            try:
                charge = float(atom.GetProp('_GasteigerCharge'))
                # Handle NaN/inf values
                if np.isfinite(charge):
                    charges[i] = charge
            except (KeyError, ValueError):
                charges[i] = 0.0
        
        return charges
    
    def compute_hyperedge_weights(
        self,
        hyperedges: List[Set[int]],
        hyperedge_types: List[str]
    ) -> np.ndarray:
        """
        Compute hyperedge weights ω_e for normalization.
        
        Currently uses uniform weights per hyperedge type.
        
        Args:
            hyperedges: List of hyperedge sets
            hyperedge_types: List of type labels for each hyperedge
            
        Returns:
            Array of weights for each hyperedge
        """
        # Count hyperedges per type
        type_counts = defaultdict(int)
        for t in hyperedge_types:
            type_counts[t] += 1
        
        # Uniform weight within each type, balanced across types
        n_types = len(type_counts)
        weights = np.zeros(len(hyperedges))
        
        for i, t in enumerate(hyperedge_types):
            weights[i] = 1.0 / (n_types * type_counts[t])
        
        return weights
    
    def get_atom_feature_matrix(self, mol: Chem.Mol) -> np.ndarray:
        """
        Build atom feature matrix X ∈ R^{n×d}.
        
        Args:
            mol: RDKit molecule object
            
        Returns:
            Feature matrix of shape (n_atoms, n_feats)
        """
        feats_list = []
        for atom in mol.GetAtoms():
            feats = get_atom_feats(atom)
            encoded = encode_atom_feats(feats)
            feats_list.append(encoded)
        
        return np.stack(feats_list)
    
    def process_molecule(self, smiles: str) -> Optional[Dict[str, Any]]:
        result, _ = self._process_molecule_impl(smiles, collect_timing=False)
        return result

    def process_molecule_with_timing(
        self,
        smiles: str,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, float]]:
        return self._process_molecule_impl(smiles, collect_timing=True)

    def _process_molecule_impl(
        self,
        smiles: str,
        collect_timing: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, float]]:
        """
        Process a single molecule, returning all hypergraph data.
        
        This is the main entry point following Algorithm 1 from the paper.
        
        Args:
            smiles: SMILES string
            
        Returns:
            Dictionary containing:
            - smiles: Original SMILES string
            - num_atoms: Number of atoms
            - hyperedges: List of all hyperedge sets
            - ring_hyperedges: Ring-based hyperedges
            - brics_hyperedges: BRICS-based hyperedges
            - scaffold_hyperedges: Scaffold-based hyperedges
            - bond_hyperedges: Bond fallback hyperedges
            - bond_edges: Covalent bond edge list
            - distance_matrix: Topological distance matrix (bond graph)
            - hyperedge_weights: Weights ω_e for each hyperedge
            - atom_feats: Feature matrix X
            - gasteiger_charges: Partial charges Q(u)
            - electronegativities: χ(u) for each atom
            
            Returns None if molecule parsing fails.
        """
        timing = defaultdict(float)

        # Parse SMILES with error suppression
        parse_start = time.perf_counter()
        rdBase.DisableLog('rdApp.error')
        try:
            mol = Chem.MolFromSmiles(smiles)
        finally:
            rdBase.EnableLog('rdApp.error')
        if collect_timing:
            timing['rdkit_parse_seconds'] += time.perf_counter() - parse_start
            
        if mol is None:
            return None, self._to_plain_timing_dict(timing)
        
        # Add hydrogens if configured
        if self.include_hydrogens:
            mol = Chem.AddHs(mol)
        
        n_atoms = mol.GetNumAtoms()
        if n_atoms == 0:
            return None, self._to_plain_timing_dict(timing)
        
        # Build hyperedges from all sources
        stage_start = time.perf_counter()
        ring_hyperedges = self.get_ring_hyperedges(mol)
        if collect_timing:
            timing['ring_hyperedge_seconds'] += time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        brics_hyperedges = self.get_brics_hyperedges(mol)
        if collect_timing:
            timing['brics_hyperedge_seconds'] += time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        scaffold_hyperedges = self.get_scaffold_hyperedges(mol)
        if collect_timing:
            timing['scaffold_hyperedge_seconds'] += time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        bond_hyperedges = self.get_bond_hyperedges(mol)
        if collect_timing:
            timing['bond_hyperedge_seconds'] += time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        bond_edges = self.get_bond_edges(mol)
        if collect_timing:
            timing['bond_edge_seconds'] += time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        distance_matrix = Chem.GetDistanceMatrix(mol).astype(np.float32)
        if collect_timing:
            timing['distance_matrix_seconds'] += time.perf_counter() - stage_start
        
        # Combine all hyperedges with type labels
        stage_start = time.perf_counter()
        all_hyperedges = []
        hyperedge_types = []
        
        for he in ring_hyperedges:
            all_hyperedges.append(he)
            hyperedge_types.append('ring')
        
        for he in brics_hyperedges:
            all_hyperedges.append(he)
            hyperedge_types.append('brics')
        
        for he in scaffold_hyperedges:
            all_hyperedges.append(he)
            hyperedge_types.append('scaffold')
        
        for he in bond_hyperedges:
            all_hyperedges.append(he)
            hyperedge_types.append('bond')
        if collect_timing:
            timing['hyperedge_merge_seconds'] += time.perf_counter() - stage_start
        
        # Compute hyperedge weights
        stage_start = time.perf_counter()
        hyperedge_weights = self.compute_hyperedge_weights(all_hyperedges, hyperedge_types)
        if collect_timing:
            timing['hyperedge_weight_seconds'] += time.perf_counter() - stage_start
        
        # Get atom feats
        stage_start = time.perf_counter()
        atom_feats = self.get_atom_feature_matrix(mol)
        if collect_timing:
            timing['atom_feature_matrix_seconds'] += time.perf_counter() - stage_start
        
        stage_start = time.perf_counter()
        electronegativities = np.array([
            get_electronegativity(mol.GetAtomWithIdx(i).GetSymbol())
            for i in range(n_atoms)
        ])
        if collect_timing:
            timing['electronegativity_seconds'] += time.perf_counter() - stage_start

        stage_start = time.perf_counter()
        gasteiger_charges = self.compute_gasteiger_charges(mol)
        if collect_timing:
            timing['gasteiger_charge_seconds'] += time.perf_counter() - stage_start
        
        result = {
            'smiles': smiles,
            'num_atoms': n_atoms,
            'num_hyperedges': len(all_hyperedges),
            'hyperedges': [list(he) for he in all_hyperedges],  # Convert sets to lists
            'hyperedge_types': hyperedge_types,  # Add hyperedge type information
            'ring_hyperedges': [list(he) for he in ring_hyperedges],
            'brics_hyperedges': [list(he) for he in brics_hyperedges],
            'scaffold_hyperedges': [list(he) for he in scaffold_hyperedges],
            'bond_hyperedges': [list(he) for he in bond_hyperedges],
            'bond_edges': bond_edges,
            'distance_matrix': distance_matrix,
            'hyperedge_weights': hyperedge_weights,
            'atom_feats': atom_feats,
            'gasteiger_charges': gasteiger_charges,
            'electronegativities': electronegativities,
        }
        if collect_timing:
            timing['phase_laplacian_cache_seconds'] += 0.0
        return result, self._to_plain_timing_dict(timing)


def demo():
    """Demonstrate hyperedge construction on sample molecules."""
    constructor = HyperedgeConstructor()
    
    test_molecules = [
        ('CCO', 'Ethanol'),
        ('c1ccccc1', 'Benzene'),
        ('CC(=O)Oc1ccccc1C(=O)O', 'Aspirin'),
        ('CN1C=NC2=C1C(=O)N(C(=O)N2C)C', 'Caffeine'),
    ]
    
    for smiles, name in test_molecules:
        print(f"\n{'='*60}")
        print(f"Molecule: {name} ({smiles})")
        print('='*60)
        
        result = constructor.process_molecule(smiles)
        if result is None:
            print("  Failed to process molecule")
            continue
        
        print(f"  Atoms: {result['num_atoms']}")
        print(f"  Total hyperedges: {result['num_hyperedges']}")
        print(f"    Ring hyperedges: {len(result['ring_hyperedges'])}")
        print(f"    BRICS hyperedges: {len(result['brics_hyperedges'])}")
        print(f"    Scaffold hyperedges: {len(result['scaffold_hyperedges'])}")
        print(f"    Bond hyperedges: {len(result['bond_hyperedges'])}")
        print(f"  Hyperedge weight range: [{result['hyperedge_weights'].min():.2f}, {result['hyperedge_weights'].max():.2f}]")


if __name__ == '__main__':
    demo()
