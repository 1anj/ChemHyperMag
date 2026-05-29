"""
Utility functions for ChemHyperMag data preparation.

Provides electronegativity lookup and atom feature extraction.
"""

import numpy as np
from functools import lru_cache
from typing import Dict, Any
from rdkit import Chem
from mendeleev import element as get_element


@lru_cache(maxsize=128)
def get_electronegativity(symbol: str) -> float:
    """
    Get Pauling electronegativity for an element using mendeleev library.
    
    Args:
        symbol: Element symbol (e.g., 'C', 'N', 'O')
        
    Returns:
        Electronegativity value, defaults to 0.0 for unknown elements
    """
    try:
        elem = get_element(symbol)
        chi = elem.electronegativity('pauling')
        if chi is None or not np.isfinite(chi):
            return 0.0
        return float(chi)
    except Exception:
        return 0.0


# Hybridization encoding
HYBRIDIZATION_MAP = {
    Chem.rdchem.HybridizationType.S: 0,
    Chem.rdchem.HybridizationType.SP: 1,
    Chem.rdchem.HybridizationType.SP2: 2,
    Chem.rdchem.HybridizationType.SP3: 3,
    Chem.rdchem.HybridizationType.SP3D: 4,
    Chem.rdchem.HybridizationType.SP3D2: 5,
    Chem.rdchem.HybridizationType.UNSPECIFIED: 6,
}

def get_atom_feats(atom: Chem.Atom) -> Dict[str, Any]:
    """
    Extract standard atom feats for neural network input.
    
    Args:
        atom: RDKit atom object
        
    Returns:
        Dictionary containing:
        - atomic_num: Atomic number
        - symbol: Element symbol
        - degree: Number of bonds
        - formal_charge: Formal charge
        - num_hs: Number of hydrogens (implicit + explicit)
        - is_aromatic: Whether atom is aromatic
        - hybridization: Hybridization type (encoded)
        - is_in_ring: Whether atom is in a ring
        - electronegativity: Pauling electronegativity
    """
    symbol = atom.GetSymbol()
    return {
        'atomic_num': atom.GetAtomicNum(),
        'symbol': symbol,
        'degree': atom.GetDegree(),
        'formal_charge': atom.GetFormalCharge(),
        'num_hs': atom.GetTotalNumHs(),
        'is_aromatic': atom.GetIsAromatic(),
        'hybridization': HYBRIDIZATION_MAP.get(atom.GetHybridization(), 6),
        'is_in_ring': atom.IsInRing(),
        'electronegativity': get_electronegativity(symbol),
    }


def encode_atom_feats(feats: Dict[str, Any], max_atomic_num: int = 100) -> np.ndarray:
    """
    Encode atom feats as a numerical vector.
    
    Args:
        feats: Dictionary from get_atom_feats
        max_atomic_num: Maximum atomic number for one-hot encoding
        
    Returns:
        Numerical feature vector
    """
    # One-hot encode atomic number (truncated)
    atomic_onehot = np.zeros(max_atomic_num)
    if feats['atomic_num'] < max_atomic_num:
        atomic_onehot[feats['atomic_num']] = 1.0
    
    # Continuous and categorical feats
    other_feats = np.array([
        feats['degree'] / 6.0,  # Normalize degree
        feats['formal_charge'] / 3.0,  # Normalize formal charge
        feats['num_hs'] / 4.0,  # Normalize H count
        float(feats['is_aromatic']),
        feats['hybridization'] / 6.0,  # Normalize hybridization
        float(feats['is_in_ring']),
        feats['electronegativity'] / 4.0,  # Normalize electronegativity
    ])
    
    return np.concatenate([atomic_onehot, other_feats])
