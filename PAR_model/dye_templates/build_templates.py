"""All-atom and coarse-grained templates of the four cyanine dye residues (PY3, DY5, RY3, RY5 of top_adducts.inp).
    python build_templates.py <AMBER-DYES PDB_structures folder> [residue ...]
The chromophore (two indole rings, bridge, sulfonates) takes its coordinates from the AMBER-DYES structures
(Graen, Hoefling, Grubmueller, JCTC 2014; github.com/t-/amber-dyes): C3W_L1N (sulfonated Cy3), C5W_L1N (sulfonated Cy5)
and C5N_L1N (Cy5 without sulfonate). The parts AMBER-DYES does not have (N-ethyl / hydroxypropyl, the arms, dAMP,
phosphate) are built with RDKit (ETKDG) around the fixed chromophore. Beads are centres of mass of the mapped atoms
(atom maps of ../plot_dye_cg.py, ../plot_dyes_all.py); phosphate beads sit on the P atom and the two PY3 sugar
beads on C4' and C1'.
Output per residue: <RES>_aa.pdb, <RES>_cg.pdb (most extended conformer), <RES>_map.txt; ensemble.json holds the
bead-bead distance and angle statistics over the conformer ensemble used to guess the linker terms.
"""
import sys, os, json
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdFMCS, rdDetermineBonds, rdMolAlign
from rdkit.Geometry import Point3D
RDLogger.DisableLog('rdApp.*')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import matplotlib; matplotlib.use('Agg')
import plot_dye_cg as P1
import plot_dyes_all as P2

NCONF = 300
RES = {  # residue: (mapped SMILES, AMBER-DYES file, first bead of the rigid dye part [or (first, last)], bead names)
    'PY3': (P1.CY3, 'Cy3_Water/C3W_L1N.pdb', 13, {1: 'P', 2: 'C1', 3: 'C2', 4: 'C3', 5: 'NA', 6: 'NB', 7: 'NC', 8: 'ND'}),
    'DY5': (P1.CY5, 'Cy_5/C5N_L1N.pdb', 2, {90: '+P'}),
    'RY3': (P2.RNA_CY3, 'Cy3_Water/C3W_L1N.pdb', 5, {90: '+P'}),
    'RY5': (P2.RNA_CY5, 'Cy_5_Water/C5W_L1N.pdb', 6, {1: 'P'}),
    'DY3': (P1.DY3, 'Cy_3/C3N_L1N.pdb', (3, 13), {1: 'P'}),
}

def generic(mol):
    """Heavy-atom graph with single bonds only, for matching by connectivity."""
    rw = Chem.RWMol(Chem.RemoveHs(mol, sanitize=False))
    for b in rw.GetBonds(): b.SetBondType(Chem.BondType.SINGLE); b.SetIsAromatic(False)
    for a in rw.GetAtoms(): a.SetIsAromatic(False); a.SetFormalCharge(0); a.SetNoImplicit(True); a.SetNumExplicitHs(0); a.SetAtomMapNum(0)
    m = rw.GetMol(); m.UpdatePropertyCache(strict=False); Chem.FastFindRings(m)
    return m

def build(res, smiles, amber_file, rigid_from, names, amber_dir):
    rigid_from, rigid_to = rigid_from if isinstance(rigid_from, tuple) else (rigid_from, 89)
    mol = Chem.MolFromSmiles(smiles)
    bead = {}                                           # heavy atom index -> bead number
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        m = a.GetAtomMapNum(); a.SetAtomMapNum(0)
        if m == 99: a.SetAtomicNum(6)                   # cap the open valence with a methyl
        elif m: bead[a.GetIdx()] = m
    mol = rw.GetMol(); Chem.SanitizeMol(mol)
    molH = Chem.AddHs(mol)
    # chromophore coordinates from AMBER-DYES
    amb = Chem.MolFromPDBFile(os.path.join(amber_dir, amber_file), removeHs=False, sanitize=False, proximityBonding=False)
    rdDetermineBonds.DetermineConnectivity(amb)
    ambH = amb; heavy = [a.GetIdx() for a in ambH.GetAtoms() if a.GetAtomicNum() > 1]
    g1, g2 = generic(mol), generic(ambH)
    mcs = rdFMCS.FindMCS([g1, g2], atomCompare=rdFMCS.AtomCompare.CompareElements, bondCompare=rdFMCS.BondCompare.CompareAny, timeout=120)
    q = Chem.MolFromSmarts(mcs.smartsString)
    m1, m2 = g1.GetSubstructMatch(q), g2.GetSubstructMatch(q)
    pos = ambH.GetConformer().GetPositions()
    # keep only matched atoms that belong to the rigid dye part
    core = {i: pos[heavy[j]] for i, j in zip(m1, m2) if rigid_from <= bead.get(i, 0) <= rigid_to}
    n_dye = sum(1 for i, b in bead.items() if rigid_from <= b <= rigid_to)
    cmap = {i: Point3D(*map(float, x)) for i, x in core.items()}
    cids = AllChem.EmbedMultipleConfs(molH, NCONF, coordMap=cmap, randomSeed=7, useRandomCoords=True)
    ref = Chem.Mol(molH); ref.RemoveAllConformers(); c0 = Chem.Conformer(molH.GetNumAtoms())
    for i, x in core.items(): c0.SetAtomPosition(i, Point3D(*map(float, x)))
    ref.AddConformer(c0)
    amap = [(i, i) for i in core]; rms = []
    for c in cids:
        rms.append(rdMolAlign.AlignMol(molH, ref, prbCid=c, atomMap=amap))
    # bead coordinates of every conformer
    masses = np.array([a.GetMass() for a in molH.GetAtoms()])
    owner = dict(bead)
    for a in molH.GetAtoms():
        if a.GetAtomicNum() == 1 and a.GetNeighbors()[0].GetIdx() in bead: owner[a.GetIdx()] = bead[a.GetNeighbors()[0].GetIdx()]
    beads = sorted(set(bead.values()))
    grp = {b: [i for i, o in owner.items() if o == b] for b in beads}
    X = np.array([molH.GetConformer(c).GetPositions() for c in cids])
    def centre(b):                                      # a phosphate bead sits on its P atom, any other bead on its centre of mass
        p = [i for i in grp[b] if molH.GetAtomWithIdx(i).GetSymbol() == 'P']
        if p: return X[:, p[0]]
        return (X[:, grp[b]]*masses[grp[b]][None, :, None]).sum(1)/masses[grp[b]].sum()
    cg = np.stack([centre(b) for b in beads], 1)        # conf, bead, 3
    np.save(os.path.join(HERE, f'{res}_aa_ensemble.npy'), X.astype(np.float32))
    name = {b: names.get(b, 'A%02d' % b) for b in beads}
    # template: the conformer with the arm most extended and the chromophore closest to AMBER-DYES
    flex = [k for k, b in enumerate(beads) if not rigid_from <= b <= rigid_to]
    dye = [k for k, b in enumerate(beads) if rigid_from <= b <= rigid_to]
    anchor = flex[int(np.argmin([beads[k] if beads[k] != 90 else -1 for k in flex]))]
    ext = np.linalg.norm(cg[:, anchor]-cg[:, dye].mean(1), axis=1)
    good = np.array(rms) <= np.percentile(rms, 50)
    best = int(np.argmax(np.where(good, ext, -1)))
    print(f'{res}: {len(beads)} beads; chromophore heavy atoms taken from AMBER-DYES {len(core)}/{n_dye}; '
          f'RMSD to AMBER-DYES median {np.median(rms):.2f} A, template {rms[best]:.2f} A; anchor-dye distance {ext[best]:.1f} A (ensemble {ext.mean():.1f} +- {ext.std():.1f})')
    Chem.MolToPDBFile(molH, os.path.join(HERE, f'{res}_aa.pdb'), confId=cids[best])
    with open(os.path.join(HERE, f'{res}_cg.pdb'), 'w') as f:
        for k, b in enumerate(beads):
            x = cg[best, k]
            f.write('ATOM  %5d %-4s %-4s%1s%4d    %8.3f%8.3f%8.3f  1.00  0.00\n' % (k+1, name[b], res, 'X', 1, *x))
        f.write('END\n')
    with open(os.path.join(HERE, f'{res}_map.txt'), 'w') as f:
        for b in beads:
            f.write('%3d %-4s %s\n' % (b, name[b], ' '.join(f'{molH.GetAtomWithIdx(i).GetSymbol()}{i+1}' for i in sorted(grp[b]))))
    return [name[b] for b in beads], cg, [name[beads[k]] for k in dye]

if __name__ == '__main__':
    jf = os.path.join(HERE, 'ensemble.json')
    out = json.load(open(jf)) if os.path.exists(jf) else {}
    for res, (smi, amber, rigid_from, names) in RES.items():
        if len(sys.argv) > 2 and res not in sys.argv[2:]: continue
        nm, cg, dye = build(res, smi, amber, rigid_from, names, sys.argv[1])
        np.save(os.path.join(HERE, f'{res}_ensemble.npy'), cg.astype(np.float32))
        out[res] = {'beads': nm, 'rigid': dye}
    json.dump(out, open(jf, 'w'), indent=1)
