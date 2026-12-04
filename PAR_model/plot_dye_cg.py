"""Proposed coarse-grained mapping of the two dye labels of the smFRET PAR construct.
    python plot_dye_cg.py  ->  dye_cg_map.png
Atoms of one bead share a colour blob; the text on each blob is the proposed bead type.
The mapping follows the Cy3B adduct (residue C3B) already in top_adducts.inp.
"""
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

# bead type -> (colour, description)
TYPES = {   # bead type -> (colour, description, legend group); types as in top_adducts.inp (residues PY3, DY5, RY3, RY5)
    'PP2': ('#E69F00', 'phosphate, −1', 'PP2 / RP / DP'), 'RP': ('#E69F00', 'phosphate, −1', 'PP2 / RP / DP'), 'DP': ('#E69F00', 'phosphate, −1', 'PP2 / RP / DP'),
    'PC1': ('#6EC1E4', 'sugar beads on C4′ and C1′', 'PC1 / PC2'), 'PC2': ('#6EC1E4', 'sugar beads on C4′ and C1′', 'PC1 / PC2'),
    'PC3': ('#3C8DAD', 'sugar C2′–C3′–OH', 'PC3'),
    'RA1': ('#CC79A7', 'adenine', 'RA1–RA4'), 'RA2': ('#CC79A7', 'adenine', 'RA1–RA4'), 'RA3': ('#CC79A7', 'adenine', 'RA1–RA4'), 'RA4': ('#CC79A7', 'adenine', 'RA1–RA4'),
    'A2V': ('#D9B38C', 'C(CH3)2', 'A2V'),
    'LC3': ('#E8C547', '(CH2)3 of the arm', 'LC3'),
    'A4L': ('#A6761D', '(CH2)4 of the arm', 'A4L'),
    'C3E': ('#BDBDBD', 'methine bridge (2–3 CH) or N-ethyl', 'C3E'),
    'M3L': ('#7FC97F', 'NH–C(=O)–CH2', 'M3L'),
    'XAC': ('#9E8FD9', 'benzene ring, 2 C per bead; the two fused C are one bead', 'XAC'),
    'P1H': ('#F28E8E', 'ring N with its C2, +0.5', 'P1H'),
    'MSO': ('#FFE066', 'sulfonate, −1', 'MSO'),
    'P1T': ('#8FD3C8', 'C–C–OH: N-(CH2)3-OH or CH2–CH(OH)–CH2', 'P1T'),
    'PEG': ('#F7B6D2', 'ether O–(CH2)3', 'PEG'),
}

def legend_handles(*bead_dicts):
    """One legend entry per colour group, for the types used in the given bead dictionaries."""
    from matplotlib.patches import Patch
    used = {t for d in bead_dicts for t in d.values()}
    seen, out = set(), []
    for t, (c, desc, group) in TYPES.items():
        if t in used and group not in seen:
            seen.add(group); out.append(Patch(fc=c, ec='black', label=f'{group}: {desc}'))
    return out
# sugar as in the DNA model: bead 2 on C4', bead 3 on C1', and bead 4 for C2'-C3'-OH
CY3 = ("[CH3:22][C:22]1([CH3:22])[c:23]2[cH:24][c:24]([S:26](=[O:26])(=[O:26])[O-:26])[cH:25][cH:25][c:23]2[N+:20]([CH2:21][CH3:21])=[C:20]1"
       "[CH:19]=[CH:19][CH:19]=[C:13]1[N:13]([CH2:12][CH2:12][CH2:12][CH2:12][CH2:11][C:11](=[O:11])[NH:11][CH2:10][CH2:10][CH2:10][CH2:9][CH2:9][CH2:9]"
       "[NH:7][c:7]2[n:7][cH:8][n:8][c:5]3[c:6]2[n:6][cH:6][n:5]3[CH:3]2[CH2:4][CH:4]([OH:4])[CH:2]([CH2][O:1][P:1](=[O:1])([O-:1])[*:99])[O]2)"
       "[c:15]2[cH:17][cH:17][c:16]([S:18](=[O:18])(=[O:18])[O-:18])[cH:16][c:15]2[C:14]1([CH3:14])[CH3:14]")
CY3_BEADS = {1: 'PP2', 2: 'PC1', 3: 'PC2', 4: 'PC3', 5: 'RA1', 6: 'RA2', 7: 'RA3', 8: 'RA4', 9: 'LC3', 10: 'LC3', 11: 'M3L', 12: 'A4L',
             13: 'P1H', 14: 'A2V', 15: 'XAC', 16: 'XAC', 17: 'XAC', 18: 'MSO', 19: 'C3E', 20: 'P1H', 21: 'C3E', 22: 'A2V', 23: 'XAC', 24: 'XAC',
             25: 'XAC', 26: 'MSO'}
CY5 = ("[CH3:11][C:11]1([CH3:11])[c:12]2[cH:13][cH:13][cH:14][cH:14][c:12]2[N+:9]([CH2:10][CH2:10][CH2:10][OH:10])=[C:9]1[CH:8]=[CH:8][CH:8]=[CH:7][CH:7]=[C:2]1"
       "[N:2]([CH2:1][CH2:1][CH2:1][O:90][P:90](=[O:90])([O-:90])[*:99])[c:4]2[cH:6][cH:6][cH:5][cH:5][c:4]2[C:3]1([CH3:3])[CH3:3]")
CY5_BEADS = {1: 'LC3', 2: 'P1H', 3: 'A2V', 4: 'XAC', 5: 'XAC', 6: 'XAC', 7: 'C3E', 8: 'C3E', 9: 'P1H', 10: 'P1T', 11: 'A2V', 12: 'XAC',
             13: 'XAC', 14: 'XAC', 90: 'DP'}

# Cy3 without sulfonate on the 3' end of DNA (IDT 3' Cy3): residue DY3. The * is the 3' O of the last nucleotide.
DY3 = ("[*:99][P:1](=[O:1])([O-:1])[O:1][CH2:2][CH2:2][CH2:2][N:3]1[c:5]2[cH:7][cH:7][cH:6][cH:6][c:5]2[C:4]([CH3:4])([CH3:4])[C:3]1=[CH:8][CH:8]=[CH:8]"
       "[C:9]1=[N+:9]([CH2:14][CH2:14][CH2:14][O:15][P:15](=[O:15])([O-:15])[O:15][CH2:16][CH2:16][CH2:16][OH:16])"
       "[c:11]2[cH:13][cH:13][cH:12][cH:12][c:11]2[C:10]1([CH3:10])[CH3:10]")
DY3_BEADS = {1: 'DP', 2: 'LC3', 3: 'P1H', 4: 'A2V', 5: 'XAC', 6: 'XAC', 7: 'XAC', 8: 'C3E', 9: 'P1H', 10: 'A2V', 11: 'XAC', 12: 'XAC',
             13: 'XAC', 14: 'LC3', 15: 'DP', 16: 'P1T'}

def rgb(h):
    return tuple(int(h[i:i+2], 16)/255 for i in (1, 3, 5))

def draw(smiles, beads, end_label, size):
    mol = Chem.MolFromSmiles(smiles)
    tag = {}
    for a in mol.GetAtoms():
        m = a.GetAtomMapNum(); a.SetAtomMapNum(0)
        if m == 99:
            a.SetProp('atomLabel', end_label)
        elif m:
            tag[a.GetIdx()] = m
    AllChem.Compute2DCoords(mol)
    acol = {i: rgb(TYPES[beads[b]][0]) for i, b in tag.items()}
    hb = [b.GetIdx() for b in mol.GetBonds() if tag.get(b.GetBeginAtomIdx()) == tag.get(b.GetEndAtomIdx()) and b.GetBeginAtomIdx() in tag]
    bcol = {i: acol[mol.GetBondWithIdx(i).GetBeginAtomIdx()] for i in hb}
    d = rdMolDraw2D.MolDraw2DCairo(*size)
    o = d.drawOptions(); o.bondLineWidth = 2; o.minFontSize = 15; o.maxFontSize = 22; o.padding = 0.05; o.highlightRadius = 0.36
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=list(tag), highlightAtomColors=acol, highlightBonds=hb, highlightBondColors=bcol)
    d.FinishDrawing()
    centres = {}
    for b in sorted(set(tag.values())):
        pts = np.array([[d.GetDrawCoords(i).x, d.GetDrawCoords(i).y] for i, t in tag.items() if t == b])
        centres[b] = pts.mean(0)
    return Image.open(io.BytesIO(d.GetDrawingText())), centres

if __name__ == '__main__':
    fig, axes = plt.subplots(2, 1, figsize=(17, 15), gridspec_kw={'height_ratios': [1.15, 1.0], 'hspace': 0.10})
    for ax, (title, smi, beads, end, size) in zip(axes, (
            ('Residue PY3: Cy3 on N6-(6-aminohexyl)-dAMP at the 2′ end of PAR: 26 beads, charge −2', CY3, CY3_BEADS, 'PAR C3', (1900, 900)),
            ('Residue DY5: Cy5 on the 5′ end of the DNA strand: 14 beads (charge +1), bonded to the P bead of DG1', CY5, CY5_BEADS, 'DG1 C1', (1900, 780)))):
        img, centres = draw(smi, beads, end, size)
        ax.imshow(img); ax.axis('off'); ax.set_title(title, fontsize=15, loc='left', weight='bold')
        for b, c in centres.items():
            ax.text(c[0], c[1], 'P' if b == 90 else f'{b}', fontsize=8.5, weight='bold', ha='center', va='center',
                    bbox=dict(boxstyle='circle,pad=0.15', fc='white', ec='#555555', lw=0.8, alpha=0.9))
    handles = legend_handles(CY3_BEADS, CY5_BEADS)
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=11.5, frameon=False, title='Bead colour = bead type in top_adducts.inp (numbers are bead indices; P = phosphate bead of the first nucleotide)', title_fontsize=12)
    fig.savefig('dye_cg_map.png', dpi=100, bbox_inches='tight', facecolor='white')
    for name, beads in (('Cy3-dAMP', CY3_BEADS), ('Cy5', CY5_BEADS)):
        q = {'PP2': -1, 'RP': -1, 'DP': -1, 'MSO': -1, 'P1H': 0.5}
        own = {k: t for k, t in beads.items() if k != 90}
        print(name, len(own), 'beads, charge', sum(q.get(t, 0) for t in own.values()))
