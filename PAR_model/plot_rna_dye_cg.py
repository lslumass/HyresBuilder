"""Coarse-grained mapping of the two dye labels of the polyU smFRET probe: residues RY3 and RY5 of top_adducts.inp
(Niaki et al., Mol. Cell 2020; used for the RNA data in Badiee et al., PNAS 2023).
    python plot_rna_dye_cg.py  ->  rna_dye_cg_map.png   (importing plot_dyes_all also rewrites dyes_par_rna.png)
Labels stated in the paper: IDT /5AmMC6/ on the polyU strand and /3AmMO/ on the 18-mer, coupled to Cy3 and Cy5 NHS
esters (GE Healthcare PA13101, PA15100). The arms are as on IDT's product pages (5AmMC6: H2N-(CH2)6-O-P;
3AmMO: P-O-CH2-CH(OH)-CH2-O-(CH2)3-NH2); the dye structures match Fig. 1 of the PA13101 product booklet.
The mapped SMILES and bead tables are defined once, in plot_dyes_all.py.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_dye_cg import draw, legend_handles
from plot_dyes_all import RNA_CY3 as CY3, RNA_CY3_BEADS as CY3_BEADS, RNA_CY5 as CY5, RNA_CY5_BEADS as CY5_BEADS

fig, axes = plt.subplots(2, 1, figsize=(17, 15), gridspec_kw={'hspace': 0.10})
for ax, (title, smi, beads, end, size) in zip(axes, (
        ('Residue RY3: Cy3 on the 5′ amino-C6 arm of the polyU strand: 18 beads (charge −1), bonded to the P bead of U1', CY3, CY3_BEADS, 'U1 C1', (1900, 860)),
        ('Residue RY5: Cy5 on the 3′ amino arm of the 18-mer: 20 beads (charge −2), including its own phosphate bead on the 3′ O', CY5, CY5_BEADS, 'C18 (3-prime O)', (1900, 860)))):
    img, centres = draw(smi, beads, end, size)
    ax.imshow(img); ax.axis('off'); ax.set_title(title, fontsize=14.5, loc='left', weight='bold')
    for b, c in centres.items():
        ax.text(c[0], c[1], 'P' if b == 90 else f'{b}', fontsize=8.5, weight='bold', ha='center', va='center',
                bbox=dict(boxstyle='circle,pad=0.15', fc='white', ec='#555555', lw=0.8, alpha=0.9))
fig.legend(handles=legend_handles(CY3_BEADS, CY5_BEADS), loc='lower center', ncol=3, fontsize=11.5, frameon=False,
           title='Bead colour = bead type in top_adducts.inp (numbers are bead indices; P = phosphate bead of the first nucleotide)', title_fontsize=12)
fig.savefig('rna_dye_cg_map.png', dpi=100, bbox_inches='tight', facecolor='white')
q = {'RP': -1, 'MSO': -1, 'P1H': 0.5}
for name, beads in (('RY3', CY3_BEADS), ('RY5', CY5_BEADS)):
    own = {k: t for k, t in beads.items() if k != 90}
    print(name, len(own), 'beads, charge', sum(q.get(t, 0) for t in own.values()))
# formula weights of the two NHS esters as potassium salts, against the PA13101 product booklet (765.95, 791.99)
from rdkit import Chem
from rdkit.Chem.Descriptors import MolWt
for name, smi, ref in (('Cy3 mono NHS ester', "CC1(C)c2cc(S(=O)(=O)[O-])ccc2[N+](CC)=C1C=CC=C1N(CCCCCC(=O)ON2C(=O)CCC2=O)c2ccc(S(=O)(=O)[O-])cc2C1(C)C.[K+]", 765.95),
                       ('Cy5 mono NHS ester', "CC1(C)c2cc(S(=O)(=O)[O-])ccc2[N+](CC)=C1C=CC=CC=C1N(CCCCCC(=O)ON2C(=O)CCC2=O)c2ccc(S(=O)(=O)[O-])cc2C1(C)C.[K+]", 791.99)):
    print(f'{name}: {MolWt(Chem.MolFromSmiles(smi)):.2f} (booklet {ref})')
