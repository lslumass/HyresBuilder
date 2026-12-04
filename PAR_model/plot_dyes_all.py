"""The four dye labels of the two smFRET probes with their proposed coarse-grained mapping.
    python plot_dyes_all.py  ->  dyes_par_rna.png (bead indices), dyes_par_rna_types.png (bead types)
PAR probe (Badiee et al., PNAS 2023): Cy3 on N6-(6-aminohexyl)-dAMP at the 2' end of PAR; Cy5 on the 5' end of the DNA handle.
RNA probe (Niaki et al., Mol. Cell 2020): Cy3 on the 5' amino-C6 arm of the polyU strand; Cy5 on the 3' amino arm of the 18-mer.
Both Cy5 labels are as in the experiments: IDT /5Cy5/ (no sulfonate, propyl phosphodiester arm, hydroxypropyl on the other N)
for the PAR probe, and the sulfonated Cy5 NHS ester on the 3' amino arm for the RNA probe.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import plot_dye_cg
from plot_dye_cg import DY3, DY3_BEADS, draw, legend_handles, CY3 as PAR_CY3, CY3_BEADS as PAR_CY3_BEADS, CY5 as PAR_CY5, CY5_BEADS as PAR_CY5_BEADS

# sulfonated Cy5 with its hexanoyl arm (RNA probe); the amide bead includes the next CH2, the other four CH2 are one bead
CY5_DYE = ("[CH3:16][C:16]1([CH3:16])[c:17]2[cH:18][c:18]([S:20](=[O:20])(=[O:20])[O-:20])[cH:19][cH:19][c:17]2[N+:14]([CH2:15][CH3:15])=[C:14]1"
       "[CH:13]=[CH:13][CH:13]=[CH:12][CH:12]=[C:6]1[N:6]([CH2:5][CH2:5][CH2:5][CH2:5][CH2:4][C:4](=[O:4])[NH:4]%s)"
       "[c:8]2[cH:10][cH:10][c:9]([S:11](=[O:11])(=[O:11])[O-:11])[cH:9][c:8]2[C:7]1([CH3:7])[CH3:7]")
# RNA probe: 3' amino arm (IDT 3AmMO) on the 18-mer
RNA_CY5 = CY5_DYE % "[CH2:3][CH2:3][CH2:3][O:3][CH2:2][CH:2]([OH:2])[CH2:2][O:1][P:1](=[O:1])([O-:1])[*:99]"
RNA_CY5_BEADS = {1: 'RP', 2: 'P1T', 3: 'PEG', 4: 'M3L', 5: 'A4L', 6: 'P1H', 7: 'A2V', 8: 'XAC', 9: 'XAC', 10: 'XAC', 11: 'MSO', 12: 'C3E',
             13: 'C3E', 14: 'P1H', 15: 'C3E', 16: 'A2V', 17: 'XAC', 18: 'XAC', 19: 'XAC', 20: 'MSO'}
# RNA probe: Cy3 on the 5' amino-C6 arm of the polyU strand
RNA_CY3 = ("[CH3:14][C:14]1([CH3:14])[c:15]2[cH:16][c:16]([S:18](=[O:18])(=[O:18])[O-:18])[cH:17][cH:17][c:15]2[N+:12]([CH2:13][CH3:13])=[C:12]1"
       "[CH:11]=[CH:11][CH:11]=[C:5]1[N:5]([CH2:4][CH2:4][CH2:4][CH2:4][CH2:3][C:3](=[O:3])[NH:3][CH2:2][CH2:2][CH2:2][CH2:1][CH2:1][CH2:1]"
       "[O:90][P:90](=[O:90])([O-:90])[*:99])"
       "[c:7]2[cH:9][cH:9][c:8]([S:10](=[O:10])(=[O:10])[O-:10])[cH:8][c:7]2[C:6]1([CH3:6])[CH3:6]")
RNA_CY3_BEADS = {1: 'LC3', 2: 'LC3', 3: 'M3L', 4: 'A4L', 5: 'P1H', 6: 'A2V', 7: 'XAC', 8: 'XAC', 9: 'XAC', 10: 'MSO', 11: 'C3E', 12: 'P1H',
             13: 'C3E', 14: 'A2V', 15: 'XAC', 16: 'XAC', 17: 'XAC', 18: 'MSO', 90: 'RP'}
Q = {'PP2': -1, 'RP': -1, 'DP': -1, 'MSO': -1, 'P1H': 0.5}
PANELS = (('PY3 (PAR probe, donor): Cy3 on N6-(6-aminohexyl)-dAMP at the 2′ end of PAR', PAR_CY3, PAR_CY3_BEADS, 'PAR C3', (1900, 900)),
          ('DY5 (PAR probe, acceptor; RN5 on RNA): Cy5 (IDT 5′ Cy5, no sulfonate), bonded to the P bead of the first nucleotide', PAR_CY5, PAR_CY5_BEADS, 'DG1 C1', (1900, 820)),
          ('RY3 (RNA probe, donor): Cy3 on the 5′ amino-C6 arm, bonded to the P bead of U1', RNA_CY3, RNA_CY3_BEADS, 'U1 C1', (1900, 820)),
          ('RY5 (RNA probe, acceptor): sulfo-Cy5 on the 3′ amino arm of the 18-mer', RNA_CY5, RNA_CY5_BEADS, 'C18 (3-prime O)', (1900, 820)),
          ('DY3 (ssDNA probe, donor; RN3 on RNA): Cy3 (IDT 3′ Cy3, no sulfonate) on the 3′ end, with its C3 spacer', DY3, DY3_BEADS, 'dT (3-prime O)', (1900, 820)))
def render(outfile, by_type=False):
    """by_type=False: bead indices on the structure; True: bead type names (neighbouring phosphate in brackets)."""
    fig, axes = plt.subplots(5, 1, figsize=(17, 36), gridspec_kw={'height_ratios': [900, 820, 820, 820, 820], 'hspace': 0.08})
    for ax, (title, smi, beads, end, size) in zip(axes, PANELS):
        img, centres = draw(smi, beads, end, size)
        own = {k: t for k, t in beads.items() if k != 90}          # 90 = P bead of the neighbouring nucleotide residue
        charge = sum(Q.get(t, 0) for t in own.values())
        if not by_type: print(f'{title}: {len(own)} beads, charge {charge:+g}')
        ax.imshow(img); ax.axis('off')
        ax.set_title(f'{title}: {len(own)} beads, charge ' + (f'{charge:+g}'.replace('-', '−') if charge else '0'), fontsize=15, loc='left', weight='bold')
        for b, c in centres.items():
            if by_type:
                ax.text(c[0], c[1], f'({beads[b]})' if b == 90 else beads[b], fontsize=7.5, weight='bold', ha='center', va='center',
                        bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='#555555', lw=0.7, alpha=0.92))
            else:
                ax.text(c[0], c[1], 'P' if b == 90 else f'{b}', fontsize=8.5, weight='bold', ha='center', va='center',
                        bbox=dict(boxstyle='circle,pad=0.15', fc='white', ec='#555555', lw=0.8, alpha=0.9))
    handles = legend_handles(PAR_CY3_BEADS, PAR_CY5_BEADS, RNA_CY3_BEADS, RNA_CY5_BEADS, DY3_BEADS)
    note = ('labels are bead types; the type in brackets is the 5′ phosphate bead of the first nucleotide' if by_type else
            'numbers are bead indices of the dye residue; P = the 5′ phosphate bead of the first nucleotide')
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.065), ncol=3, fontsize=12, frameon=False,
               title=f'Bead colour = bead type in top_adducts.inp ({note})', title_fontsize=12.5)
    fig.savefig(outfile, dpi=100, bbox_inches='tight', facecolor='white'); plt.close(fig)

render('dyes_par_rna.png')
render('dyes_par_rna_types.png', by_type=True)
