"""Chemical structures of the labels on the smFRET PAR construct of Badiee et al. (PNAS 2023).
    python plot_fret_labels.py  ->  fret_labels.png
The paper names the reagents but does not draw them. The structures below follow the usual chemistry
of those catalogue products and of the cited labelling methods; see the notes printed on the figure.
Stereochemistry is not drawn.
"""
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

PANELS = [
    ("Donor end (2′ end of PAR): Cy3 on N6-(6-aminohexyl)-dAMP, added by OAS1 (ELTA)",
     "CC1(C)c2cc(S(=O)(=O)[O-])ccc2[N+](CC)=C1C=CC=C1N(CCCCCC(=O)NCCCCCCNc2ncnc3c2ncn3C2CC(O)C(COP(=O)([O-])O[*:1])O2)c2ccc(S(=O)(=O)[O-])cc2C1(C)C",
     {1: "PAR (2-prime O)"},
     "Cy3: sulfonated indocarbocyanine (3 methine carbons).  Linker: 6-aminohexyl on adenine N6 + the dye's 6-carbon acid, joined by an amide.\n"
     "The dAMP is joined to the last ADP-ribose through its 5′-phosphate (2′–5′ phosphodiester)."),
    ("Acceptor (next to the 1″ end): Cy5 on the 5′ end of the complementary DNA strand",
     "CC1(C)c2ccccc2[N+](CCCO)=C1C=CC=CC=C1N(CCCOP(=O)([O-])O[*:2])c2ccccc2C1(C)C",
     {2: "DNA (5-prime)"},
     "Cy5: indodicarbocyanine (5 methine carbons), drawn in the non-sulfonated form used for 5′ oligo labelling.\n"
     "Linker: a propyl group and a phosphodiester to the 5′ oxygen of 5′-GCCTCGCTGCCGTCGCCA-3′-biotin."),
    ("Junction at the 1″ end: PAR – phosphoramidate – alkyne linker – triazole – DNA handle",
     "[*:3]P(=O)([O-])OCC(O)COCCCNC(=O)CCCCCn1cc(COCCOCCNP(=O)([O-])OCC2OC(n3cnc4c(N)ncnc43)C(O[*:4])C2O)nn1",
     {3: "DNA (3-prime O)", 4: "PAR"},
     "Base hydrolysis leaves an AMP with a free 5′-phosphate at the 1″ end. EDC couples an alkyne–amine to that phosphate;\n"
     "copper click chemistry joins it to the 3′-azide of 5′-TGGCGACGGCAGCGAGGC-3′, giving a triazole."),
]

def draw(smiles, labels, size=(1500, 520)):
    mol = Chem.MolFromSmiles(smiles)
    for a in mol.GetAtoms():
        if a.GetAtomMapNum() in labels:
            a.SetProp('atomLabel', labels[a.GetAtomMapNum()]); a.SetAtomMapNum(0)
    AllChem.Compute2DCoords(mol)
    d = rdMolDraw2D.MolDraw2DCairo(*size)
    o = d.drawOptions(); o.bondLineWidth = 2; o.minFontSize = 16; o.maxFontSize = 24; o.padding = 0.04
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol); d.FinishDrawing()
    return Image.open(io.BytesIO(d.GetDrawingText()))

fig, axes = plt.subplots(len(PANELS), 1, figsize=(15, 18), gridspec_kw={'hspace': 0.28})
for ax, (title, smi, labels, note) in zip(axes, PANELS):
    ax.imshow(draw(smi, labels)); ax.axis('off')
    ax.set_title(title, fontsize=15, loc='left', weight='bold')
    ax.text(0.0, -0.03, note, transform=ax.transAxes, fontsize=11.5, va='top', color='#333333')
fig.text(0.02, 0.012,
         "Stated in the paper: Cy3 via dATP-Cy3 (Jena Bioscience NU-835-CY3) at the 2′ end; alkyne–amine linker on the 1″ phosphate; azide-DNA (IDT 3′ azide); 5′-Cy5 strand (IDT).\n"
         "The paper does not draw the dyes. Cy5, the 3′ amino arm and the azide (6-azidohexanoyl amide) are drawn as on IDT's product pages;\n"
         "the Cy3 structure reproduces the vendor's listed mass (Cy3-dATP 1203.1).\n"
         "Still assumed: the alkyne–amine (drawn as 2-[2-(2-propynyloxy)ethoxy]ethylamine, from the cited method paper).",
         fontsize=10.5, color='#8a4500')
fig.savefig('fret_labels.png', dpi=100, bbox_inches='tight', facecolor='white')
for t, smi, _, _ in PANELS:
    print(t.split(':')[0], '|', Chem.rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smi)))
