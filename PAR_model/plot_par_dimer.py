"""Chemical structure of the poly(ADP-ribose) dimer (two ADP-ribose units joined by a
ribose(1″)→ribose(2′) O-glycosidic bond).  Usage: python plot_par_dimer.py
Writes par_dimer.png and par_dimer.svg, and prints the SMILES and formula.
The 2D layout is drawn by hand; wedges for stereochemistry are not drawn.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_par_scheme import ATOMS, BONDS, OFFSET, xy

LABEL = {"O3''": 'OH', "O2''": 'OH', "O3'": 'OH', 'O2B': 'O$^-$', 'O2A': 'O$^-$', 'N6': 'NH$_2$'}
COLOUR = {'O': '#C0392B', 'N': '#1F4E9E', 'P': '#B9770E'}
fig, ax = plt.subplots(figsize=(19, 7.2))
ax.set_xlim(-4.6, 35.6); ax.set_ylim(-7.0, 7.2); ax.set_aspect('equal'); ax.axis('off')

def bond(p, q, order=1, colour='black', lw=2.0):
    if order == 2:
        d = q-p; n = np.array([-d[1], d[0]])/np.linalg.norm(d)*0.11
        for s in (-1, 1):
            ax.plot([p[0]+s*n[0], q[0]+s*n[0]], [p[1]+s*n[1], q[1]+s*n[1]], color=colour, lw=lw*0.85, zorder=2)
    else:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=colour, lw=lw, zorder=2)

for u in (0, 1):
    for a, b, order in BONDS:
        bond(xy(u, a), xy(u, b), order)
    for n, a in ATOMS.items():
        if a[0] == 'C':
            continue
        text = LABEL.get(n, a[0])
        if n == "O2'" and u == 1:
            text = 'OH'
        ax.text(*xy(u, n), text, fontsize=15, color=COLOUR[a[0]], ha='center', va='center', zorder=4,
                bbox=dict(boxstyle='circle,pad=0.10', fc='white', ec='none'))
# glycosidic bond between the units, and the reducing end of unit 1
bond(xy(0, "O2'"), xy(1, "C1''"), colour='#D62728', lw=3.0)
p = xy(0, "C1''"); e = p + np.array([-1.30, 0.55])
bond(p, e)
ax.text(*e, 'OH', fontsize=15, color=COLOUR['O'], ha='center', va='center', zorder=4, bbox=dict(boxstyle='circle,pad=0.10', fc='white', ec='none'))
# position numbers on the two riboses and the adenine of each unit
num = {"C1''": ('1″', (-0.15, -0.50)), "C2''": ('2″', (-0.55, 0.30)), "C3''": ('3″', (0.55, 0.30)), "C4''": ('4″', (0.20, -0.50)),
       "C5''": ('5″', (0.0, 0.50)), "C1'": ('1′', (0.50, -0.25)), "C2'": ('2′', (0.50, 0.25)), "C3'": ('3′', (-0.55, 0.30)),
       "C4'": ('4′', (-0.10, -0.52)), "C5'": ('5′', (0.0, 0.50)), 'C8': ('8', (-0.50, 0.0)), 'C2': ('2', (0.50, -0.05))}
for u in (0, 1):
    for n, (t, d) in num.items():
        q = xy(u, n) + np.array(d)
        ax.text(q[0], q[1], t, fontsize=10.5, color='#666666', ha='center', va='center', zorder=3)
    c = u*OFFSET
    ax.text(c[0]+6.4, c[1]+4.4, f'ADP-ribose unit {u+1}', fontsize=15, ha='center', style='italic')
    for x, y, name in ((0.0, -3.5, 'ribose (distal)'), (6.4, -1.3, 'diphosphate'), (12.4, -3.6, 'ribose (adenosine)'), (15.4, 7.0, 'adenine')):
        ax.text(c[0]+x, c[1]+y, name, fontsize=12, ha='center', color='#444444')
mid = (xy(0, "O2'")+xy(1, "C1''"))/2
ax.annotate('α(1″→2′) O-glycosidic bond', xy=mid, xytext=(mid[0]-3.4, mid[1]-3.3), fontsize=13, color='#D62728', ha='center',
            arrowprops=dict(arrowstyle='->', color='#D62728', lw=1.6))
ax.set_title('Poly(ADP-ribose) dimer, (ADP-ribose)$_2$', fontsize=18)
fig.savefig('par_dimer.png', dpi=110, bbox_inches='tight', facecolor='white')
fig.savefig('par_dimer.svg', bbox_inches='tight', facecolor='white')

# SMILES (no stereochemistry) and formula, checked with RDKit
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import MolWt
def unit(first, tail, r=1):
    # r: first of the four ring-closure digits, so that nested units do not share them
    a, b, c, d = r, r+1, r+2, r+3
    head = f'OC{a}' if first else f'C{a}'
    o2 = f'O{tail}' if tail else 'O'
    return (f'{head}OC(COP(=O)(O)OP(=O)(O)OCC{b}OC(n{c}cnc{d}c(N)ncnc{d}{c})C({o2})C{b}O)C(O)C{a}O')
for name, smi in (('ADP-ribose', unit(True, '')), ('dimer', unit(True, unit(False, '', r=5)))):
    m = Chem.MolFromSmiles(smi)
    rings = sorted(len(x) for x in m.GetRingInfo().AtomRings())
    assert rings == sorted([5, 5, 5, 6]*(2 if name == 'dimer' else 1)), rings
    print(f'{name}: {CalcMolFormula(m)}, {MolWt(m):.2f} g/mol (fully protonated acid form)\n  SMILES {Chem.MolToSmiles(m)}')
