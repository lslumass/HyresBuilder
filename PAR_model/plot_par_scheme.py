"""Draw two units of poly(ADP-ribose): the chemical structure with the atoms of each
coarse-grained bead highlighted (top) and the bead-level scheme (bottom).
Usage: python plot_par_scheme.py   ->  par_cg_scheme.png
The 2D layout is drawn by hand; stereochemistry is not shown.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# bead id -> (bead name, site that defines its position, bead type, colour)
# Sugar and phosphate beads have new types (starting parameters from the iConRNA type in the
# legend); the adenine beads use the iConRNA adenine types RA1-RA4 directly.
BEADS = {
    2: ('P1', 'P (distal side)', 'PP1', '#E69F00'), 1: ('P2', 'P (adenosine side)', 'PP2', '#F2C14E'),
    4: ('R1', "C1''", 'PR1', '#1B4F9C'), 3: ('R2', "C4''", 'PR2', '#4FA3D9'), 5: ('R3', 'O-C-C-O centre', 'PR3', '#2A9D8F'),
    6: ('C1', "C4'", 'PC1', '#8CCFEE'), 7: ('C2', "C1'", 'PC2', '#7B68C8'), 8: ('C3', 'O-C-C-O centre', 'PC3', '#A8D8A0'),
    9: ('NA', 'centre', 'RA1', '#CC79A7'), 10: ('NB', 'centre', 'RA2', '#DDA0C4'),
    11: ('NC', 'centre', 'RA3', '#B8609A'), 12: ('ND', 'centre', 'RA4', '#E8BFD8'),
}
# bonds between beads inside one unit: two bonded triangles (no angle terms inside them),
# the diphosphate, and the adenine ring
BEAD_BONDS = [(4, 3), (4, 5), (3, 5), (3, 2), (2, 1), (1, 6), (6, 7), (6, 8), (7, 8), (7, 9),
              (9, 10), (9, 12), (10, 11), (11, 12)]
SITE = {4: "C1''", 3: "C4''", 6: "C4'", 7: "C1'", 1: 'PA', 2: 'PB'}     # beads placed on one atom
# atom name: (element, bead, x, y)
ATOMS = {
    "C1''": ('C', 4, -1.19, 0.39), "O4''": ('O', 4, 0.00, 1.25), "C4''": ('C', 3, 1.19, 0.39),
    "C3''": ('C', 5, 0.73, -1.01), "C2''": ('C', 5, -0.73, -1.01), "O3''": ('O', 5, 1.30, -2.30),
    "O2''": ('O', 5, -1.30, -2.30), "C5''": ('C', 3, 2.30, 1.20), "O5''": ('O', 2, 3.60, 1.20),
    'PB': ('P', 2, 5.00, 1.20), 'O1B': ('O', 2, 5.00, 2.60), 'O2B': ('O', 2, 5.00, -0.20), 'O3A': ('O', 2, 6.40, 1.20),
    'PA': ('P', 1, 7.80, 1.20), 'O1A': ('O', 1, 7.80, 2.60), 'O2A': ('O', 1, 7.80, -0.20), "O5'": ('O', 1, 9.20, 1.20),
    "C5'": ('C', 6, 10.50, 1.20), "C4'": ('C', 6, 11.41, 0.39), "O4'": ('O', 7, 12.60, 1.25), "C1'": ('C', 7, 13.79, 0.39),
    "C2'": ('C', 8, 13.33, -1.01), "C3'": ('C', 8, 11.87, -1.01), "O3'": ('O', 8, 11.40, -2.35), "O2'": ('O', 8, 14.30, -2.10),
    'N9': ('N', 9, 13.96, 2.17), 'C4': ('C', 9, 15.29, 2.60), 'C8': ('C', 10, 13.14, 3.30), 'N7': ('N', 10, 13.96, 4.43),
    'C5': ('C', 10, 15.29, 4.00), 'C6': ('C', 11, 16.50, 4.70), 'N6': ('N', 11, 16.50, 6.10), 'N1': ('N', 11, 17.71, 4.00),
    'C2': ('C', 12, 17.71, 2.60), 'N3': ('N', 12, 16.50, 1.90),
}
BONDS = [("C1''", "O4''", 1), ("O4''", "C4''", 1), ("C4''", "C3''", 1), ("C3''", "C2''", 1), ("C2''", "C1''", 1),
         ("C3''", "O3''", 1), ("C2''", "O2''", 1), ("C4''", "C5''", 1), ("C5''", "O5''", 1), ("O5''", 'PB', 1),
         ('PB', 'O1B', 2), ('PB', 'O2B', 1), ('PB', 'O3A', 1), ('O3A', 'PA', 1), ('PA', 'O1A', 2), ('PA', 'O2A', 1),
         ('PA', "O5'", 1), ("O5'", "C5'", 1), ("C5'", "C4'", 1), ("C4'", "O4'", 1), ("O4'", "C1'", 1), ("C1'", "C2'", 1),
         ("C2'", "C3'", 1), ("C3'", "C4'", 1), ("C3'", "O3'", 1), ("C2'", "O2'", 1), ("C1'", 'N9', 1), ('N9', 'C8', 1),
         ('C8', 'N7', 2), ('N7', 'C5', 1), ('C5', 'C4', 2), ('C4', 'N9', 1), ('C5', 'C6', 1), ('C6', 'N6', 1),
         ('C6', 'N1', 2), ('N1', 'C2', 1), ('C2', 'N3', 2), ('N3', 'C4', 1)]
LABEL = {"O3''": 'OH', "O2''": 'OH', "O3'": 'OH', 'O2B': 'O$^-$', 'O2A': 'O$^-$', 'N6': 'NH$_2$'}
OFFSET = np.array([16.8, -3.0])        # position of unit i+1 relative to unit i
NUNITS = 2

def xy(u, name):
    return np.array(ATOMS[name][2:]) + u*OFFSET

def bead_centre(u, b):
    """Centre of the atoms shaded for bead b (used to place labels in the structure panel)."""
    return np.mean([xy(u, n) for n, a in ATOMS.items() if a[1] == b], axis=0)

def bead_site(u, b):
    """Position of bead b: on its defining atom, or the centre of its atoms (R3, C3, adenine)."""
    return xy(u, SITE[b]) if b in SITE else bead_centre(u, b)

def main():
    fig, axes = plt.subplots(2, 1, figsize=(19, 16.2), gridspec_kw={'hspace': 0.08, 'height_ratios': [16.0, 19.3]})
    xmin, xmax, ymin, ymax = -5.2, 36.0, -8.3, 7.7
    for ax, (lo, hi) in zip(axes, ((-8.3, 7.7), (-11.9, 7.7))):
        ax.set_xlim(xmin, xmax); ax.set_ylim(lo, hi); ax.set_aspect('equal'); ax.axis('off')

    # ------------------------------------------------------------------ chemical structure
    ax = axes[0]
    ax.set_title('Poly(ADP-ribose): two repeat units, joined by a ribose(1″)→ribose(2′) glycosidic bond', fontsize=17)
    for u in range(NUNITS):
        # coloured background for each bead
        for a, b, order in BONDS:
            if ATOMS[a][1] == ATOMS[b][1]:
                p, q = xy(u, a), xy(u, b)
                ax.plot([p[0], q[0]], [p[1], q[1]], color=BEADS[ATOMS[a][1]][3], lw=24, solid_capstyle='round', zorder=1)
        for n, a in ATOMS.items():
            ax.add_patch(Circle(xy(u, n), 0.50, fc=BEADS[a[1]][3], ec='none', zorder=1))
        # bonds
        for a, b, order in BONDS:
            p, q = xy(u, a), xy(u, b)
            if order == 2:
                d = q-p; nrm = np.array([-d[1], d[0]])/np.linalg.norm(d)*0.11
                for s in (-1, 1):
                    ax.plot([p[0]+s*nrm[0], q[0]+s*nrm[0]], [p[1]+s*nrm[1], q[1]+s*nrm[1]], color='black', lw=1.6, zorder=2)
            else:
                ax.plot([p[0], q[0]], [p[1], q[1]], color='black', lw=1.6, zorder=2)
        # atom labels (carbons are bare vertices)
        for n, a in ATOMS.items():
            if a[0] == 'C':
                continue
            text = LABEL.get(n, a[0])
            if n == "O2'" and u == NUNITS-1:
                text = 'OH'
            colour = {'O': '#C0392B', 'N': '#1F4E9E', 'P': '#7D4E00'}[a[0]]
            ax.text(*xy(u, n), text, fontsize=12.5, color=colour, ha='center', va='center', zorder=4, weight='bold',
                    bbox=dict(boxstyle='circle,pad=0.12', fc=BEADS[a[1]][3], ec='none'))
        # bead names next to their atoms
        place = {1: (0.0, 2.55), 2: (0.0, 2.55), 3: (0.75, 1.15), 4: (-1.0, 1.25), 5: (0.0, -2.05), 6: (-0.55, 1.2),
                 7: (1.15, 0.05), 8: (-0.2, -2.1), 9: (-1.55, -0.55), 10: (-1.75, 0.55), 11: (1.75, 1.2), 12: (1.55, -0.75)}
        for b in BEADS:
            c = bead_centre(u, b) + np.array(place[b])
            ax.text(c[0], c[1], BEADS[b][0], fontsize=13, weight='bold', ha='center', va='center', zorder=5)
    # inter-unit bond and chain ends
    for u in range(NUNITS-1):
        p, q = xy(u, "O2'"), xy(u+1, "C1''")
        ax.plot([p[0], q[0]], [p[1], q[1]], color='#D62728', lw=3.2, zorder=3)
    p = xy(0, "C1''"); e = p + np.array([-1.35, 0.55])
    ax.plot([p[0], e[0]], [p[1], e[1]], color='black', lw=1.6, zorder=2)
    ax.text(e[0]-0.15, e[1], 'O–protein\n(or OH)', fontsize=12, ha='right', va='center', color='#C0392B')
    ax.annotate('branch point\n(2″-OH)', xy=xy(0, "O2''")+np.array([-0.45, -0.1]), xytext=(xy(0, "O2''")[0]-2.9, xy(0, "O2''")[1]-1.3), fontsize=11, ha='center', va='center', style='italic', color='#555555', arrowprops=dict(arrowstyle='->', color='#777777'))
    ax.text(xy(1, "O2'")[0]+0.6, xy(1, "O2'")[1]-0.75, '2′-OH: next unit\nattaches here', fontsize=11, ha='left', va='center', style='italic', color='#555555')
    for u, label in ((0, 'unit i'), (1, 'unit i+1')):
        c = u*OFFSET
        ax.text(c[0]+7.0, c[1]+4.6, label, fontsize=15, ha='center', style='italic')
        for x, name in ((0.0, 'distal ribose'), (6.4, 'diphosphate'), (12.6, 'adenosine ribose'), (15.4, 'adenine')):
            y = c[1] + (-4.55 if name != 'adenine' else 7.0)
            if name == 'diphosphate': y = c[1]-1.25
            ax.text(c[0]+x, y, name, fontsize=11.5, ha='center', color='#333333')

    # ------------------------------------------------------------------ bead-level scheme
    ax = axes[1]
    ax.set_title('Coarse-grained scheme: 12 beads per unit, charge −2 per unit', fontsize=17)
    R = 0.78
    spread = 1.0
    pos = {(u, b): bead_site(u, b)*spread for u in range(NUNITS) for b in BEADS}
    for u in range(NUNITS):
        for a, b in BEAD_BONDS:
            p, q = pos[(u, a)], pos[(u, b)]
            ax.plot([p[0], q[0]], [p[1], q[1]], color='#444444', lw=3.2, zorder=1)
    for u in range(NUNITS-1):
        p, q = pos[(u, 8)], pos[(u+1, 4)]
        ax.plot([p[0], q[0]], [p[1], q[1]], color='#D62728', lw=5.5, zorder=1)
        mid = (p+q)/2
        ax.annotate('bond between units:\nC3 (unit i) – R1 (unit i+1)', xy=mid, xytext=(mid[0]-4.6, mid[1]-3.0), fontsize=13,
                    color='#D62728', ha='center', arrowprops=dict(arrowstyle='->', color='#D62728', lw=1.8))
    for (u, b), c in pos.items():
        name, site, typ, col = BEADS[b]
        ax.add_patch(Circle(c, R, fc=col, ec='black', lw=1.6, zorder=2))
        ink = 'white' if col in ('#1B4F9C', '#7B68C8', '#2A9D8F', '#B8609A', '#4FA3D9') else 'black'
        ax.text(c[0], c[1]+0.17, name, fontsize=13, weight='bold', ha='center', va='center', zorder=3, color=ink)
        ax.text(c[0], c[1]-0.33, typ, fontsize=8.5, ha='center', va='center', zorder=3, color=ink)
        if b in (1, 2):
            ax.text(c[0], c[1]+1.25, '−1', fontsize=15, weight='bold', color='#B22222', ha='center', va='center', zorder=4)
    p = pos[(0, 4)]
    ax.annotate('1″ end\n(protein side)', xy=p+np.array([-R, 0.1]), xytext=(p[0]-3.3, p[1]+1.6), fontsize=12, ha='center',
                arrowprops=dict(arrowstyle='->', color='#555555'), color='#333333')
    p = pos[(NUNITS-1, 8)]
    ax.annotate('2′ end\n(chain grows here)', xy=p+np.array([R*0.6, -R*0.7]), xytext=(p[0]+3.2, p[1]-2.2), fontsize=12, ha='center',
                arrowprops=dict(arrowstyle='->', color='#555555'), color='#333333')
    p = pos[(0, 5)]
    ax.annotate('branch would bond\nR3 – R1 (other chain)', xy=p+np.array([-R*0.5, -R*0.8]), xytext=(p[0]-3.4, p[1]-2.3), fontsize=11, ha='center',
                arrowprops=dict(arrowstyle='->', color='#555555'), color='#555555', style='italic')
    leg = [('#E69F00', 'P1, P2: types PP1, PP2, on the P atoms, −1 each (start from RP)'),
           ('#1B4F9C', 'R1: type PR1, on C1″, acetal carbon with two O (start from RS2)'),
           ('#4FA3D9', 'R2: type PR2, on C4″ (start from RS1)'),
           ('#2A9D8F', 'R3: type PR3, centre of O–C–C–O, free 2″,3″-diol (no RNA equivalent)'),
           ('#8CCFEE', 'C1: type PC1, on C4′ (start from RS1)'),
           ('#7B68C8', 'C2: type PC2, on C1′, carries adenine (start from RS2)'),
           ('#A8D8A0', 'C3: type PC3, centre of O–C–C–O, 2′-O is the link (no RNA equivalent)'),
           ('#CC79A7', 'NA, NB, NC, ND: types RA1, RA2, RA3, RA4 (the iConRNA adenine types)')]
    for k, (col, text) in enumerate(leg):
        x0, y0 = (-4.3, -7.0-k*0.95) if k < 4 else (15.0, -7.0-(k-4)*0.95)
        ax.add_patch(Circle((x0, y0), 0.34, fc=col, ec='black', lw=1.2))
        ax.text(x0+0.7, y0, text, fontsize=12.5, va='center')
    ax.text(-4.6, -11.25, 'Ribose beads form bonded triangles (R1–R2–R3, C1–C2–C3) with no angle terms inside them.',
            fontsize=12, style='italic', color='#444444', va='center')
    fig.savefig('par_cg_scheme.png', dpi=105, bbox_inches='tight', facecolor='white')
    n_heavy = len(ATOMS)
    print('heavy atoms per unit', n_heavy, '| atoms per bead:', {BEADS[b][0]: sum(1 for a in ATOMS.values() if a[1] == b) for b in BEADS})


if __name__ == '__main__':
    main()
