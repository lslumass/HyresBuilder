"""Attach a cyanine dye residue (PY3, DY5, RY3, RY5, DY3) to the end of a coarse-grained chain, from the bead templates
<RES>_cg.pdb written by build_templates.py.
    python label_chain.py chain.pdb labelled.pdb RY3 [RY5 ...]
    from label_chain import add_dye;  add_dye('u20.pdb', 'u20_cy3.pdb', 'RY3')
DY5 and RY3 go on the 5' end: the template's phosphate is put on the P bead of the first nucleotide and the dye
points away from that nucleotide. RY5 (3' end of RNA), DY3 (3' end of DNA) and PY3 (2' end of PAR) bring their own phosphate bead, which
is put at the bond length from C1 of the last nucleotide (RY5) or C3 of the last PAR unit (PY3), with the dye pointing
away from the chain. The result is a starting structure only: relax and minimise before running.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
END5 = ('DY5', 'RY3', 'RN5')
TEMPLATE = {'RN5': 'DY5', 'RN3': 'DY3'}                  # RNA twins use the DNA dye's bead template
ANCHOR = {'RY5': ('C1', 3.65), 'PY3': ('C3', 3.00), 'DY3': ('C1', 3.94), 'RN3': ('C1', 3.65)}       # bead of the last residue the phosphate bonds to, bond length (A)

def _read(pdb):
    head, atoms = [], []
    for l in open(pdb):
        if l.startswith(('ATOM', 'HETATM')):
            atoms.append({'name': l[12:16].strip(), 'res': l[17:21].strip(), 'chain': l[21], 'resid': int(l[22:26]),
                          'x': np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]), 'seg': l[72:76].strip()})
        elif l.startswith('REMARK'): head.append(l)
    return head, atoms

def _rot(u, v):
    """Rotation matrix that turns unit vector u into unit vector v."""
    u, v = u/np.linalg.norm(u), v/np.linalg.norm(v)
    c = float(u @ v); w = np.cross(u, v); s = np.linalg.norm(w)
    if s < 1e-8:
        if c > 0: return np.eye(3)
        p = np.cross(u, [1, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1, 0]); p /= np.linalg.norm(p)
        return 2*np.outer(p, p)-np.eye(3)
    k = w/s; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3)+s*K+(1-c)*K@K

def add_dye(pdb_in, pdb_out, *dyes):
    head, atoms = _read(pdb_in)
    for dye in dyes:
        _, tpl = _read(os.path.join(HERE, f'{TEMPLATE.get(dye, dye)}_cg.pdb'))
        names = [a['name'] for a in tpl]; X = np.array([a['x'] for a in tpl])
        pk = names.index('+P' if dye in END5 else 'P')
        own = [i for i, n in enumerate(names) if n != '+P']
        axis = X[[i for i in own if i != pk]].mean(0)-X[pk]            # phosphate -> centre of the label
        first, last = atoms[0]['resid'], atoms[-1]['resid']
        com = np.mean([a['x'] for a in atoms], 0)
        if dye in END5:
            r1 = {a['name']: a['x'] for a in atoms if a['resid'] == first}
            origin = r1['P']; out = r1['P']-r1['C1']
        else:
            bead, b0 = ANCHOR[dye]
            rl = {a['name']: a['x'] for a in atoms if a['resid'] == last}
            out = rl[bead]-com
            origin = rl[bead]+b0*out/np.linalg.norm(out)
        Y = (X-X[pk]) @ _rot(axis, out).T+origin
        new = [{'name': names[i], 'res': dye, 'chain': atoms[0]['chain'], 'seg': atoms[0]['seg'], 'x': Y[i]} for i in own]
        if dye in END5:
            for a in atoms: a['resid'] += 1
            for a in new: a['resid'] = first
            atoms = new+atoms
        else:
            for a in new: a['resid'] = last+1
            atoms = atoms+new
    with open(pdb_out, 'w') as f:
        f.writelines(head)
        for i, a in enumerate(atoms, 1):
            f.write('ATOM  %5d %-4s %-4s%1s%4d    %8.3f%8.3f%8.3f  1.00  0.00      %-4s\n' % (i, a['name'], a['res'], a['chain'], a['resid'], *a['x'], a['seg']))
        f.write('END\n')
    return len(atoms)

if __name__ == '__main__':
    print(add_dye(sys.argv[1], sys.argv[2], *sys.argv[3:]), 'beads written to', sys.argv[2])
