"""Guess the bonded terms of the flexible arms of PY3, DY5, RY3 and RY5 from the RDKit conformer ensembles
written by build_templates.py (bead positions, chromophore fixed).   python guess_params.py
b0 and theta0 are the ensemble means. The force constants follow the spread, K = RT/(2 sigma^2), limited to the
range of the fitted arms of the existing dyes in param_adducts.inp (bonds 2-15 kcal/mol/A^2, angles 1-5 kcal/mol/rad^2).
Angles are for the restricted-bending form used by HyresBuilder, so K is multiplied by sin^2(theta0).
Types that several residues share are averaged. Terms that already exist in the force-field files are not written.
"""
import os, json, glob, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FF = os.path.join(HERE, '..', '..', 'HyresBuilder', 'forcefield')
RT = 0.0019872*300
TYPES = {}
cur = None
for l in open(os.path.join(FF, 'top_adducts.inp')):
    t = l.split('!')[0].split()
    if t[:1] == ['RESI']: cur = t[1]; TYPES[cur] = {}
    elif t[:1] == ['ATOM'] and cur: TYPES[cur][t[1]] = t[2]
NEXT_P = {'DY5': 'DP', 'RY3': 'RP'}
TERMS = {
    'PY3': [('NC', 'A09'), ('A09', 'A10'), ('A10', 'A11'), ('A11', 'A12'), ('A12', 'A13'),
            ('NB', 'NC', 'A09'), ('ND', 'NC', 'A09'), ('NC', 'A09', 'A10'), ('A09', 'A10', 'A11'), ('A10', 'A11', 'A12'),
            ('A11', 'A12', 'A13'), ('A12', 'A13', 'A15'), ('A12', 'A13', 'A14')],
    'DY5': [('A01', '+P'), ('A01', 'A02'), ('A02', 'A01', '+P'), ('A01', 'A02', 'A04'), ('A01', 'A02', 'A03')],
    'RY3': [('A01', '+P'), ('A01', 'A02'), ('A02', 'A03'), ('A03', 'A04'), ('A04', 'A05'),
            ('A02', 'A01', '+P'), ('A01', 'A02', 'A03'), ('A02', 'A03', 'A04'), ('A03', 'A04', 'A05'), ('A04', 'A05', 'A07'), ('A04', 'A05', 'A06')],
    'DY3': [('P', 'A02'), ('A02', 'A03'), ('A09', 'A14'), ('A14', 'A15'), ('A15', 'A16'),
            ('P', 'A02', 'A03'), ('A02', 'A03', 'A05'), ('A02', 'A03', 'A04'), ('A14', 'A09', 'A11'), ('A14', 'A09', 'A10'),
            ('A09', 'A14', 'A15'), ('A14', 'A15', 'A16')],
    'RY5': [('P', 'A02'), ('A02', 'A03'), ('A03', 'A04'), ('A04', 'A05'), ('A05', 'A06'),
            ('P', 'A02', 'A03'), ('A02', 'A03', 'A04'), ('A03', 'A04', 'A05'), ('A04', 'A05', 'A06'), ('A05', 'A06', 'A08'), ('A05', 'A06', 'A07')],
}
# bonded type tuples already defined in the package files (never overwrite them)
existing = set()
for f in glob.glob(os.path.join(FF, 'param_*.inp')):
    if os.path.basename(f) in ('param_RNA.inp', 'param_hyres_GPU.inp', 'param_atp.inp', 'param_rG4s.inp'): continue
    sec = None
    for l in open(f):
        t = l.split('!')[0].split()
        if not t: continue
        if t[0] in ('BOND', 'BONDS'): sec = 2
        elif t[0] in ('THETAS', 'ANGLE', 'ANGLES'): sec = 3
        elif t[0] in ('PHI', 'DIHEDRALS', 'IMPHI', 'NONBONDED', 'NBFIX', 'END', 'CMAP'): sec = None
        elif sec and len(t) >= sec+2:
            k = tuple(x.upper() for x in t[:sec]); existing.add((k, f)); 
ex = {}
for k, f in existing: ex.setdefault(min(k, k[::-1]), []).append(os.path.basename(f))
info = json.load(open(os.path.join(HERE, 'ensemble.json')))
stat = {}
for res, terms in TERMS.items():
    cg = np.load(os.path.join(HERE, f'{res}_ensemble.npy')).astype(float); names = info[res]['beads']
    x = {n: cg[:, i] for i, n in enumerate(names)}
    ty = dict(TYPES[res]); ty['+P'] = NEXT_P.get(res)
    for t in terms:
        if len(t) == 2:
            v = np.linalg.norm(x[t[0]]-x[t[1]], axis=1)
        else:
            a, b = x[t[0]]-x[t[1]], x[t[2]]-x[t[1]]
            v = np.degrees(np.arccos(np.clip((a*b).sum(1)/np.linalg.norm(a, axis=1)/np.linalg.norm(b, axis=1), -1, 1)))
        key = tuple(ty[n] for n in t); key = min(key, key[::-1])
        stat.setdefault(key, []).append((res, t, v.mean(), v.std()))
bonds, angles = [], []
for key, rows in stat.items():
    mean = np.mean([r[2] for r in rows]); sd = np.sqrt(np.mean([r[3]**2 for r in rows]))
    where = '; '.join(f"{r[0]} {'-'.join(r[1])} {r[2]:.2f}+-{r[3]:.2f}" for r in rows)
    if key in ex:
        print(f"exists in {','.join(sorted(set(ex[key])))}: {' '.join(key)}   (ensemble {where})"); continue
    if len(key) == 2:
        k = float(np.clip(RT/(2*sd**2), 2.0, 15.0))
        bonds.append(f"{key[0]:<5s} {key[1]:<5s} {k:7.2f}   {mean:6.3f}  ! {where}")
    else:
        k = float(np.clip(RT/(2*np.radians(sd)**2)*np.sin(np.radians(mean))**2, 1.0, 5.0))
        angles.append(f"{key[0]:<5s} {key[1]:<5s} {key[2]:<5s} {k:7.2f}   {mean:6.1f}  ! {where}")
print('\nBOND'); print('\n'.join(bonds)); print('\nTHETAS'); print('\n'.join(angles))
json.dump({'bonds': bonds, 'angles': angles}, open(os.path.join(HERE, 'guess.json'), 'w'), indent=1)
