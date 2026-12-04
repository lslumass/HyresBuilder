"""
Small test of the HyRes protein model: one peptide with all 20 amino acids.
  1 build the peptide and its PSF, compare every residue (atom names, types, charges, bonds) with the topology file
  2 build the system with utils.setup and compare the bonded terms with a system built from the protein files only
  3 short simulation, then compare bonds, angles and impropers with their parameters,
    and check chirality, peptide bonds, bead overlaps, phi/psi and chain size

usage: python check_all_residues.py [-t ns (default 20)] [-g gpu_id]      (writes into ./all_residues/)
exit code 1 when a check fails
"""
import os, io, re, argparse, contextlib, warnings
warnings.filterwarnings('ignore')
import numpy as np
from openmm import HarmonicBondForce, HarmonicAngleForce, CustomAngleForce, CustomTorsionForce, XmlSerializer
from openmm.app import CharmmPsfFile, CharmmParameterSet, CutoffNonPeriodic, HBonds, DCDReporter
from openmm.unit import picoseconds, picosecond, atmosphere, nanometer, kilojoule_per_mole, radian
from HyresBuilder import utils, GenPsf
from HyresBuilder.utils import load_ff
from HyresBuilder.PeptideBuilder import build_peptide

ap = argparse.ArgumentParser()
ap.add_argument('-t', '--time', type=float, default=20.0, help='simulation length in ns')
ap.add_argument('-g', '--gpu', default='0')
a = ap.parse_args()

SEQ = 'GACDEFGHIKLMNPQRSTVWYG'           # all 20 amino acids, Gly at both ends
THREE = dict(zip('ACDEFGHIKLMNPQRSTVWY', 'ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR'.split()))
TEMP = 298.0
fails = []
def check(ok, text):
    print(('  ok    ' if ok else '  FAIL  ') + text)
    if not ok: fails.append(text)

os.makedirs('all_residues', exist_ok=True); os.chdir('all_residues')
quiet = lambda: contextlib.redirect_stdout(io.StringIO())

# ---- 1 build, and compare the PSF with the topology file
print(f'1 peptide {SEQ} ({len(SEQ)} residues)')
np.random.seed(1)
with quiet():
    build_peptide('conf', SEQ, check_clash=True)
    GenPsf.genpsf('conf.pdb', 'conf.psf')
top_file, par_file = load_ff('Protein')
resi = {}                                  # topology file: residue -> atoms {name: (type, charge)}, bonds inside the residue
for l in open(top_file):
    f = l.split('!')[0].split()
    if not f: continue
    if f[0] in ('RESI', 'PRES'): cur = resi.setdefault(f[1], {'atoms': {}, 'bonds': set()}) if f[0] == 'RESI' else None
    elif f[0] == 'ATOM' and cur is not None: cur['atoms'][f[1]] = (f[2], float(f[3]))
    elif f[0] in ('BOND', 'DOUB') and cur is not None:
        for x, y in zip(f[1::2], f[2::2]):
            if x[0] not in '+-' and y[0] not in '+-': cur['bonds'].add(frozenset((x, y)))
psf = CharmmPsfFile('conf.psf')
atoms = list(psf.topology.atoms()); residues = list(psf.topology.residues())
check([r.name for r in residues] == [THREE[s] for s in SEQ], 'residue names follow the sequence')
ptype = [x.attype for x in psf.atom_list]; pchg = [x.charge for x in psf.atom_list]
bonds_psf = {frozenset((b[0].index, b[1].index)) for b in psf.topology.bonds()}
bad = []; retyped = []
for i, r in enumerate(residues):
    ref = resi[r.name]; at = {x.name: x for x in r.atoms()}
    if set(at) != set(ref['atoms']): bad.append(f'{r.name}{r.id} atoms {sorted(set(at) ^ set(ref["atoms"]))}'); continue
    for n, x in at.items():                # the charged bead of Asp, Glu, Lys, Arg gets its own type (Q..) in the PSF
        if ptype[x.index] != ref['atoms'][n][0]:
            if pchg[x.index] != 0 and ptype[x.index].startswith('Q'): retyped.append(f'{r.name} {n} {ref["atoms"][n][0]}->{ptype[x.index]}')
            else: bad.append(f'{r.name}{r.id} {n} type {ptype[x.index]} (topology {ref["atoms"][n][0]})')
    inner = {frozenset((x.name, y.name)) for x in at.values() for y in at.values() if x.index < y.index and frozenset((x.index, y.index)) in bonds_psf}
    if inner != ref['bonds']: bad.append(f'{r.name}{r.id} bonds {[tuple(b) for b in inner ^ ref["bonds"]]}')
    q, qref = sum(pchg[x.index] for x in at.values()), sum(c for _, c in ref['atoms'].values())
    term = (i == 0) or (i == len(residues) - 1)
    if not term and abs(q - qref) > 1e-4 and r.name != 'HIS': bad.append(f'{r.name}{r.id} charge {q:+.2f} (topology {qref:+.2f})')
check(not bad, 'atoms, atom types, charges and bonds of every residue as in the topology file' + (': ' + '; '.join(bad) if bad else ''))
print('          charged beads with their own type: ' + ', '.join(retyped))
pep = [frozenset((next(x.index for x in residues[i].atoms() if x.name == 'C'), next(x.index for x in residues[i + 1].atoms() if x.name == 'N'))) for i in range(len(residues) - 1)]
check(all(b in bonds_psf for b in pep) and len(bonds_psf) == sum(len(resi[r.name]['bonds']) for r in residues) + len(pep),
      f'{len(pep)} peptide bonds, no other bond between residues ({len(bonds_psf)} bonds in total)')

# ---- 2 system from utils.setup against the protein files alone
print('2 system from utils.setup')
params = argparse.Namespace(pdb='conf.pdb', psf='conf.psf', out='system', temp=TEMP, box=None, salt=150.0, ens='non', Mg=0.0, custom=None,
                            dt=0.0001*picoseconds, pressure=1*atmosphere, friction=0.1/picosecond, er_ref=60.0, gpu_id=a.gpu, lmd=0)
buf = io.StringIO()
with contextlib.redirect_stdout(buf): system, sim = utils.setup(params)
print('  ' + ([l for l in buf.getvalue().splitlines() if l.startswith('optional force fields')] or ['?'])[0])
def bonded_xml(s):
    x = re.sub(r' forceGroup="\d+"', '', XmlSerializer.serialize(s))
    return '\n'.join(f for f in re.split(r'(?=<Force )', x) if re.match(r'<Force [^>]*type="(HarmonicBondForce|PeriodicTorsionForce|CustomTorsionForce|CMAPTorsionForce)"', f))
own = CharmmPsfFile('conf.psf').createSystem(CharmmParameterSet(top_file, par_file), nonbondedMethod=CutoffNonPeriodic, constraints=HBonds)
check(bonded_xml(system) == bonded_xml(own), 'bonds, dihedrals, impropers and CMAP identical to a system built from the protein files only')
kj = kilojoule_per_mole
B = [f.getBondParameters(i) for f in system.getForces() if isinstance(f, HarmonicBondForce) for i in range(f.getNumBonds())]
B = [(i, j, r.value_in_unit(nanometer) * 10, k.value_in_unit(kj / nanometer**2)) for i, j, r, k in B]
C = [system.getConstraintParameters(i) for i in range(system.getNumConstraints())]
C = [(i, j, r.value_in_unit(nanometer) * 10) for i, j, r in C]
# angles: utils.setup replaces the harmonic angles by ReB angles (parameters theta0, kt, kReB) with the same theta0 and force constant
A0 = [f.getAngleParameters(i) for f in own.getForces() if isinstance(f, HarmonicAngleForce) for i in range(f.getNumAngles())]
A0 = sorted((i, j, k, round(np.degrees(t.value_in_unit(radian)), 3), round(kk.value_in_unit(kj / radian**2), 3)) for i, j, k, t, kk in A0)
A = [f.getAngleParameters(i) for f in system.getForces() if isinstance(f, CustomAngleForce) for i in range(f.getNumAngles())]
A = sorted((i, j, k, round(np.degrees(p[0]), 3), round(p[1], 3)) for i, j, k, p in A)
check(A == A0 and not any(isinstance(f, HarmonicAngleForce) and f.getNumAngles() for f in system.getForces()), f'{len(A)} ReB angles with the equilibrium angle and force constant of the parameter file')
I = []                                    # harmonic impropers (CustomTorsionForce, parameters k and theta0)
for f in system.getForces():
    if isinstance(f, CustomTorsionForce) and f.getNumPerTorsionParameters() == 2:
        I += [(p[0], p[1], p[2], p[3], np.degrees(p[4][1]), p[4][0]) for p in (f.getTorsionParameters(i) for i in range(f.getNumTorsions()))]
covered = {frozenset(b[:2]) for b in B} | {frozenset(c[:2]) for c in C}
check(covered >= bonds_psf, f'every bond of the PSF has a bond term or a constraint ({len(B)} bond terms, {len(C)} constraints)')
check(all(b[3] > 0 for b in B), 'no bond with zero force constant')
print(f'  {len(I)} harmonic impropers')

# ---- 3 simulation
nsteps = int(a.time * 1000 / 0.008); nout = max(1, nsteps // 2000)
print(f'3 simulation: minimise, 10,000 steps at 0.1 fs, {a.time:g} ns at 8 fs, {TEMP:g} K')
sim.minimizeEnergy(maxIterations=50000, tolerance=0.01); sim.step(10000)
sim.integrator.setStepSize(0.008 * picoseconds)
sim.reporters.append(DCDReporter('system.dcd', nout))
X = []
for n in range(nsteps // nout):
    sim.step(nout)
    st = sim.context.getState(getPositions=True, getEnergy=True)
    X.append(st.getPositions(asNumpy=True).value_in_unit(nanometer) * 10)
X = np.array(X); skip = len(X) // 10; X = X[skip:]                 # A; first 10% left out
check(np.isfinite(X).all(), f'no NaN ({len(X)} frames analysed)')
lab = lambda *ix: f'{atoms[ix[0]].residue.name}{atoms[ix[0]].residue.id} ' + '-'.join(atoms[i].name for i in ix)
kT = 0.0083145 * TEMP
def dist(i, j): return np.linalg.norm(X[:, i] - X[:, j], axis=1)
def angle(i, j, k):
    u, v = X[:, i] - X[:, j], X[:, k] - X[:, j]
    return np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1)))
def dihedral(i, j, k, l):
    b0, b1, b2 = X[:, i] - X[:, j], X[:, k] - X[:, j], X[:, l] - X[:, k]
    b1n = b1 / np.linalg.norm(b1, axis=1)[:, None]
    v, w = b0 - (b0 * b1n).sum(1)[:, None] * b1n, b2 - (b2 * b1n).sum(1)[:, None] * b1n
    return np.degrees(np.arctan2((np.cross(b1n, v) * w).sum(1), (v * w).sum(1)))
wrap = lambda d: (d + 180) % 360 - 180

def table(title, rows, unit, limit):
    """rows: label, parameter, mean, std; fails when |mean - parameter| > limit"""
    d = np.array([abs(r[2] - r[1]) for r in rows]); w = np.argsort(-d)[:5]
    check(d.max() <= limit, f'{title}: {len(rows)} terms, mean deviation from the parameter {d.mean():.2f} {unit}, largest {d.max():.2f} {unit} (limit {limit:g})')
    for k in w: print(f'          {rows[k][0]:22s} parameter {rows[k][1]:8.2f}  simulation {rows[k][2]:8.2f} +- {rows[k][3]:.2f}')
rows = []
for i, j, r0, k in B:
    d = dist(i, j); rows.append((lab(i, j), r0, d.mean(), d.std()))
table('bond lengths', rows, 'A', 0.10)
for res in sorted(set(THREE.values())):                              # side chain of every residue type
    r = next(x for x in residues[1:-1] if x.name == res) if res != 'GLY' else None
    if r is None: continue
    mine = [(l, p, m, s) for (l, p, m, s) in rows if l.startswith(f'{r.name}{r.id} ') and not set(l.split()[1].split('-')) <= {'N', 'CA', 'C', 'O', 'H'}]
    print(f'          {res}: ' + ', '.join(f'{l.split()[1]} {m:.2f} ({p:.2f})' for l, p, m, s in mine))
rows = [(lab(i, j), r0, dist(i, j).mean(), dist(i, j).std()) for i, j, r0 in C]
if rows: table('constrained bonds', rows, 'A', 0.01)
rows = []
for i, j, k, t0, kk in A:
    if kk == 0: continue
    t = angle(i, j, k); rows.append((lab(i, j, k), t0, t.mean(), t.std()))
table('angles', rows, 'deg', 10.0)
rows = []
for i, j, k, l, t0, kk in I:
    if kk == 0: continue
    t = wrap(dihedral(i, j, k, l) - t0); rows.append((lab(i, j, k, l), t0, t0 + t.mean(), t.std()))
table('impropers', rows, 'deg', 10.0)

# chirality: L amino acids, CB on the same side of the N-CA-C plane in every frame
name = lambda r, n: next((x.index for x in r.atoms() if x.name == n), None)
vol = []
for r in residues:
    n, ca, c, cb = (name(r, x) for x in ('N', 'CA', 'C', 'CB'))
    if cb is None: continue
    v = np.einsum('ij,ij->i', np.cross(X[:, n] - X[:, ca], X[:, c] - X[:, ca]), X[:, cb] - X[:, ca]); vol.append((f'{r.name}{r.id}', v))
check(all((v > 0).all() for _, v in vol), f'L chirality at CA for all {len(vol)} residues with a side chain, in every frame'
      + ''.join(f' [{l}: {100 * (v <= 0).mean():.1f}% inverted]' for l, v in vol if (v <= 0).any()))
# peptide bonds: omega = CA-C-N-CA
om = np.array([wrap(dihedral(name(residues[i], 'CA'), name(residues[i], 'C'), name(residues[i + 1], 'N'), name(residues[i + 1], 'CA')) - 180) for i in range(len(residues) - 1)])
cis = (abs(om) > 90).mean(1); prepro = np.array([residues[i + 1].name == 'PRO' for i in range(len(residues) - 1)])
check(cis[~prepro].max() == 0, f'all peptide bonds not before proline trans in every frame (omega {180 + om[~prepro].mean():.1f} +- {om[~prepro].std():.1f} deg)'
      + ''.join(f' [{residues[i].name}{residues[i].id}-{residues[i + 1].name}{residues[i + 1].id}: {100 * c:.1f}% cis]' for i, c in enumerate(cis) if c > 0 and not prepro[i]))
# before proline the omega barrier is lower in HyRes (2.75 instead of 9.0 kcal/mol), so cis is reachable, as in experiment (about 5-10% cis)
for i in np.where(prepro)[0]:
    check(cis[i] < 0.3, f'peptide bond {residues[i].name}{residues[i].id}-PRO{residues[i + 1].id}: {100 * cis[i]:.0f}% cis (cis is allowed before proline; limit 30%)')
# overlaps: beads separated by more than three bonds
nb = {i: set() for i in range(len(atoms))}
for b in bonds_psf:
    i, j = tuple(b); nb[i].add(j); nb[j].add(i)
close = np.zeros((len(atoms), len(atoms)), bool)
for i in nb:
    seen = {i}; front = {i}
    for _ in range(3):
        front = {k for j in front for k in nb[j]} - seen; seen |= front
    close[i, list(seen)] = True
heavy = np.array([x.name != 'H' for x in atoms]); iu = np.triu_indices(len(atoms), 1); m = ~close[iu] & heavy[iu[0]] & heavy[iu[1]]
# the LJ energy of the closest contact tells whether it is an overlap (beads are soft: small epsilon)
ffp = CharmmParameterSet(top_file, par_file); ty = [ffp.atom_types_str[t] for t in ptype]
def lj(i, j, d):
    nbf = ffp.nbfix_types.get((ptype[i], ptype[j])) or ffp.nbfix_types.get((ptype[j], ptype[i]))
    eps, rm = (abs(nbf[0]), nbf[1]) if nbf else (np.sqrt(abs(ty[i].epsilon * ty[j].epsilon)), ty[i].rmin + ty[j].rmin)
    return eps * ((rm / d)**12 - 2 * (rm / d)**6), rm
pi, pj = iu[0][m], iu[1][m]; emax = -np.inf
for f in X[::5]:
    d = np.linalg.norm(f[pi] - f[pj], axis=1)
    for k in np.argsort(d)[:20]:
        e, rm = lj(pi[k], pj[k], d[k])
        if e > emax: emax = e; worst = (pi[k], pj[k], d[k], rm)
check(emax < 5.0, f'no overlap of beads more than three bonds apart: highest LJ energy of a pair {emax:.1f} kcal/mol '
      f'({lab(worst[0])} ... {lab(worst[1])} at {worst[2]:.2f} A, Rmin {worst[3]:.2f} A; limit 5)')

# conformation
phi = np.array([dihedral(name(residues[i - 1], 'C'), name(residues[i], 'N'), name(residues[i], 'CA'), name(residues[i], 'C')) for i in range(1, len(residues) - 1)])
psi = np.array([dihedral(name(residues[i], 'N'), name(residues[i], 'CA'), name(residues[i], 'C'), name(residues[i + 1], 'N')) for i in range(1, len(residues) - 1)])
print('  phi/psi (deg, circular mean) and fraction of frames with phi < 0, alpha (-160<phi<-20, -120<psi<50), beta/PPII (phi<-20, psi>50 or psi<-120):')
cm = lambda x: np.degrees(np.arctan2(np.sin(np.radians(x)).mean(), np.cos(np.radians(x)).mean()))
left = []
for k, r in enumerate(residues[1:-1]):
    p, s = phi[k], psi[k]; al = ((p > -160) & (p < -20) & (s > -120) & (s < 50)).mean(); be = ((p < -20) & ((s >= 50) | (s <= -120))).mean()
    print(f'          {r.name}{r.id:>3s}  phi {cm(p):7.1f}  psi {cm(s):7.1f}   phi<0 {(p < 0).mean():.2f}  alpha {al:.2f}  beta/PPII {be:.2f}')
    if r.name != 'GLY': left.append((p < 0).mean())
check(min(left) > 0.8, f'non-glycine residues stay at negative phi (lowest fraction {min(left):.2f})')
check((phi[[r.name == 'PRO' for r in residues[1:-1]]] < 0).all() and abs(cm(phi[[r.name == 'PRO' for r in residues[1:-1]]]) + 65) < 25, 'proline phi near -65 deg')
mass = np.array([system.getParticleMass(i)._value for i in range(len(atoms))])
com = (X * mass[None, :, None]).sum(1) / mass.sum(); rg = np.sqrt((((X - com[:, None])**2).sum(2) * mass).sum(1) / mass.sum())
ca = [name(r, 'CA') for r in residues]; ree = np.linalg.norm(X[:, ca[0]] - X[:, ca[-1]], axis=1)
caca = np.array([dist(ca[i], ca[i + 1]) for i in range(len(ca) - 1)])
check(abs(caca.mean() - 3.8) < 0.1, f'CA-CA distance of neighbours {caca.mean():.2f} +- {caca.std():.2f} A (3.8 for trans peptide bonds)')
N = len(SEQ)
check(0.6 * 2.0 * N**0.5 < rg.mean() < 1.5 * 2.0 * N**0.59, f'Rg {rg.mean():.1f} +- {rg.std():.1f} A, end-to-end {ree.mean():.1f} A (disordered chain of {N} residues: about {2.0 * N**0.5:.0f}-{2.0 * N**0.59:.0f} A)')
try:
    import mdtraj as md
    t = md.load('system.dcd', top='conf.pdb')[skip:]; ss = md.compute_dssp(t, simplified=True)
    print(f'  DSSP: helix {(ss == "H").mean():.2f}, strand {(ss == "E").mean():.2f}, coil {(ss == "C").mean():.2f}')
except Exception as e: print('  DSSP skipped:', str(e)[:80])

print('\nRESULT: ' + ('all checks passed' if not fails else f'{len(fails)} check(s) FAILED'))
for f in fails: print('  - ' + f)
raise SystemExit(1 if fails else 0)
