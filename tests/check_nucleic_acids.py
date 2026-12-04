"""
Small test of the iConRNA and iConDNA models: one single strand each, with all four bases.
  1 build the strand and its PSF, compare every residue (atom names, types, charges, bonds) with the topology file
  2 build the system (RNA: utils.setup; DNA: utils.iConDNA_setup) and compare the bonded terms
    with a system built from the RNA or DNA files only
  3 short simulation, then compare bonds, angles and impropers with their parameters,
    and check bead overlaps, backbone spacing, base stacking and chain size

usage: python check_nucleic_acids.py [-t ns (default 20)] [-g gpu_id]      (writes into ./nucleic_acids/)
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
from HyresBuilder.iConBuilder import build_rna, build_dna

ap = argparse.ArgumentParser()
ap.add_argument('-t', '--time', type=float, default=20.0, help='simulation length in ns')
ap.add_argument('-g', '--gpu', default='0')
a = ap.parse_args()
TEMP = 298.0
RESI = {'A': 'ADE', 'G': 'GUA', 'C': 'CYT', 'U': 'URA'}        # PSF residue name -> name in the RNA topology file
fails = []
def check(ok, text):
    print(('  ok    ' if ok else '  FAIL  ') + text)
    if not ok: fails.append(f'{TAG}: {text}')
quiet = lambda: contextlib.redirect_stdout(io.StringIO())
kj = kilojoule_per_mole

def bonded_xml(s, angles=True):
    x = re.sub(r' forceGroup="\d+"', '', XmlSerializer.serialize(s))
    keep = 'HarmonicBondForce|PeriodicTorsionForce|CustomTorsionForce|CMAPTorsionForce' + ('|HarmonicAngleForce' if angles else '')
    return '\n'.join(f for f in re.split(r'(?=<Force )', x) if re.match(rf'<Force [^>]*type="({keep})"', f))
def harmonic_angles(s):
    A = [f.getAngleParameters(i) for f in s.getForces() if isinstance(f, HarmonicAngleForce) for i in range(f.getNumAngles())]
    return sorted((i, j, k, round(np.degrees(t.value_in_unit(radian)), 3), round(kk.value_in_unit(kj / radian**2), 3)) for i, j, k, t, kk in A)
def reb_angles(s):              # ReB angles of utils.setup: parameters theta0, kt, kReB
    A = [f.getAngleParameters(i) for f in s.getForces() if isinstance(f, CustomAngleForce) for i in range(f.getNumAngles())]
    return sorted((i, j, k, round(np.degrees(p[0]), 3), round(p[1], 3)) for i, j, k, p in A)

def run(kind, seq, setups):
    global TAG
    TAG = kind
    os.makedirs(kind, exist_ok=True); os.chdir(kind)
    # ---- 1 build, and compare the PSF with the topology file
    print(f'\n===== {kind} {seq} ({len(seq)} nucleotides)\n1 structure')
    np.random.seed(1)
    with quiet():
        (build_rna if kind == 'RNA' else build_dna)('conf', seq)
        GenPsf.genpsf('conf.pdb', 'conf.psf')
    top_file, par_file = load_ff(kind)
    resi = {}; link = {}
    for l in open(top_file):
        f = l.split('!')[0].split()
        if not f: continue
        if f[0] in ('RESI', 'PRES'): cur = resi.setdefault(f[1], {'atoms': {}, 'bonds': set()}) if f[0] == 'RESI' else None; name = f[1]
        elif f[0] == 'ATOM' and cur is not None: cur['atoms'][f[1]] = (f[2], float(f[3]))
        elif f[0] in ('BOND', 'DOUB') and cur is not None:
            for x, y in zip(f[1::2], f[2::2]):
                if x[0] in '+-' or y[0] in '+-': link.setdefault(name, set()).add((x, y))
                else: cur['bonds'].add(frozenset((x, y)))
    psf = CharmmPsfFile('conf.psf')
    atoms = list(psf.topology.atoms()); residues = list(psf.topology.residues())
    ptype = [x.attype for x in psf.atom_list]; pchg = [x.charge for x in psf.atom_list]
    want = [('D' + s) if kind == 'DNA' else s for s in seq]
    check([r.name for r in residues] == want, 'residue names follow the sequence: ' + ' '.join(r.name for r in residues))
    bonds_psf = {frozenset((b[0].index, b[1].index)) for b in psf.topology.bonds()}
    bad = []
    for r in residues:
        ref = resi[RESI.get(r.name, r.name)]; at = {x.name: x for x in r.atoms()}
        if set(at) != set(ref['atoms']): bad.append(f'{r.name}{r.id} atoms {sorted(set(at) ^ set(ref["atoms"]))}'); continue
        bad += [f'{r.name}{r.id} {n} type {ptype[x.index]} (topology {ref["atoms"][n][0]})' for n, x in at.items() if ptype[x.index] != ref['atoms'][n][0]]
        bad += [f'{r.name}{r.id} {n} charge {pchg[x.index]:+.2f} (topology {ref["atoms"][n][1]:+.2f})' for n, x in at.items() if abs(pchg[x.index] - ref['atoms'][n][1]) > 1e-4]
        inner = {frozenset((x.name, y.name)) for x in at.values() for y in at.values() if x.index < y.index and frozenset((x.index, y.index)) in bonds_psf}
        if inner != ref['bonds']: bad.append(f'{r.name}{r.id} bonds {[tuple(b) for b in inner ^ ref["bonds"]]}')
    check(not bad, 'atoms, atom types, charges and bonds of every nucleotide as in the topology file' + (': ' + '; '.join(bad) if bad else ''))
    name = lambda r, n: next((x.index for x in r.atoms() if x.name == n), None)
    lk = [frozenset((name(residues[i], 'C1'), name(residues[i + 1], 'P'))) for i in range(len(residues) - 1)]      # topology: BOND C1 +P
    check(all(b in bonds_psf for b in lk) and len(bonds_psf) == sum(len(resi[RESI.get(r.name, r.name)]['bonds']) for r in residues) + len(lk),
          f'{len(lk)} C1-P bonds between neighbours, no other bond between nucleotides ({len(bonds_psf)} bonds in total)')

    # ---- 2 systems
    print('2 system')
    own = CharmmPsfFile('conf.psf').createSystem(CharmmParameterSet(top_file, par_file), nonbondedMethod=CutoffNonPeriodic, constraints=HBonds)
    params = argparse.Namespace(pdb='conf.pdb', psf='conf.psf', out='system', temp=TEMP, box=None, salt=150.0, ens='non', Mg=0.0, custom=None,
                                dt=0.0001*picoseconds, pressure=1*atmosphere, friction=0.1/picosecond, er_ref=60.0, gpu_id=a.gpu, lmd=0)
    built = {}
    for fn in setups:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf): system, sim = getattr(utils, fn)(params)
        built[fn] = (system, sim)
        print(f'  utils.{fn}: ' + ([l for l in buf.getvalue().splitlines() if l.startswith('optional force fields')] or ['?'])[0])
        reb = reb_angles(system)
        check(bonded_xml(system, not reb) == bonded_xml(own, not reb), f'utils.{fn}: bonds, dihedrals and impropers identical to a system built from the {kind} files only')
        if reb: check(reb == harmonic_angles(own) and not harmonic_angles(system), f'utils.{fn}: {len(reb)} ReB angles with the equilibrium angle and force constant of the parameter file')
        else: check(harmonic_angles(system) == harmonic_angles(own), f'utils.{fn}: {len(harmonic_angles(own))} harmonic angles as in the parameter file')
        extra = [f.getName() for f in system.getForces() if re.search('Stack|pair|Pair|HB', f.getName())]
        num = lambda f: f.getNumBonds() if hasattr(f, 'getNumBonds') else (f.getNumDonors() if hasattr(f, 'getNumDonors') else '?')
        print(f'          stacking and base-pair forces: ' + (', '.join(f'{f.getName()} ({num(f)})' for f in system.getForces() if f.getName() in extra) or 'none'))
        if fn == setups[0]: check(any('tack' in n for n in extra) and any('air' in n for n in extra), f'utils.{fn}: stacking and base-pair forces present')
    system, sim = built[setups[0]]
    B = [f.getBondParameters(i) for f in system.getForces() if isinstance(f, HarmonicBondForce) for i in range(f.getNumBonds())]
    B = [(i, j, r.value_in_unit(nanometer) * 10, k.value_in_unit(kj / nanometer**2)) for i, j, r, k in B]
    A = reb_angles(system) or harmonic_angles(system)
    I = []
    for f in system.getForces():
        if isinstance(f, CustomTorsionForce) and f.getNumPerTorsionParameters() == 2:
            I += [(p[0], p[1], p[2], p[3], np.degrees(p[4][1]), p[4][0]) for p in (f.getTorsionParameters(i) for i in range(f.getNumTorsions()))]
    check({frozenset(b[:2]) for b in B} >= bonds_psf and system.getNumConstraints() == 0, f'every bond of the PSF has a bond term ({len(B)} bond terms, no constraints)')
    check(all(b[3] > 0 for b in B), 'no bond with zero force constant')

    # ---- 3 simulation with the first setup
    nsteps = int(a.time * 1000 / 0.008); nout = max(1, nsteps // 2000)
    print(f'3 simulation (utils.{setups[0]}): minimise, 10,000 steps at 0.1 fs, {a.time:g} ns at 8 fs, {TEMP:g} K')
    sim.minimizeEnergy(maxIterations=50000, tolerance=0.01); sim.step(10000)
    sim.integrator.setStepSize(0.008 * picoseconds)
    sim.reporters.append(DCDReporter('system.dcd', nout))
    X = []
    for n in range(nsteps // nout):
        sim.step(nout); X.append(sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(nanometer) * 10)
    X = np.array(X); X = X[len(X) // 10:]
    check(np.isfinite(X).all(), f'no NaN ({len(X)} frames analysed)')
    lab = lambda *ix: f'{atoms[ix[0]].residue.name}{atoms[ix[0]].residue.id} ' + '-'.join(atoms[i].name + ('' if atoms[i].residue is atoms[ix[0]].residue else "'") for i in ix)
    dist = lambda i, j: np.linalg.norm(X[:, i] - X[:, j], axis=1)
    def angle(i, j, k):
        u, v = X[:, i] - X[:, j], X[:, k] - X[:, j]
        return np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1)))
    def dihedral(i, j, k, l):
        b0, b1, b2 = X[:, i] - X[:, j], X[:, k] - X[:, j], X[:, l] - X[:, k]
        b1n = b1 / np.linalg.norm(b1, axis=1)[:, None]
        v, w = b0 - (b0 * b1n).sum(1)[:, None] * b1n, b2 - (b2 * b1n).sum(1)[:, None] * b1n
        return np.degrees(np.arctan2((np.cross(b1n, v) * w).sum(1), (v * w).sum(1)))
    wrap = lambda d: (d + 180) % 360 - 180
    def table(title, rows, unit, limit, nshow=5):
        # limit: the given value, or for a soft term its own thermal width sqrt(kT/2k) if that is larger
        d = np.array([abs(r[2] - r[1]) for r in rows]); th = np.array([np.sqrt(0.001987 * TEMP / 2 / r[4]) * (1 if unit == 'A' else 180 / np.pi) for r in rows])
        over = d > np.maximum(limit, th); soft = (d > limit) & ~over
        check(not over.any(), f'{title}: {len(rows)} terms, mean deviation from the parameter {d.mean():.2f} {unit}, largest {d.max():.2f} {unit} (limit {limit:g}, or the thermal width of the term)'
              + (f'; {soft.sum()} soft terms beyond {limit:g} {unit} but within their thermal width' if soft.any() else ''))
        for k in np.argsort(-d)[:nshow]: print(f'          {rows[k][0]:22s} parameter {rows[k][1]:8.2f}  simulation {rows[k][2]:8.2f} +- {rows[k][3]:.2f}   k {rows[k][4]:g}, thermal width {th[k]:.1f}')
    kc = 4.184                                    # force constants printed in kcal/mol, CHARMM convention k(x-x0)^2
    rows = [(lab(i, j), r0, dist(i, j).mean(), dist(i, j).std(), k / 2 / kc / 100) for i, j, r0, k in B]
    table('bond lengths', rows, 'A', 0.10)
    by = {}                                       # mean over the strand for every kind of bond
    for (i, j, r0, k), row in zip(B, rows): by.setdefault((atoms[i].residue.name, atoms[i].name, atoms[j].name), []).append((r0, row[2]))
    for res in dict.fromkeys(r.name for r in residues):
        print(f'          {res}: ' + ', '.join(f'{x}-{y} {np.mean([v[1] for v in vals]):.2f} ({vals[0][0]:.2f})' for (rn, x, y), vals in by.items() if rn == res))
    rows = [(lab(i, j, k), t0, angle(i, j, k).mean(), angle(i, j, k).std(), kk / 2 / kc) for i, j, k, t0, kk in A if kk > 0]
    table('angles', rows, 'deg', 10.0)
    rows = []
    for i, j, k, l, t0, kk in I:
        if kk == 0: continue
        t = wrap(dihedral(i, j, k, l) - t0); rows.append((lab(i, j, k, l), t0, t0 + t.mean(), t.std(), kk / kc))
    table('impropers', rows, 'deg', 10.0)

    # overlaps: beads more than three bonds apart; the LJ energy of the closest contact tells whether it is an overlap
    nb = {i: set() for i in range(len(atoms))}
    for b in bonds_psf:
        i, j = tuple(b); nb[i].add(j); nb[j].add(i)
    close = np.zeros((len(atoms), len(atoms)), bool)
    for i in nb:
        seen = {i}; front = {i}
        for _ in range(3):
            front = {k for j in front for k in nb[j]} - seen; seen |= front
        close[i, list(seen)] = True
    iu = np.triu_indices(len(atoms), 1); m = ~close[iu]; pi, pj = iu[0][m], iu[1][m]
    ffp = CharmmParameterSet(top_file, par_file); ty = [ffp.atom_types_str[t] for t in ptype]
    def lj(i, j, d):
        nbf = ffp.nbfix_types.get((ptype[i], ptype[j])) or ffp.nbfix_types.get((ptype[j], ptype[i]))
        eps, rm = (abs(nbf[0]), nbf[1]) if nbf else (np.sqrt(abs(ty[i].epsilon * ty[j].epsilon)), ty[i].rmin + ty[j].rmin)
        return eps * ((rm / d)**12 - 2 * (rm / d)**6), rm
    emax = -np.inf
    for f in X[::5]:
        d = np.linalg.norm(f[pi] - f[pj], axis=1)
        for k in np.argsort(d)[:20]:
            e, rm = lj(pi[k], pj[k], d[k])
            if e > emax: emax = e; worst = (pi[k], pj[k], d[k], rm)
    check(emax < 5.0, f'no overlap of beads more than three bonds apart: highest LJ energy of a pair {emax:.1f} kcal/mol '
          f'({lab(worst[0])} ... {lab(worst[1])} at {worst[2]:.2f} A, Rmin {worst[3]:.2f} A; limit 5)')

    # conformation
    P = [name(r, 'P') for r in residues]; pp = np.array([dist(P[i], P[i + 1]) for i in range(len(P) - 1)])
    check(5.0 < pp.mean() < 7.5, f'P-P distance of neighbours {pp.mean():.2f} +- {pp.std():.2f} A (A-form 5.9, B-form 7.0, stretched about 7.5)')
    base = [[x.index for x in r.atoms() if x.name.startswith('N')] for r in residues]
    cen = np.array([X[:, b].mean(1) for b in base]); st = np.linalg.norm(cen[1:] - cen[:-1], axis=2)
    def normal(b): v = np.cross(X[:, b[1]] - X[:, b[0]], X[:, b[2]] - X[:, b[0]]); return v / np.linalg.norm(v, axis=1)[:, None]
    nrm = [normal(b) for b in base]; par = np.array([abs((nrm[i] * nrm[i + 1]).sum(1)) for i in range(len(base) - 1)])
    stacked = (st < 5.5) & (par > 0.7)            # neighbouring bases close and roughly parallel
    check(st.min() > 2.5, f'base-base distance of neighbours {st.mean():.2f} +- {st.std():.2f} A, shortest {st.min():.2f} A; stacked (< 5.5 A, parallel) in {100 * stacked.mean():.0f}% of frames')
    print('          stacked fraction per step: ' + ' '.join(f'{residues[i].name}{residues[i + 1].name} {stacked[i].mean():.2f}' for i in range(len(base) - 1)))
    rmsplane = []
    for b in base:
        if len(b) == 4: v = np.einsum('ij,ij->i', np.cross(X[:, b[1]] - X[:, b[0]], X[:, b[2]] - X[:, b[0]]), X[:, b[3]] - X[:, b[0]]) / np.linalg.norm(np.cross(X[:, b[1]] - X[:, b[0]], X[:, b[2]] - X[:, b[0]]), axis=1); rmsplane.append(np.sqrt((v**2).mean()))
    check(max(rmsplane) < 0.5, f'purine bases planar: fourth bead {max(rmsplane):.2f} A (rms) out of the plane of the other three')
    mass = np.array([system.getParticleMass(i)._value for i in range(len(atoms))])
    com = (X * mass[None, :, None]).sum(1) / mass.sum(); rg = np.sqrt((((X - com[:, None])**2).sum(2) * mass).sum(1) / mass.sum())
    ree = dist(P[0], name(residues[-1], 'C1')); N = len(seq)
    check(0.3 * 5.9 * N / np.sqrt(12) < rg.mean() < 7.5 * N / np.sqrt(12), f'Rg {rg.mean():.1f} +- {rg.std():.1f} A, end-to-end {ree.mean():.1f} +- {ree.std():.1f} A (rigid stretched strand: Rg {7.5 * N / np.sqrt(12):.0f} A)')
    # information: complementary bases at least four apart whose centres are within 7 A (the test sequence can fold into a hairpin)
    comp = {('A', 'U'), ('U', 'A'), ('A', 'T'), ('T', 'A'), ('G', 'C'), ('C', 'G')}
    pairs = [(i, j, (np.linalg.norm(cen[i] - cen[j], axis=1) < 7.0).mean()) for i in range(N) for j in range(i + 4, N) if (seq[i], seq[j]) in comp]
    print('          base pairs formed in more than 30% of frames: ' + (', '.join(f'{seq[i]}{i + 1}-{seq[j]}{j + 1} {p:.2f}' for i, j, p in pairs if p > 0.3) or 'none'))
    del sim; os.chdir('..')

os.makedirs('nucleic_acids', exist_ok=True); os.chdir('nucleic_acids')
run('RNA', 'ACGUUGCAACGU', ['setup'])
run('DNA', 'ACGTTGCAACGT', ['iConDNA_setup'])      # DNA is run with iConDNA_setup
print('\nRESULT: ' + ('all checks passed' if not fails else f'{len(fails)} check(s) FAILED'))
for f in fails: print('  - ' + f)
raise SystemExit(1 if fails else 0)
