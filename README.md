# HyresBuilder: for running HyRes and iCon simulation.   
**HyresBuilder** is a tool for preparing HyRes and iCon simulations, developped by ChenLab. It covers HyRes proteins, iConRNA/iConDNA nucleic acids, metabolites, aminoglycosides and coarse-grained polymers (PEG, polyphosphate and others).    
For details, please follow the related papers and the [docs](https://hyresbuilder.readthedocs.io):    
1. [Xiaorong Liu and Jianhan Chen, PCCP, 2017, 19, 32421.](https://pubs.rsc.org/en/content/articlelanding/2017/cp/c7cp06736d)
2. [Yumeng Zhang, Xiaorong Liu, and Jianhan Chen, JCIM, 2022, 62, 4523.](https://pubs.acs.org/doi/10.1021/acs.jcim.2c00974>)
3. [Yumeng Zhang, Shanlong Li, Xiping Gong, and Jianhan Chen, JACS, 2024, 146, 342.](https://pubs.acs.org/doi/10.1021/jacs.3c09195>)
4. [Shanlong Li and Jianhan Chen, PNAS, 2025, 122, e2504583122.](https://www.pnas.org/doi/10.1073/pnas.2504583122>)   

**Main functions:**
1. Construct HyRes peptide structure from sequence or convert atomistic structure into HyRes model;   
2. Construct iConNA model from sequence or convert atomistic structure into iConNA model;   
3. Generate PSF files, and mutate, phosphorylate or dye-label residues;   
4. Set up HyRes and/or iConNA force fields and the OpenMM simulation;   
5. Add restraints, rigid bodies, crowding, amyloid aging and umbrella sampling (see the [docs](https://hyresbuilder.readthedocs.io)).   

# Run a demo [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lslumass/HyresBuilder/blob/dev/HyRes_Quickstart.ipynb)   

## Dependencies:
1. [OpenMM](https://openmm.org/) with the CUDA platform, and numpy
2. optional: scipy (pre-relaxation in `Relax`), mdtraj (selection- and DSSP-based helpers in `Restraints` and `Rigid`), MDAnalysis (some analysis scripts in [scripts](./scripts))

PSF files are built by HyresBuilder's own pure-Python builder (`HyresBuilder.psfbuilder`), so psfgen is no longer needed.

## Installation: 
1. git clone https://github.com/lslumass/HyresBuilder.git   
2. cd into the download folder   
3. pip install .   


## Prepare PDB file:   
### A. Construct HyRes peptides structure from sequence   
1. from command line, use ```pepbuilder```:   
```
usage: pepbuilder [-h] [--linear] [--check-clash] name sequence

Build a peptide chain from sequence: pepbuilder name sequence, output: name.pdb.

positional arguments:
  name           pdb file name, output will be name.pdb. default: hyres.pdb
  sequence       Amino acid sequence (single-letter codes, e.g., ACDEFG)

options:
  -h, --help     show this help message and exit
  --linear       Build linear chain using base conformation only
  --check-clash  Check for CA clashes and rebuild if found (default: False)
```
2. from script, use module of ```PeptideBuilder.build_peptide```:
```
from HyresBuilder import PeptideBuilder
PeptideBuilder.build_peptide("name", "the sequence")
```
then name.pdb will be created.   

### B. Construct iConRNA/iConDNA coil strand from sequence
1. from command line, use ```iconbuilder```:   
```
usage: iconbuilder [-h] name seq

NABuilder: build iConRNA/iConDNA from sequence

positional arguments:
  name        output name stem, produces name.pdb
  seq         sequence in one-letter codes; RNA: A/U/C/G (e.g. AUCGAUCG or A100); DNA: lowercase d prefix (e.g. dATCG or
              dA100); polyP: P followed by count (e.g. P10); PEG: EO followed by count (e.g. EO20); poly(ADP-ribose): PAR followed by count (e.g. PAR15)

options:
  -h, --help  show this help message and exit
```
2. from script, use ```iConBuilder.build_rna``` (or ```build_dna```, ```build_polyP```, ```build_peg```, ```build_par```):   
```
from HyresBuilder import iConBuilder
iConBuilder.build_rna("name", "sequence")
```

### C. Convert atomistic structure into HyRes model

0. (Optional) pdb fixing and quick energy minimization and relaxtion)

```
usage: ../scripts/omm_relax.py your_raw_pdb.pdb relaxed.pdb
```

- Backbone atoms are restrained during the relaxation
- resolve possible side chain clashes


1. from command line, use ```convert2cg```:   
```
usage: convert2cg [-h] [--hydrogen] [--terminal TERMINAL] [--renumber] [--charmm] aa cg

Convert2CG: All-atom to HyRes/iConRNA converting

positional arguments:
  aa                    Input PDB file
  cg                    Output PDB file

options:
  -h, --help            show this help message and exit
  --hydrogen            add backbone amide hydrogen (H-N only), default False
  --terminal TERMINAL, -t TERMINAL
                        Charge status of terminus: neutral, charged, NT, CT
  --renumber            renumber each segment's residues to start from 1 if it
                        does not already, default False
  --charmm              input is a CHARMM-style PDB whose DNA bases are named
                        like RNA; rename ADE->DAD, GUA->DGU, CYT->DCY,
                        THY->DTH before conversion so the chains are treated
                        as DNA, default False
```
**Note:** if your pdb doesn't have backbone amide hydrogen (H-N), use ```--hydrogen``` to add   
**Note:** ternimal is for setting the charged status of peptides   
**Warning:** make sure no duplicated chainID or segID for adjacent chains in pdb file    

2. from script, use the module of ```Convert2CG.at2cg```:   
```
from HyresBuilder import Convert2CG
Convert2CG.at2cg(AA_pdb, CG_pdb, terminal="neutral")
```
3. psf file will be automatically created!   

## Prepare PSF file:  
**Note:** It's better to have different chain ID for adjacent chain ID in pdb file.   
```changechains``` in packmol is usefull shen preparing phase separation simulation, follow [packmol.inp](./examples/packmol.inp) for an example.   

1. If converted using "Convert2CG" (Part C), psf file will be automatically created.   
2. Create psf from CG PDB:   
**from command line, use ```genpsf```:**     
```
usage: genpsf [-h] [-t {neutral,charged,NT,CT,positive}] [--icon] [--fast]
              [-p PDB_LIST [PDB_LIST ...]] [-n NUM_LIST [NUM_LIST ...]]
              [--custom CUSTOM]
              pdb psf

generate PSF for Hyres/iCon systems

positional arguments:
  pdb                   CG PDB file(s)
  psf                   output name/path for PSF

options:
  -h, --help            show this help message and exit
  -t {neutral,charged,NT,CT,positive}, --ter {neutral,charged,NT,CT,positive}
                        Terminal charged status (choose from ['neutral', 'charged', 'NT', 'CT', 'positive']) (default: neutral)
  --icon                Use iConRNA topologies instead of HyRes_iConRNA topologies (default: False)
  --fast                Use fast replication path with custom PDB files and numbers (requires -p and -n) (default: False)
  -p PDB_LIST [PDB_LIST ...], --pdb_list PDB_LIST [PDB_LIST ...]
                        List of PDB files for custom model (required when --fast is set) (default: None)
  -n NUM_LIST [NUM_LIST ...], --num_list NUM_LIST [NUM_LIST ...]
                        List of numbers of each molecule type for custom model (required when --fast is set) (default: None)
  --custom CUSTOM       Add custom metabolite residues (comma-separated, e.g., 'ABC,UVW') (default: None)
```
**from script, use ```GenPsf.genpsf```:**   
```
from HyresBuilder import GenPsf
GenPsf.genpsf("input_pdb", "output_psf", terminal="neutral")
```

## Mutate, phosphorylate or label residues (optional):
```mutate``` changes residues of a CG PDB and writes a new PDB; run ```genpsf``` afterwards.
```
mutate input.pdb output.pdb -s 123 -m ALA                 # point mutation
mutate input.pdb output.pdb -s 23 45 67 -m SEP TPO PTR    # phosphorylation
mutate input.pdb output.pdb -s 5 120 -m A48 A59           # Alexa 488 / Alexa 594 on cysteines
mutate rna.pdb rna_mut.pdb -s 10 20 -m GUA CYT -d R001    # RNA
```

## Run simulation:
[run_latest.py](./scripts/run_latest.py) is used for running simulation. 
```
usage: run_latest.py [-h] [-c PDB] [-p PSF] [-o OUT] [-t TEMP] [-b BOX [BOX ...]] [-s SALT] [-e ENS] [-m MG] [-r CUSTOM]

options:
  -h, --help            show this help message and exit
  -c PDB, --pdb PDB     pdb file, default is conf.pdb
  -p PSF, --psf PSF     psf file, default is conf.psf
  -o OUT, --out OUT     the prefix name for the output files, including xtc, pdb, log, chk
  -t TEMP, --temp TEMP  system temperature, default is 303 K
  -b BOX [BOX ...], --box BOX [BOX ...]
                        box dimensions in nanometer, e.g., '50 50 50'
  -s SALT, --salt SALT  salt concentration in mM, default is 150.0 mM
  -e ENS, --ens ENS     simulation ensemble, NPT, NVT, or non, non is for non-periodic system
  -m MG, --Mg MG        Mg2+ concentration in mM
  -r CUSTOM, --custom CUSTOM
                        Add custom residues (comma-separated, e.g., 'ABC,UVW')
```
Scripts for other systems are in [scripts](./scripts): `run_latest_Mg.py` (explicit Mg2+/Ca2+), `run_latest_rG4s.py` (RNA G-quadruplexes), `run_latest_Metabolite.py`, `run_latest_crowding_effect.py`, `run_iConRNA.py` (original iConRNA model) and `run_resume.py` (continue from a checkpoint). See the [docs](https://hyresbuilder.readthedocs.io) for the workflow, restraints, rigid bodies and other extensions.

**Simple examples:**
1. simulate single chain in non-periodic system under 150 mM NaCl at 298 K:   
```python run_latest.py -c conf.pdb -p conf.psf -o test -t 298 -e non -s 150```
2. simulate RNA chain with 5 mM MgCl2 in a 10 nm cubic box at 298 K:   
```python run_latest_Mg.py -c conf.pdb -p conf.psf -o test -t 298 -e NVT -b 10 -s 150 -m 5```
3. slab simulation of condensate at 15x15x50 nm rectangle box:   
```python run_latest.py -c conf.pdb -p conf.psf -o test -t 298 -e NVT -b 15 15 50 -s 150```


## Speed-up options:
Two options make large systems faster without changing energies or forces. Both were checked against the previous code on protein, RNA, DNA and Mg systems (forces agree to single-precision rounding) and on the helicity of a 200 ns TDP-43 LCD monomer.

1. **Debye-Hückel on charged beads only** (automatic). Pairs with an uncharged bead contribute zero, so the electrostatic force is restricted to the charged beads whenever at most 15% of the beads are charged. Nothing needs to be set. To control it, set `FFs.DH_CHARGED_ONLY` to `'auto'` (default), `True` or `False` before calling `utils.setup`.
2. **Neighbour list for hydrogen-bond forces** (optional plugin, CUDA only). OpenMM tests every donor against every acceptor on every step; the [hbond_nl](./plugins/hbond_nl) plugin uses a neighbour list instead. It covers the backbone N-H···O, in-register and RNA/DNA base-pairing forces. Build it once against the OpenMM you run:
```
cd plugins/hbond_nl
cmake -S . -B build -DOPENMM_DIR=$CONDA_PREFIX
cmake --build build -j
cmake --install build
```
The last line copies `libHbondNL.so` into OpenMM's plugin folder, where it is loaded for every run. Without the plugin everything runs as before. Then test the installation on a GPU node (a few seconds, no input files needed):
```
hbondtest
```
or `python -m HyresBuilder.testPlugin`. It checks that the plugin is found and in use, compares its energies and forces with OpenMM's own kernel, and ends with `RESULT: PASS` or `RESULT: FAIL`. See the [plugin README](./plugins/hbond_nl/README.md) for requirements, settings and limits.

**Speed with both options** (OpenMM 8.6.1, RTX 5070 Ti, 8 fs):

| system | before | charged-only DH | + hbond plugin |
|---|---|---|---|
| GY23 LLPS (29K beads) | 3.36 us/day | 4.34 us/day | 4.70 us/day |
| LAF1-RGG LLPS (105K beads) | 1.19 us/day | 1.63 us/day | 1.94 us/day |
| G3BP1-FMRP condensate (677K beads) | 118 ns/day | | 228 ns/day |


## Banchmark:    
**platform:** OpenMM 8.2, GTX 2080Ti   
1. [monomer](./examples/benchmark_system/monomer/) system (800 beads): 13 us/day    
2. [GY23](./examples/benchmark_system/LLPS2) LLPS system (29K beads): 1.5 us/day   
3. [LAF1-RGG](./examples/benchmark_system/LLPS1/) LLPS system (105K beads): 550 ns/day   
4. 0N4R Tau fibril (230K beads): 230 ns/day

**@ L40S:**
1. TDP43 (90K beads): 1.9 us/day   
2. EWSLCD (160K beads): 1.1 us/day   
3. 0N4R Tau fibril (230K beads): 750 ns/day
4. NPC inner ring (1369K beads): 90 ns/day   

<img src="./examples/benchmark_system/benchmark.png" height="300"/>


## Key contributors
Shanlong Li, Yumeng Zhang, Xiping Gong, Xiaorong Liu, and Jianhan Chen from [ChenLab@UMass Amherst](https://people.chem.umass.edu/jchenlab/).    
**Contact:** Jianhan Chen (jianhanc@umass.edu)   
