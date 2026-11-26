# HbondNL: a neighbour list for OpenMM's `CustomHbondForce`

OpenMM computes a `CustomHbondForce` by testing every block of 32 donors against
every block of 32 acceptors on every step. The cost grows with donors × acceptors,
and for a large HyRes condensate it becomes the largest single cost of a step.

This plugin replaces the CUDA kernel behind `CustomHbondForce` with one that loops
over a donor–acceptor neighbour list. The energy expression is turned into GPU code
by the same code OpenMM uses, so energies and forces are the same; only the pair
search changes. It applies to every `CustomHbondForce` in a system, so in HyRes/iCon
it covers the protein backbone N–H···O force, the in-register force of `Aging.py`,
and the RNA and DNA base-pairing forces. Nothing in the `System`, the run script or
a saved `system.xml` changes.

## Build

Built and tested against OpenMM 8.5.2 and 8.6.1 (conda-forge builds, CUDA platform). The plugin
uses OpenMM's internal headers, so build it against the exact OpenMM you run, and
rebuild after upgrading OpenMM.

```bash
conda activate openmm8                      # the environment that holds OpenMM
cd plugins/hbond_nl
cmake -S . -B build -DOPENMM_DIR=$CONDA_PREFIX
cmake --build build -j
```

This writes `build/libHbondNL.so`. It needs CMake, a C++17 compiler and a complete
set of CUDA headers (`cuda.h` and `crt/host_defines.h`; pass `-DCUDA_INCLUDE_DIR=...`
if they are not found).

## Use

The simplest route is to install the library into OpenMM's own plugin folder:

```bash
cmake --install build
```

OpenMM then loads it at import for every simulation run from that environment, with
or without HyresBuilder.

Without the install step, `HyresBuilder.utils` loads the library in every `setup`
function when it finds it at, in order:

1. the path given to `utils.load_hbond_plugin(path)`,
2. the environment variable `HBONDNL_LIB`,
3. `plugins/hbond_nl/build/libHbondNL.so` next to the `HyresBuilder` package. This
   one is found only when HyresBuilder runs from the source folder (for example after
   `pip install -e .`), not after a plain `pip install .`.

Outside HyresBuilder, load it before creating a `Context`:

```python
import openmm
openmm.Platform.loadPluginLibrary('/path/to/libHbondNL.so')
```

To check that it is in use, run once with `HBONDNL_VERBOSE=1`: each hydrogen-bond
force prints whether it uses the neighbour list or the stock kernel.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `HBONDNL_DISABLE` | `0` | `1` uses the stock kernel for everything |
| `HBONDNL_MIN_PAIRS` | `4e6` | forces with fewer donors × acceptors use the stock kernel |
| `HBONDNL_PADDING` | `0.2` | padding added to the cutoff for the list, in nm |
| `HBONDNL_CHECK_INTERVAL` | `128` | how often (in force evaluations) the list sizes are checked for overflow |
| `HBONDNL_VERBOSE` | `0` | `1` prints which kernel each force uses and how often the list is rebuilt |

## How it works

- Acceptors are sorted into a grid of cells at least one padded cutoff wide.
- For each donor, the 27 surrounding cells are scanned and the acceptors whose first
  atom is within cutoff + padding of the donor's first atom are stored. Excluded
  pairs are left out. This is the same distance OpenMM applies the cutoff to.
- On every step a small kernel compares the positions of all donor and acceptor first
  atoms with their positions when the list was built. If any has moved more than half
  the padding, the list is rebuilt on that step, before the forces are computed. Until
  then no pair inside the true cutoff can be missing from the list. A box change also
  forces a rebuild.
- That decision is taken on the GPU. An ordinary step reads nothing back to the CPU,
  which matters when several jobs share one GPU: a read-back per step then costs a
  full time slice.
- The force kernel loops over the listed pairs, applies the exact cutoff and evaluates
  the expression.
- If a cell or a donor's list is full, the rebuild marks the list as incomplete and the
  force kernel loops over all acceptors instead. That is slow but exact. The CPU checks
  for this on the first few evaluations and then every `HBONDNL_CHECK_INTERVAL`
  evaluations, doubles the capacity, and the list is rebuilt. No pair is ever dropped.

## What still uses the stock kernel

The plugin hands these cases to OpenMM's stock kernel, unchanged:

- no cutoff, or a non-periodic cutoff (`ens='non'`),
- triclinic boxes,
- small forces (below `HBONDNL_MIN_PAIRS`), where the stock loop is already cheap.

Which kernel a force uses is decided when the `Context` is created. Multi-GPU contexts
are not supported; do not load the plugin for those. Only the CUDA platform is
replaced; the Reference, CPU and OpenCL platforms are untouched.

## Validation

Against the stock kernel on OpenMM 8.6.1 (RTX 5070 Ti):

- per-force energies agree to 5e-5 kJ/mol or better and forces to a relative 3e-6
  (single-precision rounding) for protein backbone, in-register, RNA A–U / C–G / G–G
  and DNA A–T / C–G forces, on eight systems of 876 to 105,700 beads;
- in double precision, NVT and NPT (barostat every 5 steps) trajectories of 400 steps
  are identical to 1e-11 nm;
- energies and forces still match after `setState`, `loadCheckpoint`,
  `setPeriodicBoxVectors`, `updateParametersInContext`, with two contexts alive at
  once, in non-cubic boxes, and in boxes small enough that the grid has one, three or
  four cells per side;
- the same holds when the list starts with one slot per donor and per cell and has to
  grow;
- helicity and radius of gyration of a TDP-43 LCD monomer (4 × 200 ns) are unchanged
  within the run-to-run spread.

## Test the installation

After building or installing, run on a machine with a GPU:

```bash
hbondtest
```

or `python -m HyresBuilder.testPlugin` (the same, and it works without reinstalling
HyresBuilder). It needs no input files and takes a few seconds. It

1. checks that the CUDA platform is available and that the library is found and loads
   (in OpenMM's plugin folder, at `HBONDNL_LIB`, or in `build/` here),
2. confirms that the plugin is really the kernel in use,
3. compares energies and forces with the stock kernel on a synthetic system of 20,000
   donors and acceptors, in mixed and double precision, over a series of displaced
   configurations and with a neighbour list that starts too small,
4. prints the speed of the stock kernel and of the plugin for that force.

The last line is `RESULT: PASS` or `RESULT: FAIL`, and the exit code is 0 or 1.
`--lib PATH` tests one library file, `--gpu N` picks the device, `--quick` skips
the speed comparison.

`tests/test_hbond_nl.py` is a longer test (about two minutes) on a real system, the
29,000-bead GY23 condensate of `examples/benchmark_system/LLPS2`. Besides the above it
compares a trajectory with the stock kernel, checks the charged-only Debye–Hückel
force, and prints the full-simulation speed with and without the two options:

```bash
python plugins/hbond_nl/tests/test_hbond_nl.py
```

## License

The kernel class and the GPU helper functions are derived from OpenMM 8.6.1
(`platforms/common`, © 2008–2025 Stanford University and the Authors), which is
licensed under the GNU Lesser General Public License v3 or later. This plugin is
distributed under the same license.
