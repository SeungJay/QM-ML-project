# QMML

A QM/ML electrochemistry toolkit: build training data from DFT, and run
constant-potential QM/ML (MLFF + on-the-fly electrostatics) simulations.

It is a dependency-light (numpy + scipy + pyyaml) reimplementation of an older
`aml` + C/C++ toolchain — **no compilation, no FFTW, no `cp2k_input_tools`**.

## Packages

`pip install qmml` installs one package, `qmml`, with four subpackages:

| subpackage | what it does | import |
|---|---|---|
| `qmml.dataprep` | AIMD frame selection, DFT extraction, `.data` (RuNNer/n2p2) I/O, CP2K coulomb calc, charge decoupling, n2p2 committee training | `from qmml.dataprep import ...` |
| `qmml.cubetools` | Gaussian-cube I/O + arithmetic, step-function / sigmoid bias profiles, dipole correction, planar average | `from qmml.cubetools import ...` |
| `qmml.poisson` | `chg2pot` Poisson solver (charge density → potential) | `from qmml.poisson import chg2pot` |
| `qmml.run` | the constant-bias LAMMPS/CP2K QM/ML driver (`Config`, `load_config`, `run`) + in-process cube `pipeline` | `from qmml.run import ...` |

Dependencies: `qmml.poisson` uses `qmml.cubetools`; `qmml.run` uses both.
`qmml.dataprep` is standalone.

## The full workflow

```
 1  AIMD + frames       run_aimd()                  [example/1_aimd_and_frames/]
      │   trajectory-output.xyz + aimd.cell
      │   select_frames()  -> trajectory_inputs/
      ▼
 2  DFT + extract       run_singlepoints()          [example/2_dft_and_extract/]
      │   prepare_singlepoint_jobs() -> calculator-NNN/forces-output.xyz
      │   extract_dataset()  -> input-SR.data
      ▼
 3  charge decouple     run_coulomb() + decouple    [example/3_charge_decouple/]
      │   DFT-CES coulomb (CP2K↔LAMMPS); full DFT − coulomb -> input-SR-QMML.data
      ▼
 4  train committee     train_committee()           [example/4_train_committee/]
      │   n2p2 committee (short-range, non-ES target); ES re-added by mean-field
      │   coupling at run time. Uses the bundled n2p2 tools.
      ▼
 5  QM/ML run           run(load_config(...))       [example/5_qmmlrun/]
          constant applied bias (step-function potential between the
          electrodes); run_qmml.py + input.yaml + run.pbs call qmml.run
```

Example scripts for every step are in `example/`, one numbered folder per stage.
CP2K MD and DFT are executed via `run_aimd()` / `run_singlepoints()`, which
launch CP2K through the `ProcessLauncher` (`mode="srun"`/`"mpirun"`). Run them
**inside a SLURM allocation** — `example/5_qmmlrun/run.pbs` is an `sbatch`
script you can adapt.

## Install

```bash
pip install qmml          # from PyPI (numpy, scipy, pyyaml pulled in)
```

This installs the Python package `qmml` and the cube CLIs (`cube_step`,
`chg2pot`, `cube_add`, …). On a cluster, install into the Python your jobs use
(e.g. after `module load cray-python`), with `pip install --user qmml` if you
have no venv.

The example inputs, the pretrained committee model and the LAMMPS source are
not part of the PyPI package; clone the repository for those (and install from
the clone if you want to edit the code):

```bash
git clone https://github.com/SeungJay/QM-ML-project.git
cd QM-ML-project
pip install .
```

The two external programs are set up separately (next section).

Repository layout:

```
QM-ML-project/
├── src/qmml/                         Python package (installed by pip)
│   ├── dataprep/  cubetools/  poisson/  run/
├── example/                          one folder per stage (1_… to 5_qmmlrun/)
├── n2p2-v2.1.3-committee-nnp-extpot/ LAMMPS source — build with its README (`make`)
├── pyproject.toml   README.md
```

CP2K you install yourself — see [cp2k.org](https://www.cp2k.org/) (details in the
next section).

## External programs (install separately)

QMML orchestrates two external codes; it does **not** bundle them. Install them
yourself and make them available in your run environment (e.g. `module load`),
then point the config at the executables (`cmd_cp2k=...`, LAMMPS executable in
`qmml.run.Config`). Committee training uses the n2p2 tools that come with the
bundled LAMMPS build (below) — no extra package.

- **CP2K** — runs the AIMD and the single-point / coulomb DFT. Developed against
  **CP2K 9.1**, but any version works as long as it supports the external
  potential (`&DFT/&EXTERNAL_POTENTIAL  READ_FROM_CUBE`). Give the binary via
  `cmd_cp2k="cp2k.psmp"` (on `PATH`) or a full path; no registration needed.
  Get it from:
  - Homepage & docs: <https://www.cp2k.org/>
  - Downloads (source + binaries): <https://www.cp2k.org/download>
  - Build from source: [`INSTALL.md`](https://github.com/cp2k/cp2k/blob/master/INSTALL.md)
  - Quick install via conda: `conda install -c conda-forge cp2k`
  - On an HPC cluster, check for a prebuilt module first
    (e.g. `module avail cp2k` / `module load cp2k`).

- **LAMMPS with n2p2 committee + external potential** — runs the MLFF MD in the
  constant-potential QM/ML loop (`qmml.run`). **Everything needed to install
  LAMMPS is in the bundled `n2p2-v2.1.3-committee-nnp-extpot/` folder** — you do
  not install LAMMPS separately. Follow that folder's `README.md`: two `make`
  steps (`src/` builds the n2p2 core; `src/interface/` downloads LAMMPS
  `stable_29Sep2021` + the DFT-CES patch and builds `bin/lmp_mpi`). Requires an
  MPI C++ compiler, GSL and Eigen3. Then point
  `qmml.run.Config(lmp_executable="…/n2p2-v2.1.3-committee-nnp-extpot/bin/lmp_mpi")`
  at the built binary. The same build also provides the n2p2 **training**
  binaries (`nnp-scaling`, `nnp-train`) used by stage 4 — put its `bin/` on
  `PATH`.

> These HPC codes are **not** installed by `pip` — they must be built against
> your cluster's MPI/toolchain (usually via `module load` + `make`). Building
> them inside `pip install` would link against the wrong libraries; keep them
> separate.

---

# Data preparation (`qmml.dataprep`)

All quantities are stored in **atomic units** (positions/cell in Bohr, energy in
Hartree, forces in Hartree/Bohr), matching the RuNNer/n2p2 `.data` convention.
`.data` files are read/written with no unit conversion.

### Run the AIMD (CP2K MD)

`run_aimd()` launches CP2K on your MD input through the launcher, producing
`trajectory-output.xyz` and the per-frame cell trajectory `aimd.cell`.
Launch it inside a SLURM allocation (`example/1_aimd_and_frames/run_aimd.py` is the settings + call):

```python
from qmml.dataprep import run_aimd, ProcessLauncher
run_aimd("aimd.inp", cmd_cp2k="cp2k.psmp",
         launcher=ProcessLauncher(mode="srun", n_core_task=64))
```

Pick the launcher with `mode="srun"`, `"mpirun"`, or `"plain"` (no MPI) — they
expand to `srun -n N` / `mpirun -np N`. `n_core_task` (N) must match the SLURM
`#SBATCH -n`.

> **Always enable cell output** — for **both NVT and NPT** — so the cell travels
> with every frame (one uniform scheme; for NVT it's simply constant). Add to
> your AIMD `&MOTION`:
> ```
> &MOTION
>   &PRINT
>     &CELL
>       FILENAME =aimd.cell
>       &EACH
>         MD 1
>       &END EACH
>     &END CELL
>   &END PRINT
> &END MOTION
> ```
> `FILENAME =aimd.cell` fixes the output name (otherwise it is `<PROJECT>-N.cell`).
> Frame selection (below) reads this file via `cell_file="aimd.cell"`.

### Select frames from the AIMD trajectory

Input: the multi-frame `trajectory-output.xyz` and the per-frame cell trajectory
`aimd.cell`. Output: one **extended-XYZ** per selected frame (each carries
its own `Lattice`), plus `frame_index_map.txt`.

```python
from qmml.dataprep import select_frames

select_frames("trajectory-output.xyz", "trajectory_inputs",
              cell_file="aimd.cell",           # CP2K per-frame cell (always)
              mode="every", every=20)            # or mode="random", n_random=140
```

The same call works for NVT and NPT — the cell just happens to be constant for
NVT. Each frame becomes an extended-XYZ carrying its own `Lattice="…"`, so every
downstream step gets the right cell automatically. (CP2K's XYZ reader ignores the
comment, so these files are still valid coordinate inputs.)

**Fixed box, no `.cell` file?** Pass `cell` instead of `cell_file` to bake a
constant Lattice into every frame (Angstrom):

```python
# 3 box lengths (orthorhombic):
select_frames("trajectory-output.xyz", "trajectory_inputs",
              cell=(12.35, 12.834, 31.75), mode="every", every=20)

# or a full 3x3 matrix (any cell):
select_frames("trajectory-output.xyz", "trajectory_inputs",
              cell=((12.35, 0, 0), (0, 12.834, 0), (0, 0, 31.75)),
              mode="every", every=20)
```

Enabling cell output (`cell_file`, above) is still the recommended, uniform path
(and the only correct one for NPT).

### Run the single-point DFT

First build the per-frame job directories (cheap, on a login node), then run
CP2K in each inside a SLURM allocation. Each job produces `forces-output.xyz`
(energy + forces, printed via `&FORCE_EVAL/&PRINT/&FORCES` or
`&MOTION/&PRINT/&FORCES`).

```python
from qmml.dataprep import prepare_singlepoint_jobs
prepare_singlepoint_jobs("trajectory_inputs", "step-0.inp",
                         job_prefix="calculator")   # -> calculator-NNN/{coord, step-0.inp}
```

`prepare_singlepoint_jobs` copies each frame's coords and writes a CP2K input
from your template with that frame's cell substituted into `&CELL` (keeping the
rest, including `&TOPOLOGY`, unchanged) — so every single point (NVT or NPT) uses
its own cell.

Then run CP2K in every job dir inside a SLURM allocation (via
`example/2_dft_and_extract/run_singlepoints.py`). `run_singlepoints()` loops over `calculator-*`
and **skips dirs that already have `forces-output.xyz`** — so it is safe to
resubmit until all frames finish.

### Extract DFT results into `.data`

Reads coordinates + the per-frame cell from each job's `trajectory-input.xyz`
(the `Lattice` header) and energy + forces from `forces-output.xyz`. Because the
cell travels with every frame, no cell argument is needed.

```python
from qmml.dataprep import extract_dataset

extract_dataset("calculator-*", out_data="input-SR.data")
```

**Fallback** — if your coordinate XYZs are plain (no `Lattice` header), pass
`cell` (applies to all frames, Angstrom):

```python
# 3 box lengths (orthorhombic):
extract_dataset("calculator-*", out_data="input-SR.data",
                cell=(12.35, 12.834, 31.75))

# full 3x3 matrix (any cell):
extract_dataset("calculator-*", out_data="input-SR.data",
                cell=((12.35, 0, 0), (0, 12.834, 0), (0, 0, 31.75)))

# or parse &CELL from a CP2K input file:
extract_dataset("calculator-*", out_data="input-SR.data", cell="step-0.inp")
```

### Charge decoupling (remove the electrostatics)

This step removes the **electrostatic (ES) energy and forces** from the full DFT
reference, so the MLFF is trained only on the **short-range, non-electrostatic**
part (the long-range ES is re-added by the mean-field coupling at run time).
Concretely: `input-SR-QMML = input-SR (full DFT) − coulomb(ES)`, per atom.

The coulomb (ES) term is computed by a **coupled CP2K ↔ LAMMPS DFT-CES
calculation** for each structure — not a single CP2K run. Per structure,
`run_coulomb()` does 7 steps: build inputs → initial CP2K (electrode only) →
`cube_multi` → initial LAMMPS (electrolyte charge density) → `chg2pot` → main
CP2K (electrode in the electrolyte potential) → `cube_multi` → final LAMMPS →
combine into the coulomb energy/forces (`summary.data`). CP2K treats the electrode
(carbon), LAMMPS the electrolyte as point charges; the two are coupled through the
electrostatic grid.

```python
from qmml.dataprep import prepare_jobs_from_data, run_coulomb, decouple_files, \
    ProcessLauncher

# 1. build coulomb job dirs straight from input-SR.data (geometry + cell are in it)
prepare_jobs_from_data("input-SR.data", "coulomb-step-0.inp",
                       jobs_dir="ref-calc-coulomb", job_prefix="calculator")

# 2. DFT-CES coulomb calc in each dir -> summary.data, gathered into QMML.data
run_coulomb("ref-calc-coulomb/calculator-*",
            cmd_cp2k="cp2k.psmp",
            cmd_lammps="…/n2p2-v2.1.3-committee-nnp-extpot/bin/lmp_mpi",
            launcher=ProcessLauncher(mode="mpirun", n_core_task=64),
            lammps_initial="lammps_initial.in", lammps_final="lammps_final.in",
            out_data="ref-calc-coulomb/QMML.data")

# 3. subtract: input-SR - QMML(coulomb) -> input-SR-QMML.data
decouple_files("input-SR.data", "ref-calc-coulomb/QMML.data",
               "input-SR-QMML.data")
```

`run_coulomb()` runs CP2K and LAMMPS through the launcher and uses `cube_multi`
(cubetools) and `chg2pot` (poisson) internally; it **skips dirs that already have
`summary.data`** (resumable). CP2K and LAMMPS need to be built and callable — if
they require different module environments, point `cmd_cp2k` / `cmd_lammps` at
wrapper scripts that set up their own environment. The compute inputs
(`coulomb-step-0.inp`, `lammps_initial.in`, `lammps_final.in`, the atom-type map)
are yours and define exactly what the coulomb term is; only the subtraction in
step 3 uses just the resulting energy/forces (`decouple_files` processes only the
frames that finished, so a partial run still yields a clean dataset).

### Train the committee NNP

`input-SR-QMML.data` is the training target. A committee is just `n_members`
ordinary n2p2 NNPs trained on it with different random seeds — no active
learning. `train_committee()` runs the bundled n2p2 tools (`nnp-scaling` then
`nnp-train`) once per member through the launcher, picks each member's best epoch
from its `learning-curve.out`, and assembles the `committee/nnp-data-1..N/`
layout LAMMPS expects.

```python
from qmml.dataprep import train_committee, ProcessLauncher

train_committee(
    "input-SR-QMML.data", "input.nn", out_dir="committee",
    elements=("O", "H", "C", "Na", "Cl"),   # fixed order
    n_members=8, n_epoch=100, n_bins=500, seed0=1,
    metric="force",                          # best epoch by test RMSE
    launcher=ProcessLauncher(mode="srun", n_core_task=128),
)
```

`input.nn` is the n2p2 template (`{n_elements}/{elements}/{seed}/{n_epoch}` are
filled per member; keep `write_weights_epoch 1`). Only the bundled n2p2 binaries
are used (on `PATH`); there is no external Python dependency. The resulting
`committee/` is what `qmml.run` loads at run time via `pair_style nnp dir …` in
the LAMMPS input. It is resumable — members already trained are skipped. See
`example/4_train_committee/`.

### Example scripts

Example scripts are in `example/`, one numbered folder per stage. Edit the
settings at the top of each and run with `python`.

---

# Cube tools (`qmml.cubetools`, `qmml.poisson`)

```python
from qmml.cubetools import Cube, add, subtract, multiply, \
    stepfunction_profile, sigmoid_profile, dipole_correction, planar_average
from qmml.poisson import chg2pot

chg = Cube.from_file("chgden.cube")    # Cube with .data as an (n0,n1,n2) ndarray
pot = chg2pot(chg)                      # Poisson solve: density -> potential
pot.to_file("pot.cube")

z, avg = planar_average(pot, axis=2)    # planar-averaged profile along z
added  = add(Cube.from_file("a.cube"), Cube.from_file("b.cube"))
corr   = dipole_correction(chg, axis=2, position=120)

bias = stepfunction_profile(pot, final_value=1.0 / 27.211386245988,  # 1 V in Ha
                            z_step=21.1)                              # bohr
```

`Cube.data` is a plain NumPy array, so custom operations are one-liners.

### Bias profiles: step function (default) and sigmoid

The applied bias is a potential that depends only on z (constant over x, y),
added to the electrolyte potential before it is handed to CP2K. Two shapes:

| function | CLI | shape |
|---|---|---|
| `stepfunction_profile(cube, final_value, z_step)` | `cube_step` | **sharp step** at `z_step`: 0 below, `final_value` above (`final_value/2` exactly on it) |
| `sigmoid_profile(cube, final_value, z_ini, z_fin, steepness)` | `cube_sigmoid` | smooth ramp centred at `(z_ini+z_fin)/2` |

The **step function is the recommended choice** and what the example and the
driver use by default. Put the step in the electrolyte, midway between the
electrodes: `z_step = (anode_z_pos + cathod_z_pos) / 2`. It is the
`steepness -> inf` limit of the sigmoid, so it has no width parameter to tune.
`z` is in bohr and `final_value` in Hartree (volts / 27.211386245988).

### Command-line tools

Same arguments and default output filenames as the original C/C++ binaries:

| command | usage | output |
|---|---|---|
| `chg2pot` | `chg2pot chgden.cube dir[1\|2\|3]` | `pot.cube`, `pot.{x,y,z}.avg` |
| `cube_add` | `cube_add a.cube b.cube` | `add.cube` |
| `cube_sub` | `cube_sub a.cube b.cube` | `subtracted.cube` |
| `cube_multi` | `cube_multi a.cube 2.0` | `multiplied.cube` |
| `cube_step` | `cube_step a.cube target z_step` | `z_sig.cube` |
| `cube_sigmoid` | `cube_sigmoid a.cube target z_ini z_fin steepness` | `z_sig.cube` |
| `cube_avg` | `cube_avg a.cube dir[1\|2\|3]` | `cube.{x,y,z}.avg` |
| `dipc` | `dipc chgden.cube dir[1\|2\|3] position` | `dipc.cube` |

### Fast binary I/O

For multi-step cube pipelines, keep intermediates in binary (~100x faster than
text) and only write `.cube` at the end for external tools:

```python
pot = chg2pot(Cube.from_file("chgden.cube"))
pot.save("pot.npz")                                  # fast intermediate
corr = dipole_correction(Cube.load("pot.npz"), axis=2, position=240)
corr.to_file("final.cube")                           # text only when needed
```

---

# QM/ML driver (`qmml.run`)

The constant-bias LAMMPS + CP2K cycle loop. The electrodes are held at a
**constant applied bias** `fixed_bias_V`: every cycle a bias profile of that
amplitude — a **step-function** potential between the electrodes by default
(see [Bias profiles](#bias-profiles-step-function-default-and-sigmoid)) — is
added to the electrolyte potential handed to CP2K. The bias is never changed
during the run; the potential difference is only measured and logged
(`post-SCF diagnostic: del_phi …` in `QMMLoutput.txt`; no feedback). LAMMPS and
CP2K run as subprocesses; every cube operation runs in-process
(`qmml.run.pipeline`), so no compiled cube binaries are needed.

There is one implementation, `qmml.run.run`. You give it a `Config`, either
read from a YAML settings file (`load_config`, used by the example) or built in
Python.

### The example: `example/5_qmmlrun/`

`run_qmml.py` is a few lines that call `qmml.run.run(qmml.run.load_config("input.yaml"))`
and pass its exit code to `run.pbs`, which chains the run through short SLURM
jobs. **All settings are in `input.yaml`** — you edit only that file, never
the script.

1. Install QMML into the Python the job uses (see [Install](#install)).
2. Copy `example/5_qmmlrun/` to your run directory and edit **`input.yaml`**:
   fill in every value marked `# CHECK` (they have no default).
3. Adapt the `#SBATCH` lines and module loads in `run.pbs`, then `sbatch run.pbs`.
   (`run.pbs` runs `python run_qmml.py`, which reads `./input.yaml`; to use another
   file, run `python run_qmml.py my.yaml`.)

`input.yaml` (units: z in bohr, bias in volts):

```yaml
programs:
  mpirun: srun
  lmp_executable: /path/to/n2p2-v2.1.3-committee-nnp-extpot/bin/lmp_mpi   # CHECK
  cp2k_executable: /path/to/cp2k.popt                                      # CHECK

files:
  lammpsInput: base.in.lammps
  nnp_model_dir: /path/to/committee/final_model   # CHECK  folder with nnp-data-1, -2, ...
  cp2kInput: base.cp2k.in
  cp2k_V_file: <PROJECT>-V_hartree.cube-v_hartree-1_0.cube           # CHECK
  cp2k_e_file: <PROJECT>-Val_den.cube-ELECTRON_DENSITY-1_0.cube      # CHECK

bias:
  fixed_bias_V: 1.0        # CHECK  applied bias (V)
  bias_profile: step       # step (default) or sigmoid
  anode_z_pos: 14.78       # CHECK  bohr
  cathod_z_pos: 27.42      # CHECK  bohr
  z_step_pos: null         # step: null -> midway, (anode_z_pos + cathod_z_pos) / 2
  steepness: null          # sigmoid only

potential_reading:
  anode_grid: 165          # CHECK  z grid index where the anode plateau is read
  cathode_grid: 314        # CHECK  z grid index for the cathode

run:
  max_cycles: 1000         # CHECK
  runstep: 100             # CHECK  LAMMPS MD steps per cycle
  heatstep: 30000
  savecube: 1000
  saverestart: 100

dipole:
  dipc_dir: 3
  dipc_grid: 10
  cp2k_dipc_pos: 0.0       # Angstrom

scf:                       # CP2K ALPHA, lowered step by step if a frame
  alpha_base: 0.1          # aborts on the dipole-correction check
  d_alpha: 0.0125
  n_try_alpha: 7

debugging: false
```

| section | key | meaning |
|---|---|---|
| `programs` | `lmp_executable`, `cp2k_executable` | LAMMPS (bundled n2p2 build) and CP2K binaries; `mpirun` is the launcher |
| `files` | `nnp_model_dir` | committee NNP model folder (holds `nnp-data-1`, `nnp-data-2`, …), e.g. the repo's `example/4_train_committee/pretrained_model/final_model` or your own `committee/`; relative paths are taken from the folder of `input.yaml`. `qmml.run` writes it into the `nnp dir "…"` of `lammpsInput`, so `base.in.lammps` needs no editing |
| | `cp2k_V_file`, `cp2k_e_file` | Hartree-potential and electron-density cubes CP2K writes (named after the CP2K `PROJECT`) |
| `bias` | `fixed_bias_V` | applied bias in volts, constant over the run |
| | `bias_profile` | `step` (sharp step, default) or `sigmoid` (smooth ramp between the electrodes; needs `steepness`) |
| | `anode_z_pos`, `cathod_z_pos`, `z_step_pos` | electrode positions; the step sits at `z_step_pos`, or midway if `null` |
| `potential_reading` | `anode_grid`, `cathode_grid` | z grid indices where the plateau search for each electrode starts |
| `run` | `max_cycles`, `runstep`, `heatstep` | number of cycles, MD steps per cycle, heating steps (cycle 0) |
| | `savecube`, `saverestart` | keep cubes / restarts every N cycles |
| `dipole` | `dipc_dir`, `dipc_grid`, `cp2k_dipc_pos` | dipole-correction axis and plane; CP2K `SURF_DIP_POS` |
| `scf` | `alpha_base`, `d_alpha`, `n_try_alpha` | CP2K mixing `ALPHA` and the retry sweep |
| — | `debugging` | also keep `MDpot.cube` every cycle |

Keys without `# CHECK` have defaults and may be left out. The file is checked
before anything runs: a missing `CHECK` value, a misspelled key or a wrong type
(e.g. `runstep: 1e3`) stops the run with a message listing every problem.

Each cycle the bias profile (built once per run, `bias_profile.cube`) is added
to `MDpot.cube` and handed to CP2K as `pot.cube`; the resulting potential
difference is only measured and logged to `QMMLoutput.txt`.

**Restarts and job chaining.** Each cycle is split into stages (`heat → qm →
qmpp → ml → mlpp`) and the next stage is recorded in `qmml.progress.json`, so a
run started again in the same directory resumes where it stopped (raise
`max_cycles` to extend a finished run). Before a stage starts, the time left in
the job (`QMML_DEADLINE`, Unix time, set by `run.pbs`) is checked; if the stage
probably will not fit, the run stops with exit code **99** and `run.pbs`
resubmits itself. A stage killed twice in a row stops the chain. A frame whose
CP2K SCF aborts on the dipole-correction check is retried with gentler mixing
(`ALPHA` stepped down from `scf.alpha_base`); the bias and the dipole plane are
never moved.

| exit code | meaning |
|---|---|
| 0 | all `max_cycles` done |
| 99 | stopped before a stage that would not fit in this job; resubmit to continue |
| 1 | bad setting or a failed step (message in `QMMLoutput.txt` and on stderr) |

### The package API: `Config` / `run`

The example is the package API plus a settings file. The same run from your
own script, or with the settings built in Python (`Config` fields have the same
names as the `input.yaml` keys; sections only group them):

```python
from qmml.run import Config, load_config, run

status = run(load_config("input.yaml"))      # 0 = done, 99 = resubmit

cfg = Config(
    mpirun="srun", lmp_executable="...", cp2k_executable="cp2k.popt",
    nnp_model_dir="/path/to/final_model",    # optional: written into 'nnp dir "..."'
    cp2k_V_file="...", cp2k_e_file="...",
    fixed_bias_V=1.0,                        # applied bias U (V), constant over the run
    bias_profile="step",                     # default; "sigmoid" also needs steepness=...
    anode_z_pos=..., cathod_z_pos=...,       # bohr; step midway unless z_step_pos=... is set
    anode_grid=..., cathode_grid=...,
    max_cycles=1000, runstep=100,
)
status = run(cfg)
```

`run` checks the settings first and raises `qmml.run.QMMLError` listing every
missing or inconsistent value; a failed CP2K/LAMMPS step also raises
`QMMLError`. `run(cfg, deadline=...)` takes the job end time directly instead
of `QMML_DEADLINE`.

You can also call the pipeline directly:

```python
from qmml.run import pipeline as cube
cube.cube_multi("v_hartree.cube", 2)   # -> multiplied.cube
cube.dipc("MDrho.cube", 3, 10)         # -> dipc.cube
cube.chg2pot("dipc.cube", 3)           # -> pot.cube
cube.cube_step("pot.cube", 0.0367, 21.1)  # -> z_sig.cube (step at 21.1 bohr)
cube.cube_avg("MDpot.cube", 3)         # -> cube.z.avg
```
