"""QM/ML electrochemistry driver (LAMMPS + CP2K cycle loop), constant applied bias.

The electrodes are held at a constant applied bias ``fixed_bias_V``: every
cycle a bias profile of that amplitude (a step by default) is added to the
electrolyte potential handed to CP2K. The bias is never changed during the
run; the potential difference is only measured and logged (no feedback).

Each cycle is split into stages (heat -> qm -> qmpp -> ml -> mlpp). After every
stage the next one is recorded in ``qmml.progress.json``, so a run that is
stopped or killed resumes where it left off when it is started again in the
same directory. Before a stage starts, the time left in the job
(``QMML_DEADLINE``, Unix time, set by ``run.pbs``) is checked; if the stage
probably will not fit, :func:`run` returns :data:`EXIT_RESUBMIT` (99) so the
batch script can resubmit itself.

Cube post-processing runs in-process (:mod:`qmml.run.pipeline`); LAMMPS and
CP2K run as subprocesses::

    from qmml.run import Config, load_config, run

    cfg = load_config("input.yaml")          # or Config(fixed_bias_V=1.0, ...)
    status = run(cfg)                        # 0 = done, 99 = resubmit
"""

from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time

from . import pipeline as cube
from .config import Config, QMMLError

# constants
Ha2eV = 27.211386245988

EXIT_DONE = 0
EXIT_RESUBMIT = 99           # run.pbs resubmits on this exit code only

PROGRESS_FILE = "qmml.progress.json"
STAGES = ("heat", "qm", "qmpp", "ml", "mlpp")
# Guessed stage durations (s) until a real one has been measured.
DEFAULT_STAGE_S = dict(heat=600, qm=900, qmpp=60, ml=120, mlpp=60)
STAGE_MARGIN = 1.2           # start a stage only if left > margin*estimate + SAFETY_S
SAFETY_S = 60
MAX_KILLS = 2                # give up if the same stage is killed this often

# Progressive tolerances for the plateau search. A single tight tolerance that
# exits when no flat point is found lets one rough frame end a whole run; widen
# the tolerance, and fall back to a window average, before giving up.
PLATEAU_TOLS = (2e-6, 1e-5, 5e-5, 2e-4)
PLATEAU_FALLBACK_WIDTH = 10  # grid points averaged if no plateau is found

BIAS_CUBE = "bias_profile.cube"   # bias profile alone, built once per run


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def log(message):
    with open("QMMLoutput.txt", "a") as f:
        f.write(message)


def fail(message):
    """Log and raise: the run cannot continue."""
    log(message if message.endswith("\n") else message + "\n")
    raise QMMLError(message.strip())


def _sed(expr, path):
    subprocess.run(["sed", "-i", expr, path], check=True)


def _contains(path, text):
    with open(path, errors="replace") as f:
        return any(text in line for line in f)


def lammps_ok(log_file):
    return _contains(log_file, "Total wall time:")


def cp2k_ok(log_file):
    return _contains(log_file, "PROGRAM ENDED AT")


def cp2k_dipole_abort(log_file):
    return _contains(log_file, "Dipole correction needs more vacuum space above the surface")


def check_cube(path, ref):
    """Guard against a truncated cube (quota / ENOSPC): CP2K would otherwise
    die much later with 'Bad value during floating point read'."""
    if not os.path.exists(path):
        fail(f"ERROR: {path} was not created.")
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(f.tell() - 1, 0))
        last = f.read(1)
    if last != b"\n":
        fail(f"ERROR: {path} is truncated (no trailing newline, "
             f"{os.path.getsize(path)} bytes). Out of disk space?")
    if os.path.getsize(path) < 0.99 * os.path.getsize(ref):
        fail(f"ERROR: {path} is truncated ({os.path.getsize(path)} bytes vs "
             f"{os.path.getsize(ref)} for {ref}). Out of disk space?")


def write_bias_profile(cfg: Config, amp_Ha: float, template="MDpot.cube"):
    """Write z_sig.cube: the bias profile of amplitude amp_Ha (Hartree)."""
    if cfg.bias_profile == "step":
        cube.cube_step(template, amp_Ha, cfg.z_step)
    else:
        cube.cube_sigmoid(template, amp_Ha, cfg.anode_z_pos, cfg.cathod_z_pos,
                          cfg.steepness)


# ---- reading planar-averaged potentials ----------------------------------
def _read_avg(file_path):
    vals = []
    with open(file_path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2:
                vals.append(float(p[1]))
    return vals


def _find_plateau(vals, start, direction, tol):
    """Walk outward from `start` until the profile goes flat."""
    n = len(vals)
    i = max(0, min(start, n - 2))
    while 0 <= i < n - 1:
        if abs(vals[i + 1] - vals[i]) <= tol:
            return vals[i]
        i += direction
    return None


def _plateau_or_window(vals, start, direction, label):
    """Plateau at the tightest tolerance that works; window average if none."""
    for tol in PLATEAU_TOLS:
        v = _find_plateau(vals, start, direction, tol)
        if v is not None:
            if tol != PLATEAU_TOLS[0]:
                log(f"WARNING: {label} plateau only found at tol {tol:g} "
                    f"(usual {PLATEAU_TOLS[0]:g}); profile is rough this frame.\n")
            return v
    w = PLATEAU_FALLBACK_WIDTH
    lo = max(min(start, len(vals) - 1) - w, 0)
    hi = min(max(start, 0) + w + 1, len(vals))
    if hi - lo < 3:
        return None
    log(f"WARNING: no {label} plateau at any tolerance; using the mean over "
        f"grid {lo}..{hi - 1} instead. Check {label}_grid.\n")
    return sum(vals[lo:hi]) / (hi - lo)


def read_pot_diff(file_path, anode_grid, cathode_grid):
    """Return phi_cathode - phi_anode in HARTREE, or None on failure."""
    try:
        vals = _read_avg(file_path)
        if len(vals) < 5:
            raise ValueError(f"{file_path} has only {len(vals)} rows.")
        pot_a = _plateau_or_window(vals, anode_grid, -1, "anode")
        pot_c = _plateau_or_window(vals, cathode_grid, +1, "cathode")
        if pot_a is None or pot_c is None:
            raise ValueError("Potential values not found within the specified grids.")
        return pot_c - pot_a
    except Exception as e:
        log(f"Error in read_pot_diff: {e}\n")
        return None


# --------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------
class _Resubmit(Exception):
    pass


class _Run:
    """State of one call of :func:`run` (progress bookkeeping + the stages)."""

    def __init__(self, cfg: Config, deadline: float):
        self.cfg = cfg
        self.deadline = deadline
        self.ran_any = False
        self.bias_ready = False
        self.prog = self._load_progress()

    # ---- progress / chaining ---------------------------------------------
    @staticmethod
    def _load_progress():
        if os.path.exists(PROGRESS_FILE):
            with open(PROGRESS_FILE) as f:
                return json.load(f)
        # Fresh run: reuse a pre-made heat (a qmml.restart copied here)
        # instead of heating again; the heat is bias-independent.
        first = "qm" if os.path.exists("qmml.restart") else "heat"
        return dict(cycle=0, stage=first, running=None, kills=0, durations={})

    def save_progress(self):
        tmp = PROGRESS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.prog, f, indent=1)
        os.replace(tmp, PROGRESS_FILE)     # atomic: never a half-written file

    def due(self, cycle, stage):
        """Heat only on cycle 0; on the resumed cycle, skip stages already done."""
        if stage == "heat" and cycle != 0:
            return False
        if cycle > self.resume_cycle:
            return True
        return STAGES.index(stage) >= STAGES.index(self.resume_stage)

    def enter(self, cycle, stage):
        """Stop for resubmission if `stage` probably won't finish in this job.
        The first stage of a job always runs, so the chain always progresses."""
        past = self.prog["durations"].get(stage, [])
        need = STAGE_MARGIN * max(past + [DEFAULT_STAGE_S[stage]]) + SAFETY_S
        left = self.deadline - time.time()
        if self.ran_any and left < need:
            log(f"[chain] {left:.0f} s left < {need:.0f} s needed for {stage} "
                f"of cycle {cycle}; exiting for resubmission.\n")
            raise _Resubmit
        self.prog["running"] = stage
        self.prog["t0"] = time.time()
        self.save_progress()
        self.ran_any = True

    def leave(self, stage, next_cycle, next_stage):
        dt = time.time() - self.prog.pop("t0")
        self.prog["durations"][stage] = (self.prog["durations"].get(stage, []) + [round(dt, 1)])[-5:]
        self.prog.update(cycle=next_cycle, stage=next_stage, running=None, kills=0)
        self.save_progress()

    # ---- external programs -------------------------------------------------
    def lammps_input(self, dst):
        """Copy lammpsInput to dst with nnp_model_dir written into its
        'nnp dir "..."' (whatever path or placeholder it had)."""
        cfg = self.cfg
        with open(cfg.lammpsInput) as f:
            text = f.read()
        if cfg.nnp_model_dir is not None:
            d = os.path.abspath(os.path.expanduser(cfg.nnp_model_dir))
            text, n = re.subn(r'(nnp\s+dir\s+)"[^"]*"', lambda m: f'{m.group(1)}"{d}/"', text)
            if n != 1:
                fail(f"ERROR: {cfg.lammpsInput} must contain exactly one "
                     f"'nnp dir \"...\"' (found {n}).")
        with open(dst, "w") as f:
            f.write(text)

    def run_lammps(self, input_file, tag):
        with open(f"summary/lammps_log/log_{tag}cycle.txt", "w") as out:
            subprocess.run([self.cfg.mpirun, self.cfg.lmp_executable, "-in", input_file],
                           stdout=out, stderr=subprocess.STDOUT, check=False)
        return f"summary/lammps_log/log_{tag}cycle.txt"

    def cp2k_input(self, cycle, alpha):
        cfg = self.cfg
        shutil.copy(cfg.cp2kInput, "cp2k_input.in")
        if cycle != 0:
            _sed("s/COORD_FILE_NAME data.cp2k/COORD_FILE_NAME runlammps.xyz/", "cp2k_input.in")
            _sed("/&DFT/a \\    &EXTERNAL_POTENTIAL\\\n        READ_FROM_CUBE T\\\n    &END EXTERNAL_POTENTIAL",
                 "cp2k_input.in")
        _sed(f"s/SURF_DIP_POS Dipc_position/SURF_DIP_POS {cfg.cp2k_dipc_pos}/", "cp2k_input.in")
        _sed(f"s/^\\( *ALPHA *\\).*/\\1{alpha}/", "cp2k_input.in")

    def run_cp2k(self, cycle):
        with open(f"summary/cp2k_log/log_{cycle}cycle.txt", "w") as out:
            subprocess.run([self.cfg.mpirun, self.cfg.cp2k_executable, "-i", "cp2k_input.in"],
                           stdout=out, stderr=subprocess.STDOUT, check=False)
        return f"summary/cp2k_log/log_{cycle}cycle.txt"

    # ---- stages --------------------------------------------------------------
    def stage_heat(self, cycle):
        cfg = self.cfg
        log("Heating LAMMPS...")
        self.lammps_input("lammps_heat.in")
        for expr in (f"s/run STEP/run {cfg.heatstep}/",
                     "s/fix             solvGrid elyte gridforce -1 1//",
                     "s/fix_modify      solvGrid energy yes//",
                     "s/grid            V_file.cube//",
                     "s/f_solvGrid//",
                     "s/fix NVT elyte nvt temp 300 300 100.0/fix NVT elyte nvt temp 10 300 100.0/"):
            _sed(expr, "lammps_heat.in")
        lg = self.run_lammps("lammps_heat.in", "heat")
        if not lammps_ok(lg):
            fail("LAMMPS calculation failed. Check the output file for details.")
        os.replace("Total.lammpstrj", "summary/heat.lammpstrj")
        os.replace("committee-energy.txt", "summary/txt/committee-energy_heat.txt")
        log("Done.\n")

    def stage_qm(self, cycle):
        cfg = self.cfg
        log("Running CP2K...")
        self.cp2k_input(cycle, cfg.alpha_base)
        lg = self.run_cp2k(cycle)
        if not cp2k_ok(lg):
            if not cp2k_dipole_abort(lg):
                fail("CP2K calculation failed. Check the output file for details.")
            log("CP2K calculation failed. It may be due to dipole correction. \n")
            # CP2K re-checks the vacuum region on every KS build, including the
            # wild intermediate densities early in the SCF, so a frame can abort
            # on a transient. Retry with gentler mixing: ALPHA only changes how
            # the SCF reaches the same answer, whereas moving the bias profile or
            # the dipole plane would change the physics. pot.cube is left alone.
            alphas = cfg.retry_alphas
            for n_try, alpha in enumerate(alphas):
                log(f"Trying again with gentler SCF mixing: ALPHA {alpha} "
                    f"({n_try + 1} / {len(alphas)})\n")
                self.cp2k_input(cycle, alpha)
                if cp2k_ok(self.run_cp2k(cycle)):
                    log(f"Succeeded with ALPHA {alpha}.\n")
                    break
            else:
                fail(f"All {len(alphas)} mixing retries failed. Stopping.")
        log("Done...")

    def stage_qmpp(self, cycle):
        cfg = self.cfg
        cube.cube_multi(cfg.cp2k_V_file, 2)               # Ha -> Ry for LAMMPS
        os.replace("multiplied.cube", f"V_ryd_{cycle}.cube")
        if os.path.exists(cfg.cp2k_e_file):               # already moved if rerun
            os.replace(cfg.cp2k_e_file, f"val_{cycle}.cube")

        cube.cube_avg(cfg.cp2k_V_file, 3)
        os.replace("cube.z.avg", f"summary/avg/qmV_{cycle}_au.avg")
        cube.cube_avg(f"val_{cycle}.cube", 3)
        os.replace("cube.z.avg", f"summary/avg/val_{cycle}.avg")

        # Diagnostic only: the potential difference right after the SCF.
        # The applied bias is never changed.
        if cycle > 0:
            cube.cube_sub("MDpot.cube", cfg.cp2k_V_file)  # CP2K potential has the inverse sign
            cube.cube_avg("subtracted.cube", 3)
            del_phi = read_pot_diff("cube.z.avg", cfg.anode_grid, cfg.cathode_grid)
        else:
            cube.cube_avg(cfg.cp2k_V_file, 3)
            del_phi = read_pot_diff("cube.z.avg", cfg.anode_grid, cfg.cathode_grid)
            if del_phi is not None:
                del_phi = -1.0 * del_phi                  # inverse sign convention
        if del_phi is None:
            fail("Potential values not found: no plateau near anode_grid="
                 f"{cfg.anode_grid} / cathode_grid={cfg.cathode_grid} in cube.z.avg.")
        log(f"post-SCF diagnostic: del_phi {del_phi * Ha2eV:+.5f} V\n")

    def stage_ml(self, cycle):
        cfg = self.cfg
        log("Running LAMMPS...")
        self.lammps_input("lammps_input.in")
        _sed("/read_data /c\\read_restart qmml.restart", "lammps_input.in")
        _sed(f"s/run STEP/run {cfg.runstep}/", "lammps_input.in")
        _sed(f"s/grid            V_file.cube/grid            V_ryd_{cycle}.cube/", "lammps_input.in")
        lg = self.run_lammps("lammps_input.in", cycle)
        if not lammps_ok(lg):
            fail("LAMMPS calculation failed. Check the output file for details.")
        os.replace("Total.lammpstrj", f"summary/trj/qmml{cycle}cycle.lammpstrj")
        os.replace("committee-energy.txt", f"summary/txt/committee-energy{cycle}cycle.txt")
        log("Done...")

    def stage_mlpp(self, cycle):
        cfg = self.cfg
        cube.dipc("MDrho.cube", cfg.dipc_dir, cfg.dipc_grid)   # physical sign convention
        check_cube("dipc.cube", "MDrho.cube")
        cube.chg2pot("dipc.cube", 3)                           # pot.cube in Ha
        os.replace("pot.cube", "MDpot.cube")
        check_cube("MDpot.cube", "MDrho.cube")
        if cfg.debugging:
            shutil.copy("MDpot.cube", f"summary/cube/MDpot{cycle}.cube")
        cube.cube_avg("MDpot.cube", 3)
        os.replace("cube.z.avg", f"summary/avg/elyt_V_{cycle}_au.avg")

        for name in (f"V_ryd_{cycle}.cube", f"val_{cycle}.cube"):
            if not os.path.exists(name):
                continue
            if cycle % cfg.savecube == 0:
                os.replace(name, f"summary/cube/{name}")
            else:
                os.remove(name)
        if cycle % cfg.saverestart == 0:
            shutil.copy("qmml.restart", f"summary/restart/qmml{cycle}cycle.restart")

        # Applied bias (constant): pot.cube = MDpot.cube + bias profile. The
        # profile depends only on fixed_bias_V and the grid, so it is built
        # once per run (MDpot.cube is read only for its grid header).
        if not self.bias_ready:
            write_bias_profile(cfg, cfg.fixed_bias_V / Ha2eV)
            os.replace("z_sig.cube", BIAS_CUBE)
            check_cube(BIAS_CUBE, "MDpot.cube")
            cube.cube_avg(BIAS_CUBE, 3)
            os.replace("cube.z.avg", "summary/avg/bias_profile_au.avg")
            log(f"Built {BIAS_CUBE} once for U = {cfg.fixed_bias_V:+.5f} V\n")
            self.bias_ready = True
        cube.cube_add(BIAS_CUBE, "MDpot.cube")
        os.replace("add.cube", "pot.cube")
        check_cube("pot.cube", "MDpot.cube")
        log(f"Cycle {cycle} completed.\n")

    # ---- main loop -------------------------------------------------------
    def go(self):
        cfg = self.cfg
        self.resume_cycle, self.resume_stage = self.prog["cycle"], self.prog["stage"]
        log("\n" + "=" * 72 + "\n"
            + f"== new run  {datetime.datetime.now():%Y-%m-%d %H:%M:%S}"
              f"  job {os.environ.get('SLURM_JOB_ID', '-')}"
              f"  resume: cycle={self.resume_cycle} stage={self.resume_stage}\n"
            + "=" * 72 + "\n")
        where = (f"step at z = {cfg.z_step:.4f} bohr" if cfg.bias_profile == "step"
                 else f"sigmoid {cfg.anode_z_pos}-{cfg.cathod_z_pos} bohr, k = {cfg.steepness}")
        log(f"CONSTANT-BIAS run, U = {cfg.fixed_bias_V:+.5f} V, {where}\n")

        if self.prog["running"] is not None:
            # The previous job died inside this stage (walltime or crash); it reruns.
            self.prog["kills"] += 1
            log(f"[chain] previous job was killed during {self.prog['running']} of cycle "
                f"{self.resume_cycle} ({self.prog['kills']} time(s)); rerunning it.\n")
            if self.prog["kills"] >= MAX_KILLS:
                self.save_progress()
                fail(f"[chain] {self.prog['running']} was killed {self.prog['kills']} "
                     f"times in a row; it does not fit in one job. Stopping the chain.")
            self.prog["running"] = None
            self.save_progress()

        stage_fn = dict(heat=self.stage_heat, qm=self.stage_qm, qmpp=self.stage_qmpp,
                        ml=self.stage_ml, mlpp=self.stage_mlpp)
        nxt = dict(heat=(0, "qm"), qm=(0, "qmpp"), qmpp=(0, "ml"), ml=(0, "mlpp"), mlpp=(1, "qm"))
        for cycle in range(self.resume_cycle, cfg.max_cycles):
            if self.due(cycle, "qm"):
                log(f"Starting cycle {cycle} of {cfg.max_cycles} \n")
            for stage in STAGES:
                if self.due(cycle, stage):
                    self.enter(cycle, stage)
                    stage_fn[stage](cycle)
                    dc, ns = nxt[stage]
                    self.leave(stage, cycle + dc, ns)
        log("Simulation completed.\n")


def run(cfg: Config, deadline: float | None = None) -> int:
    """Run (or resume) the QM/ML cycle loop in the current directory.

    Returns :data:`EXIT_DONE` (0) when all ``max_cycles`` are done, or
    :data:`EXIT_RESUBMIT` (99) when it stopped before a stage that would not
    finish by ``deadline`` (Unix time; default: env ``QMML_DEADLINE``, none if
    unset). Raises :class:`QMMLError` on a bad setting or a failed step.
    """
    cfg.check()
    if deadline is None:
        deadline = float(os.environ.get("QMML_DEADLINE", "inf"))
    for d in ("trj", "txt", "cube", "restart", "avg", "lammps_log", "cp2k_log"):
        os.makedirs(f"summary/{d}", exist_ok=True)
    try:
        _Run(cfg, deadline).go()
    except _Resubmit:
        return EXIT_RESUBMIT
    return EXIT_DONE


def main(argv=None) -> int:
    """``python run_qmml.py [input.yaml]``: load the settings file and run."""
    from .config import load_config
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else "input.yaml"
    try:
        return run(load_config(path))
    except QMMLError as e:
        sys.stderr.write(f"ERROR {e}\n")
        return 1
