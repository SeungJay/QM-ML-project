"""Settings of a QM/ML run: the :class:`Config` dataclass and its YAML loader.

A run is described by one :class:`Config`. Build it in Python, or read it from
a settings file with :func:`load_config` (the ``input.yaml`` of
``example/5_qmmlrun``). The YAML file is grouped into sections; every key in a
section is a :class:`Config` field of the same name::

    programs:          mpirun, lmp_executable, cp2k_executable
    files:             lammpsInput, nnp_model_dir, cp2kInput, cp2k_V_file, cp2k_e_file
    bias:              fixed_bias_V, bias_profile, anode_z_pos, cathod_z_pos,
                       z_step_pos, steepness
    potential_reading: anode_grid, cathode_grid
    run:               max_cycles, runstep, heatstep, savecube, saverestart
    dipole:            dipc_dir, dipc_grid, cp2k_dipc_pos
    scf:               alpha_base, d_alpha, n_try_alpha
    debugging:         (top level)

Units: z positions in bohr, bias in volts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields


class QMMLError(RuntimeError):
    """A run stopped because of a bad setting or a failed step."""


@dataclass
class Config:
    """All inputs for a QM/ML run. Fields left as ``None`` must be set by you."""

    # external programs
    mpirun: str = "srun"
    lmp_executable: str = None
    cp2k_executable: str = None

    # input templates / committee model / CP2K output cube names
    lammpsInput: str = "base.in.lammps"
    nnp_model_dir: str = None      # folder with nnp-data-1, ...; written into
                                   # 'pair_style ... nnp dir "..."' of lammpsInput
    cp2kInput: str = "base.cp2k.in"
    cp2k_V_file: str = None        # <PROJECT>-V_hartree.cube-v_hartree-1_0.cube
    cp2k_e_file: str = None        # <PROJECT>-Val_den.cube-ELECTRON_DENSITY-1_0.cube

    # applied bias (constant over the run; no feedback)
    fixed_bias_V: float = None     # applied bias U (V)
    bias_profile: str = "step"     # "step" (sharp step) or "sigmoid" (smooth ramp)
    anode_z_pos: float = None      # bohr
    cathod_z_pos: float = None     # bohr
    z_step_pos: float = None       # step only: bohr; None -> midway between electrodes
    steepness: float = None        # sigmoid only

    # reading the potential difference (diagnostic)
    anode_grid: int = None         # z grid index at the anode (plateau search start)
    cathode_grid: int = None       # z grid index at the cathode

    # run length and output
    max_cycles: int = None
    runstep: int = None            # LAMMPS MD steps per cycle
    heatstep: int = 30000          # LAMMPS heating steps (cycle 0 only)
    savecube: int = 1000           # keep QM cubes every this many cycles
    saverestart: int = 100         # keep the LAMMPS restart every this many cycles

    # dipole correction
    dipc_dir: int = 3              # 1=x, 2=y, 3=z
    dipc_grid: int = 10            # grid index of the correction plane
    cp2k_dipc_pos: float = 0.0     # SURF_DIP_POS written into the CP2K input (Angstrom)

    # CP2K SCF mixing (ALPHA) and retries on a dipole-correction abort
    alpha_base: float = 0.1        # ALPHA for the normal run
    d_alpha: float = 0.0125        # step down on each retry
    n_try_alpha: int = 7           # number of retries (values <= 0 dropped)

    debugging: bool = False        # also keep MDpot.cube every cycle

    # ------------------------------------------------------------------
    @property
    def z_step(self) -> float:
        """z of the step (bohr): z_step_pos, or midway between the electrodes."""
        if self.z_step_pos is not None:
            return self.z_step_pos
        return (self.anode_z_pos + self.cathod_z_pos) / 2.0

    @property
    def retry_alphas(self) -> list:
        """ALPHA values tried after a dipole-correction abort, below alpha_base."""
        return [a for a in (round(self.alpha_base - (n + 1) * self.d_alpha, 6)
                            for n in range(self.n_try_alpha)) if a > 0]

    def check(self) -> None:
        """Raise QMMLError listing every missing or inconsistent setting."""
        errors = []
        for name in ("lmp_executable", "cp2k_executable", "cp2k_V_file",
                     "cp2k_e_file", "fixed_bias_V", "anode_grid", "cathode_grid",
                     "max_cycles", "runstep"):
            if getattr(self, name) is None:
                errors.append(f"'{name}' is required")
        if self.bias_profile not in ("step", "sigmoid"):
            errors.append(f"bias_profile must be 'step' or 'sigmoid', not {self.bias_profile!r}")
        elif self.bias_profile == "step":
            if self.z_step_pos is None and None in (self.anode_z_pos, self.cathod_z_pos):
                errors.append("step bias: set z_step_pos, or anode_z_pos and cathod_z_pos "
                              "(the step goes midway)")
        elif None in (self.steepness, self.anode_z_pos, self.cathod_z_pos):
            errors.append("sigmoid bias: set steepness, anode_z_pos and cathod_z_pos")
        if self.nnp_model_dir is not None:
            d = os.path.expanduser(self.nnp_model_dir)
            if not os.path.isdir(d):
                errors.append(f"nnp_model_dir '{d}' is not a directory")
            elif not any(x.startswith("nnp-data-") for x in os.listdir(d)):
                errors.append(f"nnp_model_dir '{d}' has no nnp-data-* folders -- point it "
                              f"at the committee model (e.g. .../final_model)")
        for name in ("savecube", "saverestart", "max_cycles", "runstep"):
            v = getattr(self, name)
            if v is not None and v < 1:
                errors.append(f"'{name}' must be >= 1")
        if errors:
            raise QMMLError("bad settings:\n  - " + "\n  - ".join(errors))


# ----------------------------------------------------------------------
# YAML settings file
# ----------------------------------------------------------------------
REQUIRED = object()   # marker: no default, must be set in the file

# section -> key -> (type, default).  Section None = top-level keys.
SETTINGS_SPEC = {
    "programs": {
        "mpirun":          (str, "srun"),
        "lmp_executable":  (str, REQUIRED),
        "cp2k_executable": (str, REQUIRED),
    },
    "files": {
        "lammpsInput":   (str, "base.in.lammps"),
        "nnp_model_dir": (str, REQUIRED),
        "cp2kInput":     (str, "base.cp2k.in"),
        "cp2k_V_file":   (str, REQUIRED),
        "cp2k_e_file":   (str, REQUIRED),
    },
    "bias": {
        "fixed_bias_V": (float, REQUIRED),
        "bias_profile": (str, "step"),
        "anode_z_pos":  (float, REQUIRED),
        "cathod_z_pos": (float, REQUIRED),
        "z_step_pos":   (float, None),     # None -> midway between electrodes
        "steepness":    (float, None),     # sigmoid only
    },
    "potential_reading": {
        "anode_grid":   (int, REQUIRED),
        "cathode_grid": (int, REQUIRED),
    },
    "run": {
        "max_cycles":  (int, REQUIRED),
        "runstep":     (int, REQUIRED),
        "heatstep":    (int, 30000),
        "savecube":    (int, 1000),
        "saverestart": (int, 100),
    },
    "dipole": {
        "dipc_dir":      (int, 3),
        "dipc_grid":     (int, 10),
        "cp2k_dipc_pos": (float, 0.0),
    },
    "scf": {
        "alpha_base":  (float, 0.1),
        "d_alpha":     (float, 0.0125),
        "n_try_alpha": (int, 7),
    },
    None: {
        "debugging": (bool, False),
    },
}
assert {k for s in SETTINGS_SPEC.values() for k in s} == {f.name for f in fields(Config)}


def _convert(where, value, typ):
    """Check/convert one value; int accepted for float, nothing else coerced."""
    if typ is float and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if typ is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if typ is bool and isinstance(value, bool):
        return value
    if typ is str and isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return str(value)
    raise ValueError(f"{where}: expected {typ.__name__}, got {value!r}")


def load_config(path: str = "input.yaml") -> Config:
    """Read and validate a YAML settings file and return a :class:`Config`.

    Every problem is reported at once (missing CHECK value, unknown key,
    wrong type). A relative ``files.nnp_model_dir`` is taken from the folder
    of the settings file.
    """
    try:
        import yaml
    except ImportError as e:
        raise QMMLError("PyYAML is missing: re-install QMML ('pip install .') "
                        "or 'pip install pyyaml'") from e
    if not os.path.exists(path):
        raise QMMLError(f"settings file '{path}' not found")
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise QMMLError(f"{path} must be a YAML mapping (key: value)")

    errors, out = [], {}
    sections = [k for k in SETTINGS_SPEC if k is not None]
    top_keys = SETTINGS_SPEC[None]
    for key in raw:
        if key not in sections and key not in top_keys:
            errors.append(f"unknown entry '{key}' (allowed: {', '.join(sections + list(top_keys))})")
    for section, spec in SETTINGS_SPEC.items():
        if section is None:
            block, prefix = raw, ""
        else:
            block, prefix = raw.get(section) or {}, f"{section}."
            if not isinstance(block, dict):
                errors.append(f"'{section}' must contain 'key: value' lines")
                continue
            for key in block:
                if key not in spec:
                    errors.append(f"unknown key '{prefix}{key}' (allowed: {', '.join(spec)})")
        for key, (typ, default) in spec.items():
            value = block.get(key, default)
            if value is REQUIRED:
                errors.append(f"'{prefix}{key}' is required (marked CHECK)")
            elif value is None:
                if default is not None:
                    errors.append(f"'{prefix}{key}' is empty")
                out[key] = None
            else:
                try:
                    out[key] = _convert(f"'{prefix}{key}'", value, typ)
                except ValueError as e:
                    errors.append(str(e))
    if errors:
        raise QMMLError(f"in {path}:\n  - " + "\n  - ".join(errors))

    # committee model: relative paths are taken from the settings-file folder
    out["nnp_model_dir"] = os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(path)), os.path.expanduser(out["nnp_model_dir"])))
    cfg = Config(**out)
    try:
        cfg.check()
    except QMMLError as e:
        raise QMMLError(f"in {path}: {e}") from None
    return cfg
