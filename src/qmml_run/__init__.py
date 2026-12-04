"""qmml_run — QM/ML electrochemistry driver (LAMMPS + CP2K cycle loop).

Part of the QMML distribution. The electrodes are held at a constant applied
bias (``fixed_bias_V``); the potential difference is only measured and logged.
Provides the :class:`Config` dataclass, the YAML loader :func:`load_config`,
the :func:`run` driver, and the in-process cube :mod:`~qmml_run.pipeline`.

    from qmml_run import load_config, run
    run(load_config("input.yaml"))           # 0 = done, 99 = resubmit

    from qmml_run import Config, run         # or build the settings in Python
    run(Config(fixed_bias_V=1.0, anode_z_pos=..., cathod_z_pos=..., ...))
"""

from __future__ import annotations

from .config import Config, QMMLError, load_config
from .driver import EXIT_DONE, EXIT_RESUBMIT, main, run
from . import pipeline

__all__ = ["Config", "QMMLError", "load_config", "run", "main",
           "EXIT_DONE", "EXIT_RESUBMIT", "pipeline"]
