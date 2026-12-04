"""
run_qmml.py -- constant-bias QM/ML run (CP2K electrodes + LAMMPS/MLFF electrolyte).

Runs qmml.run.run() with the settings in input.yaml. The electrodes are held at
the constant applied bias U = bias.fixed_bias_V for the whole run; the potential
difference is only measured and logged (no feedback).

    python run_qmml.py              # settings from ./input.yaml
    python run_qmml.py my.yaml      # settings from another file

Edit only input.yaml (values marked CHECK have no default); the file is checked
before anything runs. Output: QMMLoutput.txt (log) and summary/ (trajectories,
planar-averaged potentials, cubes, restarts). Progress is kept in
qmml.progress.json, so running again in the same folder resumes the run.

Exit codes (run.pbs resubmits on 99):
    0   all cycles done
    99  the next stage would not finish before QMML_DEADLINE; run again to resume
    1   bad setting or failed step (see QMMLoutput.txt)

Needs the QMML package installed for this Python (pip install . in the repo).
"""

import sys

from qmml.run import main

if __name__ == "__main__":
    sys.exit(main())
