"""
qmml.py -- constant-bias QM/ML run (CP2K + LAMMPS) with the qmml_run package.

ALL SETTINGS LIVE IN input.yaml -- you do not need to edit this script.
Fill in the values marked CHECK there, then submit run.pbs.

    python qmml.py              # reads ./input.yaml
    python qmml.py my.yaml      # reads another settings file

The settings file is checked before anything runs: a missing CHECK value, an
unknown key (typo) or a wrong type stops the run with a message saying which.

Exit codes (used by run.pbs):
    0   all cycles done
    99  stopped before a stage that would not fit in this job (QMML_DEADLINE);
        run.pbs resubmits and the next job resumes from qmml.progress.json
    1   bad setting or a failed step (see QMMLoutput.txt)

Requires the QMML package for this Python ('pip install --user .' in the repo).
The same run from your own script:

    from qmml_run import load_config, run
    status = run(load_config("input.yaml"))
"""

import sys

from qmml_run import main

if __name__ == "__main__":
    sys.exit(main())
