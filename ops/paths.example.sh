# The paths of this computer, for the scripts in ops/. Copy this file to a place outside the
# repository, fill it in, and name it in CRG_PATHS:   export CRG_PATHS=~/crg-paths.sh

# Where runs keep what they write: checkpoints, logs, their own copies of the code.
export CRG_HOME=/path/to/runs
# The recorded games, one folder for each recording. They need about 13 GB.
export CRG_GAMES=/path/to/games

# The programs. Everything here is mounted read-only into the sandboxes.
export CRG_PYTHON=/path/to/python3.12              # a Python of its own, with bin/ and lib/
export CRG_PACKAGES=/path/to/site-packages         # torch, onnxruntime, jpype1 and what the bots need
export CRG_JDK=/path/to/jdk                        # Java, to run crforge
export CRG_CRFORGE=/path/to/crforge                # crforge at the release, built
export CRG_TABLES=/path/to/tables                  # game tables, one folder for each data version
export CRG_TOWERBENCH=/path/to/towerbench-eval     # at b4301987
export CRG_TOWERBENCH_NEW=/path/to/towerbench-eval-new   # at 03d4b15, for one adapter
export CRG_ORT_GPU=/path/to/onnxruntime-gpu        # the package unpacked alone (1.26.0, CUDA 12)
export CRG_TRAIN_PYTHON=/path/to/venv/bin/python   # a Python whose torch has CUDA, for train.py

# Other people's bots. None is in this repository; docs/runs says where each comes from.
export CRG_BOTS=/path/to/bots/repos                # a folder for each bot's source
export CRG_BOT_WEIGHTS=/path/to/bots/weights
export CRG_NEW_BOTS=/path/to/bots/new              # the two teachers added on 28 December
export CRG_ADAPTERS=/path/to/adapters              # the files named in `open` of the configs

# What the scripts of this repository ask for (see the README).
export JAVA_HOME=$CRG_JDK
export CRFORGE_INSTALL=$CRG_CRFORGE/env/build/install/env
export CRFORGE_PYTHON=$CRG_CRFORGE/python
export CRFORGE_TABLES=$CRG_TABLES/16.635.8
export CARD_TABLE=/path/to/card_table.npz
