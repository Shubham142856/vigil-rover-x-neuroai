# VIGIL-ROVER X

VIGIL-ROVER X is a PyBullet rover simulation for testing whether fruit-fly visual and heading circuits help a robot avoid collisions and recover its view around obstacles.

**Current result.** The P7.0 controller reached 8 of 18 goals on the original panel with zero body collisions. On 16 held-out chicanes it reached zero goals, made zero contacts and stalled permanently on 13 layouts. Simulator replay found a local bypass on every layout. The open question is whether the rover can select and complete a bypass using its onboard sensors within the episode time limit. [Project record and next experiment](VIGIL_NEURO_FINAL/PROJECT_RECORD.md)

## Find what you need

| I want to… | Start here |
| --- | --- |
| See which phases are complete and what comes next | [Development roadmap](ROADMAP.md) |
| Understand the design and biological sources | [Research plan](docs/design/NEURO_RESEARCH_PLAN.md) · [Source catalog](docs/design/Research_Resources.csv) |
| Find the simulator, perception code or controller | [Source guide](VIGIL_NEURO_FINAL/README.md) |
| See the rover encounter a chicane | Open the [interactive replay](runs/research-studio/chicane-75004.html) in a local browser |
| Find an experiment, its weights or its scores | [Results guide](runs/README.md) |
| Trace the latest GPU training run | [Kaggle training code](VIGIL_NEURO_FINAL/kaggle-p700-utility/train_p700.py) · [Pipeline script](run_p700_pipeline.ps1) · [Training log](runs/p700-threat-loop/gpu/training.json) |
| Review milestones and development decisions | [Project record](VIGIL_NEURO_FINAL/PROJECT_RECORD.md) · [Gate tracker](VIGIL_NEURO_FINAL/Implementation_Acceptance_Gates.csv) |

## Run a first check

For Antigravity work on this project, launch `.\rover-antigravity.ps1` from
`D:\rover`. This opens a separate IDE profile with its user data, extension
directory and process home under `D:\rover\.tools\antigravity`. Project
temporary files and Python library caches use `D:\rover\.cache` when run
through `rover-python.ps1`. Existing IDE sessions keep their original profiles.

From the configured Windows workspace, run the simulator tests. The PowerShell wrapper uses the local Python environment at `.tools/rover-env`.

On a fresh machine, pull LFS data files and recreate both local environments (`.tools/rover-env` and `.venv`) from the pinned specs:

```powershell
git lfs pull
.\setup-env.ps1
.\rover-python.ps1 -m unittest discover -s VIGIL_NEURO_FINAL -p "test_rover_sim.py" -v
```

For Linux/macOS, recreate `.tools/rover-env` and `.venv` with `micromamba env create -f environment-rover-env.yml -p .tools/rover-env` and `uv pip install -r requirements-venv.txt`.

Use `-p "test_*.py"` for the full regression suite. To inspect an existing run without submitting a Kaggle job, open the saved [paired evaluation](runs/p700-threat-loop/report.json).
