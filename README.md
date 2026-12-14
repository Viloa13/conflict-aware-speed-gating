# Queueing and Execution Effects of Conflict-Aware Speed Gating at Mixed-Traffic Intersections

Reproduction package v1.0.0

Fanke Qiu, Tao Yue, Yue Wang, Na Liu and Yuzhao Zhang

The six journal figures are in figures/. Task-level outcomes, paired estimates and the three-way command audit are in data/journal/. data/plans/ contains the four matched CAV rosters for seeds 93000–93039. data/task_plans.json contains the earlier cohorts. In zone_command_steps.csv each row is one aligned vehicle-step shared by the three gate lengths. Position and speed refer to the start of the control interval.

Install requirements.txt with Python 3.11 or later. The replay commands below use SUMO 1.27.1 on PATH with its bundled TraCI tools. Run from the repository root.

```sh
python -m pip install -r requirements.txt
python reproduce.py tasks
python reproduce.py statistics
python reproduce_c1.py
```

The commands above use the archived data. The following commands run the simulations in fresh output directories.

```sh
python -m scripts.run_route_a_c1 freeze --output-dir c1
python -m scripts.run_route_a_c1 run --output-dir c1 --workers 8
python -m scripts.analyze_route_a_c1 outcomes --output c1
python -m scripts.run_route_a_sensitivity prepare --archive c1 --output sensitivity
python -m scripts.run_route_a_sensitivity run --output sensitivity --workers 8
python -m scripts.analyze_route_a_sensitivity collect --output sensitivity --batch p7 p2 p4 p9 zone10 zone25 time10 time25
python -m scripts.analyze_route_a_sensitivity summarize --output sensitivity --tables journal_results
```

The first 120 replays regenerate the shared baseline. The penetration and gate sensitivity experiments add 360 and 160 replays, respectively.
