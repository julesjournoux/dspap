# Forecasting road congestion in Lyon from floating car data

Group project for the course *Data Science Principles and Applications* (DSPAP), 2026–2027.

- **Supervisor:** Angelo Furno, Emob-lab
- **Question:** will a road link in Lyon be congested in 30 minutes?

## Team

| Name | GitHub |
| :--- | :--- |
| Lisa Van Der Puijl | [lisavanderpuijl](https://github.com/lisavanderpuijl) |
| Enzo Gramaglia | [Enzo-Gramaglia](https://github.com/Enzo-Gramaglia) |
| Jules Journoux | [julesjournoux](https://github.com/julesjournoux) |
| Nicolas Lapierre | [llanicolaslapierre-byte](https://github.com/llanicolaslapierre-byte) |
| Adel Said | [adelsaid94](https://github.com/adelsaid94) |

## Project summary

We use GPS positions of vehicles (floating car data) recorded in the Lyon area. For each road link and
each 15-minute period, we compute the median speed of the vehicles. We divide it by the free-flow speed
of the link, which is the 85th percentile of its speeds on the training days. When this ratio is below
0.6, the link is **congested**.

The model predicts whether a link will be congested **30 minutes later**. It is a single decision tree
(`DecisionTreeClassifier`, `max_depth=8`, `min_samples_leaf=500`), tuned with `GridSearchCV` and
`TimeSeriesSplit`. We compare it with three simple rules: always "free-flow", "same state as now"
(persistence), and "usual state of this link at this time" (historical mean).

Results of the report, on 5 test days that the model never saw (ROC-AUC: 0.5 = random, 1 = perfect):

| Model | ROC-AUC | Recall | Precision |
| :--- | :---: | :---: | :---: |
| Always "free-flow" | 0.500 | 0.000 | 0.000 |
| Persistence | 0.763 | 0.644 | 0.647 |
| Historical mean | 0.874 | 0.596 | 0.700 |
| Decision tree | 0.904 | 0.676 | 0.700 |

The tree is the best model at horizons of 15, 30 and 60 minutes and for congestion thresholds from
0.5 to 0.7. The report (`Rendu_final.pdf`) gives the full results.

## Repository structure

```
dspap/
|-- README.md
|-- Rendu_final.pdf                      final report
|-- requirements.txt                     Python packages
|-- notebooks/main_final_project.ipynb   the notebook that runs everything
|-- src/                                 functions used by the notebook
|   |-- config.py        paths, calendar and every parameter
|   |-- data.py          loading of the daily files and of the road network
|   |-- profiles.py      speed profiles and imputation
|   |-- congestion.py    aggregation, free-flow speed, ratio, congestion label
|   |-- sensibility.py   sensitivity of the label to theta and k
|   |-- prediction.py    forecasting: cells, link graph, baselines, decision trees
|   |-- ranking.py, plots.py, congestion_anim.py
|-- data/                                raw daily files and road network (not in git)
`-- data_processed/                      cache written on the first run (not in git)
```

## Installation

We used Python 3.14 (other versions are not tested). In a terminal, at the root of the repository:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

## Data

The data are not in the repository because they are too large (more than 4 GB). Each team member
keeps a local copy. The data come from the course (archive `data_for_projects.zip`, folder `fcd_data`). Copy the files directly into `data/`, not into a sub-folder:

- one file per day, `data/YYYY-MM-DD.csv`, from `2019-11-04` to `2020-03-24`, without header and with the
  columns `deviceID, lat, lon, speed, heading, datetime, link_id` (anonymised GPS positions, NAVTEQ `LINK_ID`);
- the road network in `data/Lyon SIG/`.

The days cover three periods:

- 4-17 November 2019: normal traffic.
- 3-9 February 2020: normal traffic, before COVID-19.
- 11-24 March 2020: the first COVID-19 lockdown starts on 17 March 2020.

The forecasting models use only the weekdays before 16 March 2020 (18 days), because traffic during the
lockdown is not normal.

## How to reproduce the results

1. Install the packages (see [Installation](#installation)).
2. Put the data in `data/` (see [Data](#data)).
3. Start Jupyter from the repository root (or from `notebooks/`) and run `notebooks/main_final_project.ipynb`
   from top to bottom, with the kernel of the `.venv` environment (in VS Code, choose it with "Select Kernel").

The first run reads every daily file and writes a cache in `data_processed/`, which takes a while; the
next runs reuse it. All paths are relative to the repository, nothing needs to be edited. A full run took about 15 minutes on one of our machines.

The results are displayed in the notebook and are not written to files: the final table is in section 3.8 and the robustness checks are in section 3.9.

### Note on the numbers

The notebook reproduces the method and the conclusions of the report, but its figures differ slightly from those printed in the report (for example ROC-AUC 0.909 instead of 0.904 for the final tree). After the report was written, we tested other values for some parameters, such as the minimum number of observations per cell and the speed used for the label. The ranking of the models is the same: the final tree beats the historical mean, which beats persistence.

## Report and code

| Report | Notebook section | Code |
| :--- | :--- | :--- |
| 3.1-3.2 Cleaning, missing values | 0 | `src/data.py`, `src/profiles.py` |
| 3.3 Congestion label | 1 and 2 | `src/congestion.py`, `src/sensibility.py` |
| 4 Methods, 5 Results | 3 | `src/prediction.py` |
| Lockdown comparison, conclusions | 4 and 5 | `src/congestion.py`, `src/plots.py` |

Two definitions of congestion appear, as in the report. In section 3.3 (notebook sections 1 and 2) a link is
congested when its speed is below 60 % of the free-flow speed for at least k = 2 consecutive 15-minute
intervals, the free-flow speed being learnt on the training week. For the forecasting of sections 4 and 5
(notebook section 3) there is no minimum duration and the free-flow speed is learnt on the training days of
the forecasting split. The parameters are in `src/config.py`.

## Use of AI tools

We used generative AI (Claude, by Anthropic) as an assistant during this project, in particular for: using Git (cleaning branches, merging, writing commit messages), producing figures, writing mathematical formulas in LaTeX, and debugging code. All results were checked by the team members, who take full responsibility for the content of this repository and of the report.
