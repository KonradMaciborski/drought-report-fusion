# drought-report-fusion

Code of the study *What a Report Adds and What a Language Model Takes: Drought Reports beside Estimates of Weekly Rain*
(Konrad J. Maciborski, manuscript in preparation).

A short report of drought is read by a language model beside a number: the usual rain of the season (C), an estimate of the week from a
satellite and a weather model (N), or that estimate after a rule in code has used the report once (U). Rain gauges of other people show
what the report is worth beside each number. The answer to both sources is compared with the number, with the answer of the same model to
the number alone and with its answer to the text alone.

**State.** The development stage on 441 earlier reports is finished; its results in `results/` are exploratory. The study on new reports has
not started. `study/study.json` holds the planned settings, which may still change before the start.

## Content
| Path | Content |
|---|---|
| `study/texts.py` | every word that a model can see: instructions, labels of the numbers, rules in the prompt and the eight sets of texts written for the study |
| `study/plan.py`, `study.json`, `config.py` | which questions are asked, how many, and the settings of the new sample |
| `study/run.py`, `parse.py` | asks a model, with a limit of cost and a record of every attempt; reads the answers |
| `study/measures.py` | estimates and their errors: every pair of state and month left out in turn, then every place, the larger error counts |
| `study/analyse.py`, `sources.py`, `classes.py` | tests, contrasts, repeated news, agreement of single answers with one source |
| `study/fuse.py` | the answer to both sources against the number, the number alone and the text alone; change of direction and its two parts |
| `study/explore.py` | exploratory tables: numbers of zero, classes at several tolerances, wet weeks, rules in the prompt against the same rule in code |
| `study/value.py`, `amounts.py`, `rules.py`, `curve-u.csv` | what a report is worth without any model; the numbers N and U and simple rules |
| `study/power.py`, `repower.py`, `chances.py`, `power-inputs.json` | chances of the tests, from the pilot and from the development stage |
| `study/test_study.py`, `test_new.py`, `synthetic.py`, `readers.py`, `world.py` | checks on invented data and invented readers |
| `study/check_fuse.py` | a second, separate program for the results of `fuse.py` |
| `calibration/weeks.py`, `curves.json` | the curves behind N, C and U, fitted on random weeks of 2014-2018 without any report |
| `results/` | aggregate results of the development stage |

### Files in `results/`
| File | Content |
|---|---|
| `sources.csv` | mean absolute error in mm and mean squared error of ln(1 + mm) of each source and of the answers, paired differences, change of direction |
| `analysis.csv` | shares O, M, J and their relatives, losses, repeated news, classes of answers, texts written for the study |
| `exploration.csv` | the tables of `explore.py` |
| `value.csv` | what a report and its text are worth beside C and N |
| `power.csv`, `chances.csv` | chances of the tests and of the secondary claims |

Intervals are 95% intervals. The unit is the report. Answers of the models are not independent observations.

## What is not included
The texts of the reports, their places and the answers to single reports. Some texts hold personal details, and it has not been established that
they may be passed on. The reports can be obtained from [CoCoRaHS](https://www.cocorahs.org) and from the public layer of the
Condition Monitoring Observer Reports of the National Drought Mitigation Center. The program that draws the new sample will be added when it is ready.

## Use
Python 3.11. On Windows set `PYTHONUTF8=1`.
```
python -m pip install -r requirements.txt
cd study
python test_study.py          # all checks, a few minutes; part=NAME runs one part
python test_new.py
python plan.py                # number of questions and cost of both stages
python texts.py               # all texts and one full question of every kind
```
None of these steps calls a model or needs a key.

The curves can be fitted again from public data of NOAA and NASA POWER (about 1,500 stations):
```
cd calibration
python weeks.py fetch geo=DIRECTORY raw=DIRECTORY
python weeks.py fit
```
`geo` holds `ghcnd-stations.txt` and `ghcnd-inventory.txt` of GHCN-Daily. The daily values of 18 stations could not be downloaded when the curves
were made; the program leaves them out as well, and `fit all` shows what they would change.

## Licence
Code: MIT. The licence does not cover data of third parties.
