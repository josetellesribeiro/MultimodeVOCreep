# MultimodeVOCreep

Identification of a **multimode variable-order (VO) fractional creep model** for
polymers, using an adaptation of the **Cross-Entropy (CE)** optimisation method.

The repository contains the Python code and 28 creep curves of three polymers
(PP, PVC and acetal) under different stress levels.

**Author:** José Geraldo Telles Ribeiro, Rio de Janeiro State University (UERJ). The author also
adapted the Cross-Entropy method to this application, starting from a MATLAB
Cross-Entropy code by Julio Cesar Basilio (see Acknowledgements).

---

## 1. Quick start (no previous Python experience needed)

### 1.1 Install Python

1. Download Python 3 (version 3.10 or newer) from <https://www.python.org/downloads/>.
2. **On Windows**, tick **"Add Python to PATH"** on the first installer screen
   before clicking *Install Now*.

To check the installation, open a terminal and type:

```
python --version
```

> **Where is the terminal?** Windows: search for "Command Prompt" or "PowerShell"
> in the Start menu. macOS and Linux: open the "Terminal" app.
> On macOS and Linux, type `python3` instead of `python` and `pip3` instead of `pip`.

### 1.2 Download this repository

On GitHub, click **Code → Download ZIP** and unzip it, or use
`git clone https://github.com/josetellesribeiro/MultimodeVOCreep.git`.
Then go to the folder in the terminal:

```
cd path/to/MultimodeVOCreep
```

> Tip (Windows): open the folder in File Explorer, click the address bar,
> type `cmd` and press Enter. A terminal opens inside the folder.

### 1.3 Install the required libraries

This only needs to be done once:

```
pip install -r requirements.txt
```

This installs `numpy`, `scipy`, `pandas` and `matplotlib`.

### 1.4 Run

```
python main.py
```

By default the program fits test `PP01` with 3 pairs. It prints the progress
every 10 iterations, then shows the identified parameters and opens three
figures. Close the figure windows to finish. One fit takes a few seconds.

### 1.5 Change the settings

All options are in the **SETTINGS** block at the top of `main.py`.
The simplest way to edit it is **IDLE**, the editor installed with Python:

1. Right-click `main.py` and choose **Edit with IDLE** (on Windows 11 it may be
   under "Show more options").
2. Change the values you want, for example `N_PAIRS = 4`.
3. Save with **Ctrl+S** and run with **F5**.

When editing, use a decimal point (`0.7`, not `0,7`), keep the quotes around
text (`VISCOUS = "eta"`) and do not change the spaces at the start of the lines.
Anything after `#` is a comment. Users coming from MATLAB may prefer **Spyder**
(installed with Anaconda), which has a similar layout.

---

## 2. Repository structure

```
MultimodeVOCreep/
├── main.py                   ← settings and execution (edit here)
├── vo_model.py               ← model equations
├── objective.py              ← objective function (F1 and F2)
├── cross_entropy.py          ← generic Cross-Entropy optimiser
├── tools/
│   └── convert_mat_to_csv.py ← converts MATLAB .mat files into CSV
├── data/
│   ├── catalog.csv           ← list of all tests
│   ├── Acetal/               ← Acetal01.csv ... Acetal10.csv
│   ├── PP/                   ← PP01.csv ... PP10.csv
│   └── PVC/                  ← PVC01.csv ... PVC08.csv
├── results/                  ← output files (created when the program runs)
└── requirements.txt
```

The code is split on purpose:

- `cross_entropy.py` **knows nothing about creep**: it minimises any function.
- `objective.py` compares a measured and a computed curve and works with **any model**.
- `vo_model.py` contains **only the equations** of this model.

To test another model (for example, a fractional Kelvin-Voigt model), only a new
model file is needed; the optimiser and the objective function stay the same.

---

## 3. Data

### 3.1 Tests

All tests were performed at 24 °C under constant stress.

In test PVC01, the initial plateau of the curve was replaced by a nearly horizontal
line to remove oscillations in the log-log derivative used by the objective
function (see the `notes` column of the catalog).

| Material | Tests | Stress (MPa) | Duration |
|---|---|---|---|
| PP     | PP01–PP10         | 1.4 to 14.0 (steps of 1.4)  | 0.18 to 1351 days |
| PVC    | PVC01–PVC08       | 5 to 40 (steps of 5)        | 0.01 to 7846 days |
| Acetal | Acetal01–Acetal10 | 2.5 to 25 (steps of 2.5)    | 1.7 to 1119 days  |

### 3.2 File format

Each test is a **CSV** file (comma-separated, decimal point) with two columns:

| column       | description                        | unit |
|--------------|------------------------------------|------|
| `time_d`     | time since the load was applied    | day  |
| `strain_pct` | creep strain                       | %    |

`data/catalog.csv` has one row per test:

| column          | description                        |
|-----------------|------------------------------------|
| `id`            | test identifier (e.g. `PP01`)      |
| `material`      | `PP`, `PVC` or `Acetal`            |
| `file`          | path of the CSV file inside `data/`|
| `stress_MPa`    | applied constant stress (MPa)      |
| `n_points`      | number of points                   |
| `t_start_d`     | first time (days)                  |
| `t_end_d`       | last time (days)                   |
| `temperature_C` | test temperature (°C)              |
| `notes`         | additional information             |

> ⚠️ Do not open and save the CSV files in a spreadsheet program configured for a
> language that uses a decimal comma: it may change the number format and damage
> the files. To look at them, use GitHub or a text editor.

### 3.3 Reading the data

**Python**

```python
import pandas as pd

catalog = pd.read_csv("data/catalog.csv")
curve = pd.read_csv("data/PP/PP01.csv")

t = curve["time_d"]          # days
strain = curve["strain_pct"] # %
stress = catalog.loc[catalog["id"] == "PP01", "stress_MPa"].item()   # MPa
```

**MATLAB**

```matlab
catalog = readtable('data/catalog.csv', 'TextType', 'string');
curve = readtable('data/PP/PP01.csv');

t = curve.time_d;            % days
strain = curve.strain_pct;   % %
stress = catalog.stress_MPa(catalog.id == "PP01");   % MPa
```

### 3.4 Adding new tests

New tests in the MATLAB format (variables `t` in days, `y` in % and `carga` in MPa)
can be added with:

```
python tools/convert_mat_to_csv.py path/to/folder_with_mat_files
```

The material and test number are read from the file name (e.g. `PP11_Creep.mat`
becomes `PP11`). The catalog is updated and the `temperature_C` and `notes`
columns already filled in are kept.

---

## 4. Model and settings

### 4.1 Equations

Creep compliance and strain under constant stress $\sigma$:

$$J(t) = \frac{(t/\tau)^{\beta(t)}}{\Gamma(\beta(t)+1)\,E}, \qquad
\varepsilon(t)\,[\%] = 100\,\sigma\,J(t)$$

Variable order, as a sum of $K$ sigmoids:

$$\beta(t) = \sum_{i=1}^{K} \beta_{f,i}\,\frac{s_i(t)}{s_i(t)+1}, \qquad
s_i(t) = \exp\!\big[\delta\,(\ln t - \ln\gamma_i - \ln 23.1)\big]$$

Each sigmoid is centred at $t \approx 23.1\,\gamma_i$.

Viscosity: $\eta = \tau E$. Therefore, together with $E$, either $\tau$ **or**
$\eta$ is identified; the other one is computed.

### 4.2 Objective function

$$F = G_1 F_1 + G_2 F_2$$

- $F_1$: error in $\log_{10} J$, weighted by $w_1(t)$;
- $F_2$: error in the log-log slope $d\log_{10}J/d\log_{10}t$, weighted by
  $w_2(t)$, only where the experimental slope is positive.

### 4.3 Settings in `main.py`

| setting | meaning | default |
|---|---|---|
| `TESTS` | tests to fit; wildcards allowed (`["PP*"]`, `["*"]`) | `["PP01"]` |
| `N_PAIRS` | number of pairs $(\beta_{f,i},\gamma_i)$: 1 to 4 | `3` |
| `VISCOUS` | identify `"tau"` or `"eta"` | `"tau"` |
| `DELTA` | sigmoid $\delta$ (fixed) | `0.7` |
| `E_RANGE` | range of $E$; `"auto"` = $E_0/3$ to $3E_0$, with $E_0$ from the first point | `"auto"` |
| `BETA_F_RANGE`, `TAU_RANGE`, `ETA_RANGE` | search ranges | see code |
| `GAMMA_RANGES` | ranges of $\gamma_i$, one per pair, for each `N_PAIRS` | 2, 3 and 4 pairs |
| `FIXED` | parameters kept fixed, and their values | none |
| `WEIGHT1`, `WEIGHT2` | weights $w_1(t)$, $w_2(t)$ | $t^{-1/2}$, $t^{+1/2}$ |
| `GAIN_F1`, `GAIN_F2` | gains $G_1$, $G_2$ | `15`, `5` |
| `NCE` | samples per iteration | `500` |
| `ALPHA` | fixed smoothing parameter | `0.15` |
| `SMOOTHING` | `"fixed"` or `"dynamic"` | `"fixed"` |
| `BETA_DYN`, `Q` | dynamic smoothing parameters | `0.9`, `9` |
| `RHO` | elite fraction | `0.05` |
| `MAXITER` | maximum number of iterations | `220` |
| `SEED` | random seed | `30081984` |
| `INITIAL_GUESS` | starting point for a refinement run | `None` (global search) |

**Ranges of γ.** The program uses the line of `GAMMA_RANGES` whose number equals
`N_PAIRS`. If there is no such line, `GAMMA_TOTAL_RANGE` is split into equal parts
(log scale) with a small overlap. If the line has a different number of ranges,
the program stops with an error message.

**Fixed parameters.** Values are given in the units of the parameter vector
(`log10` or `100*beta_f`). Example:

```python
FIXED = {"log10_tau": np.log10(1e-4)}
```

Valid names: `log10_E`, `100beta_f_1` … `100beta_f_K`,
`log10_gamma_1` … `log10_gamma_K`, and `log10_tau` (or `log10_eta`).

**Warnings.** At the end of each fit, the program lists the parameters that
finished within 1 % of the edge of their search range. This usually means the
range should be widened. A `beta_f` at zero is an exception: it may simply mean
that the corresponding pair is not needed.

---

## 5. Results

For test `PP01` with 3 pairs, the folder `results/` receives:

| file | content |
|---|---|
| `PP01_K3_parameters.csv` | identified parameters, F, F1, F2, misfit and warnings |
| `PP01_K3_curves.csv` | time, experimental and fitted strain, β(t) and each β_i(t) |
| `PP01_K3_strain.png` | experimental vs fitted strain |
| `PP01_K3_beta.png` | β(t) and its terms |
| `PP01_K3_convergence.png` | F along the iterations |

When several tests are fitted, `summary_K3.csv` collects the parameters of all of
them in one table, and the figures are only saved, not shown.

The misfit is $100\sqrt{\sum(\varepsilon_{fit}-\varepsilon_{exp})^2 / \sum\varepsilon_{exp}^2}$ (%).

---

## 6. Notes on the MATLAB version

This code is a translation of the author's MATLAB implementation. Differences:

- **Same objective function:** compared with a literal translation of the MATLAB
  function, the relative difference is about 10⁻¹³.
- **Random numbers:** the seed is the same, but the Python and MATLAB generators
  differ. Results are statistically equivalent, not identical digit by digit.
- **Truncated normal:** `scipy.stats.truncnorm` replaces `trandn`.
- **Direct minimisation:** the MATLAB code maximised $S=-F$; here $F$ is minimised.
- **NaN:** a sample with undefined $F$ counts as the worst one.
- **Best sample:** besides the final CE mean (the main result, as in MATLAB), the
  best sample evaluated during the search is reported.
- **Dynamic smoothing:** available as an option (`SMOOTHING = "dynamic"`).
- **Initial guess:** optional (`INITIAL_GUESS`); by default the search is global.

---

## 7. Acknowledgements

The Cross-Entropy code used as the basis for this work was written in MATLAB by
Julio Cesar Basilio.

## 8. License

*(to be defined — suggestion: MIT for the code and CC-BY 4.0 for the data)*

## 9. How to cite

See `CITATION.cff`, or use the **Cite this repository** button on GitHub.

## 10. Contact

José Geraldo Telles Ribeiro — jose.ribeiro@uerj.br — ORCID [0000-0001-9246-1573](https://orcid.org/0000-0001-9246-1573)
