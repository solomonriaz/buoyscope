# BuoyScope methods

## What is being reconstructed?

Let $T_{it}$ be the weekly mean sea surface temperature at cell $i$ for a week starting on date $t$. The target $x_{it}=T_{it}-b_i(t)$ is an anomaly in °C. Each site observes $y_{jt}=x_{jt}+\epsilon_{jt}$, with independent Gaussian noise of standard deviation 0.10 °C. This is a simulation on an existing gridded analysis. Every map is reconstructed from its own readings, with no prior-week field.

### Source and split

[NOAA PSL](https://psl.noaa.gov/data/gridded/data.noaa.oisst.v2.html) provides weekly 1° OISST v2 analyses and an ocean mask. The source product already combines satellite and in situ observations. Its land temperatures include interpolated values. [The preparation code](buoyscope/data.py) retains 2° blocks only when all four source cells are ocean, then averages those four temperatures. The resulting rectangle spans 115°E to 75°W and 35°S to 35°N, including some adjacent seas. Scores cover the rectangle's 2,611 retained ocean cells as described below.

The files use the first day of the week as the time coordinate. The last start in the older file, 1989-12-28, overlaps the 1989-12-31 week. The former is omitted. [Source SHA-256 hashes, date boundaries and counts](results/data.json) are committed.

| Weekly starts | Maps | Purpose |
| --- | ---: | --- |
| 1982–2009 | 1,460 | Seasonal reference, spatial basis and neural training |
| 2010–2012 | 157 | Checkpoint and geographic baseline selection |
| 2013–2014 | 104 | Diagnostic interval rescaling |
| 2015–2022 | 417 | Final evaluation and interactive replay |

The 35 × 85 grid is indexed north to south, west to east, starting at zero. A candidate is an ocean cell on an odd row and even column. That leaves 640 candidate sites on a 4° lattice. All remaining 1,971 cells form a fixed evaluation set. The model may learn from earlier observations there. No weekly sensor layout can include those locations.

For historical replay, target anomalies and noise are separately rounded to 0.001 °C. The archive uses signed 16-bit millidegrees. Seed 7401 generates one noise value per week and candidate, reused for every method. The same NOAA fields are used as both reference and source for the virtual readings. This controlled setup omits instrument bias, drifting sensors, observation gaps and discrepancies between an instrument and a gridded estimate.

## The model

**Seasonal cycle.** Fit an intercept and sine/cosine pairs at frequencies one through four cycles per year by least squares, separately at each cell. Evaluate phase three days after the weekly start and account for leap years. Use only training dates to estimate the coefficients.

**Large-scale structure.** For $T$ reference weeks, stack the anomaly fields into $X$ with shape $T\times N$. Compute a truncated covariance factor $B=X^\top U_{32}/\sqrt{T}$, where $U_{32}$ contains the 32 leading eigenvectors of $XX^\top$. The first 32 empirical orthogonal functions explain approximately 81.5% of the aggregate training variance. The residual scale at each site is

$$
r_i^2=\max\left(10^{-8},\frac{1}{T}\sum_t X_{ti}^2-\sum_k B_{ik}^2\right).
$$

**Local structure.** Use anisotropic Matérn-3/2 correlations $L_h(i,j)=(1+d)\exp(-d)$ with

$$
d^2=3\left[\left(\frac{\lambda_i-\lambda_j}{a_h}\right)^2+\left(\frac{\phi_i-\phi_j}{b_h}\right)^2\right].
$$

Longitude $\lambda$ is continuous through 180°. The three east-west and north-south scale pairs, in degrees, are $(3,2.5)$, $(11,4.5)$ and $(19,13)$. These are regional angular approximations. A global application would need different geometry.

**Seasonal gates.** Partition $B$ into groups of columns 1, 2–4, 5–12 and 13–32. Add four residual components with variance fractions 0.45, 0.32, 0.15 and 0.08. The first three use the local kernels. The last is independent across cells. Each cell’s base kernels $K_g$ therefore represent four low-rank products, three scaled spatial correlations and a diagonal residual.

The network maps 15 inputs through two 32-unit SiLU layers and eight outputs. The inputs are longitude, latitude, absolute latitude, log standard deviation, mean climatology, first-harmonic amplitude, four group loading magnitudes relative to local standard deviation, residual fraction and two pairs of calendar harmonics. The calendar month comes from the weekly start date. See [the exact feature scaling](buoyscope/kernel.py).

For output $h_{ig}$, set $D_{g,ii}=\exp(1.3\tanh(h_{ig}))$. The latent covariance is

$$
K_m=\sum_{g=1}^{8}D_g K_g D_g .
$$

Each term is positive semidefinite because it is a diagonal transformation of a positive semidefinite kernel. All the scales start at one. The network has 1,832 trainable parameters. The historical basis and grid features are additional fitted state.

### Training

Each of four consecutive seven-year blocks in 1982–2009 supplies withheld maps for training. The seasonal cycle and empirical modes used to predict them are refitted on the other training years, with an additional 28-day exclusion on both sides. Each step draws one fold, one budget from 4, 8, 16, 24, 32 or 48, and a shared random configuration of observed and 192 distinct hidden cells across 16 sampled weeks. Training masks can use any ocean cell. The candidate lattice applies to evaluation and deployment.

The model differentiates through the Cholesky solve. The objective averages **marginal** Gaussian negative log likelihoods over the query cells, up to a constant. With posterior variance $v_i$ and mean $\mu_i$, the loss per query is

$$
\frac12\left(\log v_i + (x_i-\mu_i)^2/v_i\right).
$$

A penalty of 0.002 times the mean squared log scale regularizes the gates. Train with AdamW for 3,000 steps, weight decay 0.01, cosine learning rate from 0.003 to 0.00015 and gradient norm clipping at 1. Score every 100 steps on 72 fixed validation batches. Select minimum validation negative log likelihood. The [primary seed 19 run](results/training.json) selected step 1,700. A final basis from all training years supplies the frozen grid features for validation, calibration, test and browser inference.

## Conditioning and placement

For site set $S$, use the month-specific covariance $K$ and noise variance $\sigma^2$. Define $A=K_{SS}+\sigma^2 I$. Standard [Gaussian process conditioning](https://gaussianprocess.org/gpml/chapters/RW2.pdf) gives

$$
\mu=K_{:S} A^{-1}y_S,\qquad C=K-K_{:S} A^{-1}K_{S:}.
$$

The Python runtime uses triangular solves. The browser adds one site at a time. With conditional covariance column $c=C_{:j}$, divide by $\sqrt{C_{jj}+\sigma^2}$ to form a direction $u$. The mean changes by $u(y_j-\mu_j)/\sqrt{C_{jj}+\sigma^2}$ and the covariance by $-uu^\top$. Only these directions and the diagonal are needed for a given layout. That lets the app reuse work between weeks in the same month.

### What makes a good site?

Let $w_i$ be the normalized cosine of latitude on the evaluation cells and zero elsewhere. The drop in area-weighted posterior variance from adding a candidate $j$ is

$$
\Delta_j=\frac{\sum_i w_i C_{ij}^2}{C_{jj}+\sigma^2}.
$$

This follows by taking the weighted diagonal of the rank-one update. The score depends on uncertainty and correlation, so a high-variance location can have little influence elsewhere. It uses no target observations or reference temperatures. A high score predicts a reduction in expected variance under the model. Actual error on any one map may increase. This is a discrete form of [integrated variance design](https://arxiv.org/abs/1503.00021).

- **Year-round design.** At each step, average each candidate’s score across 12 calendar months with equal weights. Add the largest, remove it from consideration, and update all months. This greedy procedure has no guarantee of global optimality.
- **Monthly design.** Run separate greedy searches for each month, allowing the entire layout to change. The demo’s **Add best site** button uses the displayed month and currently active sites. Once edited, those sites stay fixed when the week changes.
- **Other designs.** Random uses 64 independent permutations of the candidates without replacement within a layout. Farthest-first starts near the area-weighted center and maximizes minimum chord distance on a sphere. Even coverage runs up to 40 weighted Lloyd iterations snapped to distinct candidate sites, initialized from farthest-first. Highest uncertainty maximizes the mean remaining marginal variance at a candidate.

### Single-station failures

This exploratory study follows the primary comparison. It reuses the same evaluation years. Suppose $P=A^{-1}$ and $W=K_{:S}P$. A block inverse gives the increase in integrated posterior variance when station $j$ disappears,

$$
\ell_j=\frac{\sum_i w_i W_{ij}^2}{P_{jj}}.
$$

The ordinary swap search maximizes integrated variance reduction averaged over months. The outage-aware variant subtracts the largest annual mean loss $\max_j \operatorname{mean}_m \ell_{jm}$. The same failed station stays offline across all months. Both start from the original 16-site network, evaluate every single-site replacement, accept the best improvement and stop after 32 swaps or a gain of at most $10^{-8}$ °C².

[The implementation](buoyscope/outages.py) precomputes a weighted Gram matrix of candidate covariance columns, then scores all possible additions after removing a site via a block inverse update. [Tests](tests/test_design.py) exhaustively compare the objective against direct refits on small synthetic grids. Final test errors use direct refits for all 16 outages per design.

| 16-site layout | Intact RMSE | Worst outage RMSE |
| --- | ---: | ---: |
| Original greedy | 0.5067 | 0.5415 |
| Even coverage | 0.5083 | 0.5409 |
| Ordinary swaps | 0.5054 | 0.5436 |
| Outage-aware swaps | 0.5115 | 0.5432 |

The outage-aware search improved its own model-based objective but did not improve the observed worst-case error over the original greedy design. The most damaging fixed outage was at 20°N, 128°W in all four layouts. [All outage results](results/outages.json).

## Evaluation and limitations

**Two different comparisons.** Placement comparisons keep the trained estimator unchanged. Interpolation comparisons keep each of the 64 random layouts unchanged across estimators. The zero-anomaly predictor ignores readings. Inverse-distance weighting uses a distance power of 2. The stationary Matérn baseline has a length of 14° in spherical chord distance scaled to degrees and one variance estimated from training data. These two hyperparameters minimize pooled validation RMSE over 24 fixed random 16-site networks. The empirical-mode baseline uses the same leading 32 modes and puts all remaining variance on the diagonal. The ungated model fixes the neural network's scales at one.

**Scoring.** The primary metric is $\sqrt{\operatorname{mean}_t\sum_i w_i(x_{it}-\mu_{it})^2}$. For random networks, average the squared residuals over all 64 layouts before taking the square root. Resample eight complete calendar years with replacement in 5,000 paired replicates, seed 519. The 2.5th and 97.5th percentiles summarize improvement relative to the comparator. The layouts stay fixed across replicates. Eight years are a small sample, and adjacent years can remain correlated. See [year-by-year results](results/benchmark.json).

**Probability calibration.** Under the original model, nominal 90% Gaussian marginal intervals covered 87.91% of the area-weighted, held-out cells for the fixed 16-site layout. We also fit a single standard deviation multiplier from the root mean squared standardized residual on 2013–2014. The multiplier of 0.9918 reduced test coverage to 87.61%. The browser displays the original model’s unscaled SD. Use it as a relative uncertainty estimate.

**Sensitivity.** Seeds 19, 23, 29, 31 and 37 independently initialize parameters, masks, sampled weeks and noise during training. The validation batches, source fields, replay readings and random comparison layouts stay fixed. [The five runs](results/seeds.json) give similar average gains while choosing different locations. These trials describe variation in the training procedure on this archive. Generalization to new ocean basins, different sensor noise and future climate conditions remains untested.

## Reproduction

Use a clean checkout because these commands regenerate the browser artifacts and reports. The reference run used Python 3.12.14, PyTorch 2.16.0, NumPy 2.5.5, SciPy 1.18.1 and netCDF4 1.7.6 on an Apple M4 CPU. Numerical libraries can change the last digits or alter choices between close candidates. No GPU is required.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[train,map,test]"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=3

python -m buoyscope.data
python -m buoyscope.train
python -m buoyscope.design
python -m buoyscope.evaluate
python -m buoyscope.outages
python -m buoyscope.export
python -m scripts.land
python -m scripts.seeds
python -m scripts.figure
python -m scripts.bundle
```

The downloader verifies the NOAA files before processing them. The source cache uses roughly 267 MiB. The [coastline script](scripts/land.py) fetches and verifies one Natural Earth archive. All intermediate files stay in `build/`. The project’s `results/` directory contains the reproducible reports. `scripts.bundle` creates a self-contained HTML file under `dist/`.

To skip fitting, extract `buoyscope-checkpoints.zip` from the [release](https://github.com/solomonriaz/buoyscope/releases) in a fresh checkout. Run `python -m buoyscope.data` and then `python -m buoyscope.evaluate` and `python -m buoyscope.outages`. The optional sensitivity script always trains the four extra seeds again.

For inference or replay, [the wheel and demo](https://github.com/solomonriaz/buoyscope/releases) already include the learned basis, neural weights, 417 held-out anomaly maps and 640 readings per week. [Local checks and contributions](CONTRIBUTING.md) cover Python, JavaScript, the online app and the offline build.

## Background

- [Reynolds et al., An Improved In Situ and Satellite SST Analysis for Climate](https://journals.ametsoc.org/abstract/journals/clim/15/13/1520-0442_2002_015_1609_aiisas_2.0.co_2.xml) describes the underlying NOAA analysis.
- [Rasmussen and Williams, Gaussian Processes for Machine Learning, Chapter 2](https://gaussianprocess.org/gpml/chapters/RW2.pdf) covers regression and posterior uncertainty.
- [Gorodetsky and Marzouk, Mercer kernels and integrated variance experimental design](https://arxiv.org/abs/1503.00021) discusses minimizing integrated posterior variance.
