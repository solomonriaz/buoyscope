# BuoyScope

**Where would you put 16 buoys to map the Pacific?** BuoyScope learns which parts of the ocean change together. Give it a handful of simulated temperature readings and it reconstructs the rest of the week’s map, estimates uncertainty and recommends where to measure next.

**[Open the interactive map](https://solomonriaz.github.io/buoyscope/)** &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [Run in Python](#run-in-python) &nbsp;·&nbsp; [Math and training](METHOD.md) &nbsp;·&nbsp; [Downloads](https://github.com/solomonriaz/buoyscope/releases)

[![BuoyScope compares a reconstruction of June 26, 2022 with the reference NOAA field. Drag the divider in the live demo to compare the maps.](results/preview.png)](https://solomonriaz.github.io/buoyscope/)

Drag the divider to compare the model with NOAA. Click a buoy to take it offline. Choose **Add best site** and watch where the model puts the next one. Switch to [November 1, 2015](https://solomonriaz.github.io/buoyscope/#w=2015-11-01) to see how the warm band along the equator changes the problem.

The entire experiment runs locally in your browser. The demo includes 417 historical weeks, a station editor, five map layers, shareable layouts and CSV export.

## Results

A fixed network of 16 sites chosen by the model reduced reconstruction error by **10.3% versus 64 random layouts**. It scored **0.507 °C RMSE** against **0.565 °C** for random placement. The paired 95% interval for the reduction was **8.5% to 12.2%** across resampled test years.

Even spacing was a strong alternative. It came within 0.3% at 16 sites and won at four. At 32 sites the model’s layout beat even spacing by 7.0%.

| Fixed network | 4 buoys | 8 buoys | 16 buoys | 32 buoys | 48 buoys |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random, pooled | 0.696 | 0.638 | 0.565 | 0.486 | 0.438 |
| Highest uncertainty | 0.695 | 0.660 | 0.601 | 0.498 | 0.458 |
| Farthest first | 0.689 | 0.650 | 0.543 | 0.456 | 0.398 |
| Even coverage | **0.634** | 0.637 | 0.508 | 0.447 | 0.387 |
| Greedy variance reduction | 0.659 | **0.587** | **0.507** | **0.416** | **0.371** |

Scores are area-weighted root mean square errors in °C. Lower is better. The same 1,971 ocean cells are scored every week and none can be used as sensor sites. A seasonal average alone scored 0.795 °C.

![RMSE versus sensor count and a map of how often each station appeared across five training seeds.](results/placement.svg)

**How stable is the design?** Five training runs improved on random placement by 9.6% to 11.2% at 16 buoys. They selected 40 distinct locations. No single site appeared in every run.

**How much does the neural network help?** Keeping the same random 16-site layouts, training the network lowered RMSE by 2.1% versus the identical kernel with all learned scales set to one. The improvement over inverse-distance weighting was 11.1%. These comparisons isolate the estimator. The table above isolates placement.

**What if a buoy fails?** On the primary 16-site layout, losing the station at 20°N, 128°W for the whole test period raised RMSE from 0.507 to 0.541 °C. A second search optimized for the worst possible single outage. Its predicted resilience improved, but its measured worst case came to 0.543 °C. [See the outage analysis.](METHOD.md#single-station-failures)

[Evaluation plan](PROTOCOL.md) · [Full benchmark](results/benchmark.json) · [Seed sensitivity](results/seeds.json) · [Outage scores](results/outages.json) · [Training history](results/training.json)

## How it works

1. **Learn the seasonal baseline.** Fit a seasonal cycle at each cell using only 1982–2009. The target is that week’s departure from the local seasonal average.
2. **Learn spatial relationships.** A 1,832-parameter PyTorch network controls the strength of 32 historical spatial modes and three local covariance kernels. Four blocked time folds teach it to predict hidden temperatures from sparse, noisy readings.
3. **Choose sites.** For each candidate the model computes the expected drop in uncertainty over all evaluation cells. An uncertain site is most useful when measuring it also tells us about many other locations.
4. **Check against history.** Condition the Gaussian process on just the selected readings. Compare the resulting map with the full historical field, which is kept separate from prediction.

The browser uses a sequence of rank-one updates. The Python implementation uses a Cholesky solve. The tests compare both approaches on identical readings and independently check the faster station-search formulas against direct recomputation.

## Run in Python

Python 3.11+, NumPy and SciPy are enough to use the released model. The package includes both the model and the replay data.

```sh
git clone https://github.com/solomonriaz/buoyscope.git
cd buoyscope
python -m venv .venv
source .venv/bin/activate
python -m pip install .
buoyscope --week 2015-11-01 --budget 16
buoyscope --week 2015-11-01 --drop 341
buoyscope --layout even --budget 32 --json
```

```python
from buoyscope.runtime import Lab

lab = Lab()
week = lab.replay("2022-06-26")
site, gain = lab.suggest(month=6, sites=week.sites)
print(week.rmse, lab.coordinates[site], gain)

# Supply your own anomaly readings in °C at three candidate IDs.
field = lab.predict(month=6, sites=[341, 327, 424], readings=[-0.8, -0.3, 0.1])
print(field.mean.shape, field.sd.shape)
```

Candidate IDs index `lab.coordinates`, in degrees east and north. Estimate arrays follow `lab.grid.xy`. The model expects anomalies relative to the fitted seasonal cycle. [Reproduce the training run](METHOD.md#reproduction) or [run the test suite](CONTRIBUTING.md).

For the browser app, serve the `docs` directory with `python -m http.server 8000 --directory docs` and open [localhost](http://localhost:8000/). A [standalone HTML version](https://github.com/solomonriaz/buoyscope/releases) also works offline.

## Scope and data

[NOAA OISST v2](https://psl.noaa.gov/data/gridded/data.noaa.oisst.v2.html) is a historical analysis that blends observations. BuoyScope samples that gridded analysis at virtual stations and adds noise. The experiment measures how well a model can recover **the same week’s historical field**. Forecast skill, realistic instrument drift, deployment costs and operational ocean monitoring are outside this evaluation.

The software and model use the [MIT License](LICENSE). Data were provided by NOAA Physical Sciences Laboratory, Boulder, Colorado. Coastlines come from Natural Earth. [Credits, data sources and font licenses](NOTICE.md).
