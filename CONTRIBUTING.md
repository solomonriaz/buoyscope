# Working on BuoyScope

Reproducible examples are especially helpful. For a browser issue, use **Copy link** to preserve the week, layout and map layer. For a model change, report which years and candidate sites the selection process could see.

## Fast checks

Start in the repository root with Python 3.11+ and Node.js 20+.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test,train,browser]"
ruff check buoyscope tests scripts
ruff format --check buoyscope tests scripts
python -m pytest -q
node --test tests/*.test.mjs
python -m playwright install --only-shell chromium
python -m scripts.check_site
python -m scripts.bundle
python -m scripts.check_site --url "file://$PWD/dist/BuoyScope.html" --offline
```

These checks use the shipped artifacts. They require no NOAA download. Omit the `train` extra to skip PyTorch-specific tests. An installed Chrome works with `python -m scripts.check_site --channel chrome`.

## What to check when changing code

- **Ingestion.** Test masking with a land value that is obviously implausible at sea. Perturb future values and verify the fitted reference stays fixed.
- **Inference.** Compare the NumPy batch solver with the browser’s sequential updates. Test an empty layout and a permutation of the same readings.
- **Search.** On small problems, compare every candidate and outage score with an independent dense solve.
- **Display.** Check the map on a phone and a desktop, then compare the RMSE with the exported CSV. Keep the generated HTML bundle working with the network disabled. Use Prettier 3 for browser modules, HTML and CSS.
- **Evaluation.** Use the validation period for model changes. If the published test results guide a new design, say so and keep any future evaluation separate.

See [METHOD.md](METHOD.md#reproduction) for the full experiment. The raw archive, virtual environment and temporary checkpoints stay outside Git.
