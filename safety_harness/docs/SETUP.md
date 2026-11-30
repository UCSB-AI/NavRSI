# Local development environment

From the repository root, with Conda installed:

```bash
cd safety_harness
conda env create -f environment.yml
cd ..
conda activate safety_harness
python -m pip check
python -m safety_harness --help
python -m unittest discover -s safety_harness/tests -v
```

The environment uses Python 3.11, installs this package in editable mode with
plotting dependencies, and disables Python user-site packages. Optional local
ShieldAgent inference dependencies are not installed; to use them, run
`python -m pip install -e './safety_harness[shield]'` from the repository root.

Real benchmark runs additionally require benchmark checkouts/data, configured
model endpoints and credentials supplied through environment variables. Some
integration tests skip when benchmark dependencies are unavailable. Passing
offline tests does not establish benchmark performance.

`utility_harness` has a separate environment; see its README and environment.yml.
