# Run the CA1 demo

Start with [`ca1.ipynb`](ca1.ipynb). Run the cells in order to simulate a two-compartment CA1 neuron and plot the somatic and dendritic voltages. The notebook generates its input in code, so the demo needs no external data.

## Google Colab

1. Open or upload `ca1.ipynb` in Colab.
2. Upload `requirements.txt` via the Files sidebar to the runtime's working directory.
3. Run this in a setup cell, then run the simulation cells in order.

```python
%pip install -r requirements.txt
```

## Run locally

From the repository folder, using Python 3.12 on macOS or Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab
```

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt jupyterlab
.venv\Scripts\python.exe -m jupyterlab
```

Open `ca1.ipynb` and run all cells. For an offline demo, install the packages and open the notebook once before the presentation.

## Tested versions

The CA1 demo cells ran with Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, Matplotlib 3.10.8, and seaborn 0.13.2. The requirements list allows other versions so Colab can use compatible packages it already has.

These instructions cover the CA1 demo currently in the repository. Check the dependencies of each figure notebook as it is added, including the completed Figure 5 notebook stored separately.
