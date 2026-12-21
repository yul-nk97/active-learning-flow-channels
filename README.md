# Active learning for flow channel design

**Yuri Koide** · Scientific machine learning · Fluid dynamics · Parallel computing

Which channel geometries deserve an expensive simulation? Two convolutional neural networks predict skin friction and heat transfer. A particle swarm uses those predictions to explore new shapes. When the models disagree, or a channel looks especially promising, the workflow requests another label and retrains the models.

![Round two of the synthetic demo. Two of the three example channels are selected for different reasons.](docs/selection.svg)

**Explore the example without installing Python.** Download [the interactive report](examples/demo.html) and open the file in a browser. Select a round, then a point, to inspect its geometry, both predictions and the selection reason. The report works offline.

In round 2, compare `r02-g02-p07` with `r02-g02-p09`. The first had enough disagreement to qualify. The second fell below its generator's threshold but had one of the two highest predicted heat-transfer-to-friction ratios. Both received a label.

## My contributions

In my doctoral research at Karlsruhe Institute of Technology, I worked on the flow-channel application of Parallel Active Learning (PAL). My work connected particle swarm optimization, CNN inference, OpenFOAM evaluations and model retraining. I used ensemble disagreement to prioritize which geometries to simulate and fed the results back into the training set.

The underlying PAL framework and the research code were collaborative projects. This repository presents a **portable adaptation** of the channel application. The [source map](docs/research.md) identifies which parts follow the research code and which were written for this demonstration.

## Run locally

Use Python 3.10 or later in a fresh environment. From the project root on Linux or macOS, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m pal_fluid --seed 17 --rounds 4 --out run
python -m unittest discover -s tests -v
```

If NumPy and SciPy are already installed, you can run the last two commands directly from the project root. Choose a new output directory for each run. The program leaves existing directories untouched.

| File | What to look for |
| --- | --- |
| `run/index.html` | Select any channel to see why it did or did not receive a label. |
| `run/decisions.csv` | Compare the disagreement score, threshold and prediction for each candidate. Empty label cells indicate that no evaluation was requested. |
| `run/run.json` | Inspect all twelve control heights, the binary mask and each model's prediction for every candidate. |

### What the demo measures

The bundled [decision log](examples/decisions.csv) contains **96 candidate evaluations** across four rounds. The workflow requested **28 synthetic labels**, including four additional high-scoring candidates. With the 24 initial labels, the final training set contained 52 samples.

All of these numbers come from the example. The synthetic function uses channel openness and wall variation. It cannot validate physical performance, CFD savings or the accuracy of the research models.

### Optional MPI run

With an MPI runtime available, install the Python binding and run a coordinator with two label workers.

```bash
python -m pip install ".[mpi]"
mpiexec -n 3 python -m pal_fluid --mpi --out run-mpi
```

Both modes submit label requests while the next swarm positions are being prepared. The demo waits for the selected labels at the end of each round. In the research workflow, separate MPI workers handled inference, simulations and training on an HPC cluster.

## Read the code

| Question | Entry points |
| --- | --- |
| How do twelve parameters become a valid channel? | [Periodic splines and connectivity checks](pal_fluid/geometry.py) · [Particle swarm](pal_fluid/pso.py) |
| What makes a candidate worth evaluating? | [Selection and queue priority](pal_fluid/selection.py) · [Selection tests](tests/test_selection.py) |
| How are the CNNs trained on a CPU? | [Convolution and bootstrap training](pal_fluid/surrogate.py) · [Gradient checks](tests/test_surrogate.py) |
| How do labels return to the correct geometry? | [Workflow](pal_fluid/workflow.py) · [Integration tests](tests/test_workflow.py) |
| How were OpenFOAM results represented? | [Completed-case reader](pal_fluid/openfoam.py) · [Format and checks](docs/openfoam.md) |

## Related research

- Y. Koide and colleagues, [Machine learning for rapid discovery of laminar flow channel wall modifications that enhance heat transfer](https://doi.org/10.1063/5.0187783), *APL Machine Learning* (2024).
- C. Zhou, M. Neubert, Y. Koide and colleagues, [PAL — parallel active learning for machine-learned potentials](https://doi.org/10.1039/D5DD00073D), *Digital Discovery* (2025).
- Y. Koide and colleagues, [Shift and flip invariant CNNs for predicting laminar flow properties](https://doi.org/10.1063/5.0317297), *APL Machine Learning* (2026).

See [research credits](docs/research.md#credits-and-scope) for the relationship between this demonstration and those publications.
