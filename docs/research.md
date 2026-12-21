# How the research workflow maps to this demo

In the channel study, a candidate was a vector of twelve control heights. The simulation provided a skin friction coefficient (Cf) and a Stanton number (St). The particle swarm sought to maximize the Reynolds analogy factor RA = 2 St / Cf. Predictions helped decide which designs to evaluate next.

## Research architecture

```mermaid
flowchart TD
    G["Particle swarms"] -->|Control heights| X["Exchange"]
    X -->|Candidate batches| P["CNN inference"]
    P -->|Cf and St per model| X
    X -->|Predictions with selected entries masked| G
    X -->|Selected geometries| M["Manager and pending queue"]
    M -->|Available worker| O["OpenFOAM cases"]
    O -->|Geometry and labels| M
    M -->|Batches of returned results| L["Filter and retrain"]
    L -->|Updated weights| P
    L -->|New scores for pending geometries| M
```

The supplied configuration assigns two control ranks, five generators, two predictors, sixty OpenFOAM workers and two trainers. A generator handles 60 particles. Those are settings for the research application, not benchmark results or requirements for this example. Generation and prediction use collective operations. Simulation requests are assigned to available workers and retraining can overlap with screening.

## Source map

The reference is the AiMat group's `PAL_fluid` channel application, branch `yuri_develop`, snapshot `3cd5f0a6e5b8`. Paths in the first column are relative to that research project. This package runs without a checkout of the original project.

| Research component | Retained behavior | Portable implementation |
| --- | --- | --- |
| `flow_channel/PSO/nurbs.py` and `pparameters.py` | Twelve independent heights, solid boundaries, threshold 0.15, rejection of disconnected or nearly blocked channels | [Geometry](../pal_fluid/geometry.py) samples a periodic cubic spline at 32 × 128. An optional Splipy path follows the original control layout and calls. |
| `flow_channel/generator.py` | Personal and swarm bests, inertia, velocity bounds and mask repair | [PSO](../pal_fluid/pso.py) uses a local random generator and bounded retries. It checks admissible Cf from the first evaluation, keeps a swarm across rounds and uses no shared flag files. |
| `flow_channel/utils.py` | Per-generator quantile, floor and cap, extra high-RA candidates after an update, zero feedback for selected entries, pending-queue reprioritization | [Selection](../pal_fluid/selection.py) makes the update event explicit. The portable score and thresholds are defined below. The separate queue helper is tested independently. |
| `flow_channel/model.py` and `setting/invariant_cnn.py` | Paired outputs, two separately bootstrapped predictors and warm-start training | [CPU CNN](../pal_fluid/surrogate.py) trains a compact network in NumPy. The original channel configuration instantiates StandardCNN. The invariant CNN study is a separate publication. |
| `flow_channel/oracle.py`, `PSO/runOF.py` and `OpenFOAM/OF_Ref/scripts/readLog.py` | NS output columns, derived RA and valid training ranges | [Reader](openfoam.md) checks an existing completed case. The [demo oracle](../pal_fluid/oracle.py) supplies synthetic labels independently. |
| `main.py`, `interface.py` and `al_setting.py` | Separation of candidate generation, prediction, labeling and retraining | [Coordinator](../pal_fluid/workflow.py) submits futures to threads or MPI and joins by candidate index. Training proceeds once per round on the coordinator. |

The default SciPy geometry uses periodic cubic basis functions in the streamwise direction. With the optional geometry dependency installed, `rasterize(parameters, (128, 512), backend="splipy")` follows the reference construction. The two paths can produce different masks. Numerical equivalence with the original solver inputs has not been validated.

## Why a channel gets a label

The reference archive calls an external uncertainty helper whose definition is absent. This demo makes the replacement rule explicit. For each of Cf and St, divide the population standard deviation across models by the absolute ensemble mean, floored at 1e-12. The score is the root mean square of those two relative deviations. Its units are dimensionless. It measures disagreement and has no calibration as an error probability.

1. For each swarm, take the larger of zero and the 80th percentile of its scores. Select up to three particles at or above this threshold.
2. Starting in round 2, compute RA using the **ratio of the ensemble means**. Add the top two valid entries across both swarms. The research application considered ten. A slot already selected in step 1 counts once, with no backfill.
3. Return zero feedback for the selected particles. Their surrogate scores cannot become new personal bests in this step. Unselected particles remain eligible under the PSO constraints.
4. Associate results by generator and particle. Append the new labels, draw independent bootstrap samples and update both CNNs. The next round uses those updated weights.

The optional queue function prioritizes high-RA entries in arrival order, then sorts the remainder by disagreement. The example uses a round boundary and therefore carries no queue between rounds.

## What makes the CPU example small

A binary 3 × 3 patch has 512 possible patterns. For each mask we count their frequencies once. A trainable convolution followed by ReLU and global average pooling can then be evaluated as a weighted sum of the 512 responses. The code trains both the convolutional filters and the two-output linear readout with Adam. The [tests](../tests/test_surrogate.py) compare the result with direct spatial convolution and compare backpropagation with a finite difference.

The speed comes with a limitation. Masks with the same patch histogram receive identical predictions, even if their large-scale geometries differ. The original GPU architecture uses multiple layers and larger images. No research checkpoints, simulation data or performance claims are carried into the demo.

## Reproduce the figure

Run the default example from the project root, then generate a fresh copy for comparison.

```bash
python examples/selection_figure.py run/run.json > run/selection.svg
```

The figure uses the first round that includes all three decision categories. It shows the highest disagreement among uncertainty picks, the highest RA among extra picks, and the lowest disagreement among screened-out candidates. Mask bits are packed in row-major order, most significant bit first, with one for solid and zero for fluid. Floating-point details and close rankings may vary across environments.

## Credits and scope

Yuri Koide worked on the flow-channel application with colleagues at KIT. The PAL framework was a team effort described by [Zhou et al.](https://doi.org/10.1039/D5DD00073D). The source snapshot credits Chen in several original PAL module headers. The channel geometry, optimization, case preparation and CFD postprocessing build on the research team's work. This example does not claim individual authorship of the shared framework, solver or all source modules.

The demonstration adds a compact CPU model, synthetic labeling function, explicit selection score, small executor-based coordinator, reader tests and interactive report. No licensing terms for the original research code are granted by this example.
