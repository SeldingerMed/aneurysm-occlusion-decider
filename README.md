# Aneurysm occlusion decision model

A single model that predicts angiographic occlusion of an intracranial aneurysm after **coiling**, **intrasaccular
embolization**, or **flow diversion**. Given a description of the aneurysm and the patient, it returns the probability
of complete occlusion and of adequate occlusion (complete or neck remnant) at a chosen follow-up month for each
procedure, so the options can be compared for the same patient. After treatment, the end-of-procedure occlusion grade
can be added as an input.

The model is a 4-billion-parameter decision model
([perplexity-ai/pplx-decider-flash-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3)) adapted with
low-rank fine-tuning on the published occlusion literature: cohort outcome rates, individual cases from published case
tables, pivotal-trial results from FDA Summaries of Safety and Effectiveness Data, and published multivariable effects.

| | |
|---|---|
| Model weights | [seldingermed/aneurysm-occlusion-decider](https://huggingface.co/seldingermed/aneurysm-occlusion-decider) |
| Training evidence | [seldingermed/aneurysm-occlusion-evidence](https://huggingface.co/datasets/seldingermed/aneurysm-occlusion-evidence) |
| Paper | Son C. *A Single Decision Model Predicts Angiographic Occlusion Across Coiling, Intrasaccular Embolization, and Flow Diversion of Intracranial Aneurysms.* Research Square preprint, 2026. [doi:10.21203/rs.3.rs-11962054/v1](https://doi.org/10.21203/rs.3.rs-11962054/v1) |

## Results

Pre-treatment discrimination (AUC) in five-fold cross-validation grouped by publication:

| Procedure | End point | Aneurysms (failures) | Decision model (95% CI) | Best published score |
|---|---|---|---|---|
| Coiling | Adequate | 130 (18) | **0.82** (0.74 to 0.90) | He 0.69 |
| Coiling | Complete | 130 (64) | 0.56 (0.46 to 0.66) | He 0.56 |
| Intrasaccular | Adequate | 49 (10) | **0.75** (0.55 to 0.92) | Musmar 0.41 |
| Intrasaccular | Complete | 49 (26) | 0.50 (0.33 to 0.66) | Musmar 0.52 |
| Flow diversion | Adequate | 372 (47) | 0.55 (0.45 to 0.64) | ABC 0.60 |
| Flow diversion | Complete | 372 (104) | 0.58 (0.51 to 0.65) | ABC 0.58 |

Bold: the 95% CI of the paired difference from the best published score excludes zero. In an independent coiling
cohort of 156 aneurysms, the AUC for adequate occlusion was 0.87, equal to the best published score. External
flow-diversion and post-treatment results are in the paper.

## Use the model

```bash
pip install -e ".[infer]"
python -m outcomes.decider.infer examples/case.json      # downloads the base model and the weights on first run
```

```python
from outcomes.decider.infer import OcclusionDecider

model = OcclusionDecider()
model.predict({
    "aneurysm": {"size_mm": 7.2, "neck_mm": 3.5, "location": "basilar apex", "circulation": "posterior",
                 "bifurcation": True, "ruptured": False, "age": 61, "sex": "female"},
    "procedures": ["coil", "WEB", "FD"],
    "months": 12,
})
# {"adequate|FD|12": 0.92, "complete|FD|12": 0.85, "adequate|WEB|12": 0.85, ...}
```

Every input is optional; leave out what is unknown. Procedure codes: `coil`, `BAC` (balloon-assisted), `SAC`
(stent-assisted), `coiling_unspecified`, `FD`, `FD_coil`, `WEB`, `intrasaccular_other`. For a post-treatment
prediction add `"immediate_class"` (Raymond-Roy 1 to 3 on the final angiogram) to the aneurysm. A device can be named
with `"devices": {"FD": "Pipeline"}`. The model needs a GPU with about 12 GB of memory or Apple silicon.

The release has two components on one base model, each an ensemble of three LoRA seeds with its own calibration
temperature. Coiling questions go to the coiling component; all other procedures go to the second. The component for
each procedure was chosen within cross-validation.

## Reproduce the evaluation

Everything the pipeline reads and writes lives under `OUTCOMES_DATA_ROOT`.

```bash
pip install -e ".[dev,decider]"
pytest                                                   # unit tests, no data needed

export OUTCOMES_DATA_ROOT=/path/with/a/few/GB
hf download seldingermed/aneurysm-occlusion-evidence --repo-type dataset --include "pipeline/*" \
    --local-dir "$OUTCOMES_DATA_ROOT/hf" && mkdir -p "$OUTCOMES_DATA_ROOT/datasets" \
    && cp "$OUTCOMES_DATA_ROOT"/hf/pipeline/*.json "$OUTCOMES_DATA_ROOT/datasets/"
python -m outcomes.decider.fetch_open                    # open patient-level cohorts, hash-checked (CC BY 4.0)
python -m outcomes.decider.build --version v10 --revision 3df8d577c17facbdc995536bfb65785f1582a1e6
# train: copy $OUTCOMES_DATA_ROOT/decider/v10/job to a machine with an H100 and run `bash run.sh`
# (three seeds, listed in arms.txt); copy its out-s0, out-s1 and out-s2 into decider/v10/results/, then score:
python -m outcomes.decider.ensemble --version v10
python -m outcomes.decider.score --version v10 --arm ens
python -m outcomes.decider.benchmark --version v10 --arm ens
# the coiling component is the same build with PRE_PRIOR = False in build.py (version v9);
# select_cv --a v9 --b v10 makes the per-procedure choice within cross-validation (fold builds: build --fold k)
```

| Module | Purpose |
|---|---|
| `outcomes/corpus.py`, `fulltext.py`, `extract.py`, `verify.py`, `assemble.py` | PubMed search, extraction, and quote-verified admission of cohort outcome rows |
| `outcomes/fda_tables.py` | Occlusion tables from FDA SSEDs, admitted only when the counts appear verbatim |
| `outcomes/decider/harvest.py`, `patient_tables.py` | Verified patients from published case tables |
| `outcomes/decider/state.py` | The structured case description the model reads |
| `outcomes/decider/prior.py`, `build.py` | Training examples, including published multivariable effects |
| `outcomes/decider/remote_train.py`, `run.sh` | LoRA fine-tuning (one H100) |
| `outcomes/decider/published.py` | Ogilvy, He, Aoki, CAWE, Musmar, FDSS, DIANES, ABC, Maragkos, Hanel and PREMIER scores |
| `outcomes/decider/benchmark.py`, `select_cv.py` | Paired bootstrap comparisons; component choice within cross-validation |
| `outcomes/decider/infer.py` | Inference with the released weights |
| `outcomes/decider/export_dataset.py` | Builds the published evidence dataset |
| `outcomes/model.py`, `fit.py` | The logistic meta-regression comparator |

## Data credits

External test cohorts, all CC BY 4.0: Nambu et al., *PLoS One* 2022 (doi:10.1371/journal.pone.0261996);
Jesser et al., *Front Neurol* 2021 (doi:10.3389/fneur.2021.722183); Feigen, Mendeley Data 2022
(doi:10.17632/nzzx92ky6r.2); Celik et al., *Sci Rep* 2022 (doi:10.1038/s41598-022-15113-w). Training also used
Umeda et al., *PLoS One* 2017 (doi:10.1371/journal.pone.0190222), U.S. FDA Summaries of Safety and Effectiveness
Data, and the publications listed in the evidence dataset.

## License

Code and model weights: Apache-2.0. Base model: Apache-2.0 (Perplexity AI).
