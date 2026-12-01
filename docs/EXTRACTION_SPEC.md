# Extraction spec: angiographic outcomes after intracranial aneurysm treatment

Input: a JSONL batch of PubMed records (`pmid`, `year`, `title`, `abstract`).
Output: ONE JSON file: `{"batch": "<batch id>", "papers": [ ... one object per input pmid ... ]}`.
Every input pmid must appear exactly once in `papers`.

Use only the abstract text. Never infer numbers that are not written there. If a value is not stated, use `null`.

## Paper object

```json
{
  "pmid": "123",
  "include": true,
  "exclude_reason": null,
  "design": "rct | prospective | retrospective | registry | unknown",
  "multicenter": true,
  "rows": [ ...row objects... ]
}
```

Set `include: false` (with `rows: []` and a short `exclude_reason`) when the paper is:
a meta-analysis or pooled literature review; animal, in-vitro, simulation or CFD-only; a case series with fewer than 10 aneurysms;
not about intracranial (saccular or fusiform) aneurysms; or it reports no angiographic occlusion or retreatment numbers for a treated group.
Dissecting, blister and extracranial aneurysms: include, but say so in `arm`.

## Row object (one per treatment group x subgroup x timepoint that has numbers)

```json
{
  "arm": "short label, e.g. 'PED overall' or 'coiling, aneurysms <7 mm'",
  "modality": "coil | BAC | SAC | FD | FD_coil | WEB | intrasaccular_other | clip | coiling_unspecified | endovascular_mixed",
  "device": "brand if stated, else null",
  "subgroup_variable": "null | size | rupture | location | neck | morphology | age | device | other",
  "subgroup_value": "verbatim description, e.g. '<7 mm' or 'posterior circulation', else null",
  "ruptured": "unruptured | ruptured | mixed | unknown",
  "pct_ruptured": null,
  "mean_size_mm": null,
  "size_min_mm": null,
  "size_max_mm": null,
  "pct_wide_neck": null,
  "pct_posterior": null,
  "pct_bifurcation": null,
  "location": "short text, e.g. 'ICA', 'posterior circulation', 'mixed', 'unknown'",
  "timepoint": "immediate | followup",
  "months": null,
  "months_basis": "mean | median | fixed | approx | unknown",
  "n": 0,
  "complete_n": null,
  "complete_pct": null,
  "adequate_n": null,
  "adequate_pct": null,
  "retreated_n": null,
  "scale": "RR | OKM | WOS | other | unspecified",
  "retreatment_cohort": false,
  "quote": "exact contiguous text copied from the abstract that contains the occlusion number for this row"
}
```

Definitions:

- `coil` = simple/unassisted coiling. `BAC` = balloon-assisted coiling. `SAC` = stent-assisted coiling (incl. Y-stent, PulseRider, pCONus, Comaneci).
  `coiling_unspecified` = coiling where assistance is not separated. `FD` = flow diverter alone (Pipeline/PED, Surpass, FRED, Silk, p64, Tubridge, etc.).
  `FD_coil` = flow diverter plus adjunctive coils reported as its own group. `WEB` = Woven EndoBridge. `intrasaccular_other` = Contour, Luna/Artisse, Medina, etc.
  `clip` = microsurgical clipping. `endovascular_mixed` = several endovascular techniques pooled with no separation.
- `complete` = complete occlusion: Raymond-Roy class 1, O'Kelly-Marotta D, WEB Occlusion Scale A, "100% occlusion", "total occlusion", clip "no residual".
- `adequate` = complete OR neck remnant: Raymond-Roy 1+2, OKM C3/D or "near complete + complete", WOS A+B. Only fill if the abstract reports it.
- `immediate` = end of procedure/post-op angiogram. `followup` = any later angiographic or MRA check. Use one row per reported follow-up time
  (e.g. 6 months and 12 months are two rows). If only "last follow-up" is reported, use `followup` with the stated mean/median months.
- `months`: the follow-up time in months (convert years x 12, weeks / 4.35). `fixed` when the timepoint is protocol-defined (e.g. "at 12 months").
- `n` = number of aneurysms (not patients, unless only patients are stated with one aneurysm each) assessed at that timepoint. If only a percentage
  is stated and the denominator for that timepoint is clear in the abstract, fill `n` and `complete_pct`. If the denominator is not clear, skip the row.
- Fill counts AND percentages whenever both are written. Recurrence/recanalization rates: if the abstract gives "recurrence in X of N", record
  `adequate_n = N - X` only when the paper defines recurrence as loss of adequate occlusion; otherwise record it as `retreated_n` only if it is retreatment.
  When unsure, leave it null rather than converting.
- Subgroups: add separate rows for every subgroup with its own numbers (size bins, rupture status, location, device), in addition to the overall row.
  For size bins, set `size_min_mm`/`size_max_mm` from the bin (e.g. "<7 mm" -> min null, max 7).
- Comparative papers (e.g. coil vs clip, FD vs SAC): one set of rows per group.
- `retreatment_cohort: true` when the row describes aneurysms that were already treated before and are now being
  re-treated (recurrences, remnants). The occlusion achieved by that second procedure is `immediate` for that row, not follow-up.
- `immediate` rows must have `months: null`. Only `followup` rows carry months.
- The occlusion number (count or percentage) for the row must appear inside `quote`.
- `quote` must be copied exactly (character for character) from the abstract and must contain the number(s) for that row.

Be complete and literal. Precision matters more than coverage: a missing row is fine; an invented number is not.
