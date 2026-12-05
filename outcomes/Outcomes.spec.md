# Evidence pipeline

Turns published occlusion results into verified cohort rows and a fitted baseline: corpus, extraction, verification, assembly, fit and prediction, all under the data root.

## entrances
- assemble: extracted batches are checked against their abstracts and become the dataset of cohort rows
  handler: main in outcomes/assemble.py
  trust: extraction

## invariants
- literal extraction: An extracted row is admitted only when its quote and every count and percentage it reports appear literally in the source abstract.
  over: the quote, n, each count and each percentage of an extracted row, each altered alone, and a modality outside the code list
  via: test_verifier_rejects_invented_values
  because: a number the extracting model invented would enter the evidence the decision model is trained and benchmarked on, and nothing downstream can tell it from a published one
  crossing: extraction -> evidence
  entrances: assemble
  refuted: turned off the quote, modality, n, count and percentage checks in check_row one at a time, then all number checks at once -> test_verifier_rejects_invented_values went red each time (2026-12-05)
  kinds: message
  checklist: destination-confinement dismissed: the verifier sends nothing; it reads a row and its abstract
  checklist: message-authenticity dismissed: extracted rows carry no signature; their content is checked against the abstract instead
  checklist: input-validation declared as literal extraction
  checklist: retry-recognition dismissed: verification is a pure function of the row and the abstract, so a repeat changes nothing
  checklist: duplicate-suppression dismissed: repeated arms are handled in assembly, not at this check
  checklist: keyed-ordering dismissed: rows are checked one at a time with no ordering between them
  checklist: acknowledgment-barrier dismissed: nothing acknowledges a row; a rejected row goes to the rejection log
  checklist: retry-classification dismissed: the check never calls out, so it has no failure to classify
- data root only through subdir: No module but storage calls data_root; every other module that asks storage for a folder gets it from subdir. This check reads calls to data_root only: outcomes/fda_tables.py reads OUTCOMES_DATA_ROOT from the environment itself and is not held by it (defect df-917e9f2f).
  protects: data_root in outcomes/storage.py
  chokepoint: subdir in outcomes/storage.py
  because: a path built around subdir skips the writability and free-space checks and can land artifacts outside the one directory the pipeline is allowed to fill
  kinds: none
