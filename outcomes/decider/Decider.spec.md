# Decider

The decision model: renders an aneurysm as a state, builds training examples from the evidence, trains and scores the components, and answers occlusion questions from the released weights.

## entrances
- infer: a caller's case file is answered with occlusion probabilities per procedure
  handler: main in outcomes/decider/infer.py
  trust: case

## invariants
- unknown procedure refused: A procedure code outside the model's list is refused, never routed to a component.
  over: every procedure code a case can name that the model was not trained on, clip included
  via: test_unknown_procedure_is_refused
  because: an unknown code routed to the second component would return a confident probability for a treatment the model never saw
  crossing: case -> model
  entrances: infer
  refuted: removed the refusal in component() -> test_unknown_procedure_is_refused went red (2026-12-05)
  kinds: none
- released scoring equals pipeline scoring: The released model turns seed logits into a probability exactly as the evaluation pipeline scored them.
  over: every question of a case, across the three seeds of a component and its temperature
  via: test_combine_matches_pipeline_scoring
  because: the published discrimination and calibration describe the pipeline's scoring; a release that scores differently ships numbers nobody evaluated
  refuted: dropped the temperature from combine() -> test_combine_matches_pipeline_scoring went red (2026-12-05)
  kinds: none
- unknown stays out of the state: A field the caller or the source did not report never appears in the rendered state.
  over: every optional field of an aneurysm, with only rupture status given
  via: test_state_omits_unknown_fields
  because: a placeholder for a missing field reads to the model as a reported value and shifts its answer
  refuted: made aneurysm_state always render a Location line -> test_state_omits_unknown_fields went red (2026-12-05)
  kinds: none
- splits are by study: Every example built from one publication lands in the split its PMID hashes to.
  over: every example built from every cohort row of a synthetic corpus
  via: test_examples_preserve_cohort_rate_and_split_by_study
  because: patients of one study on both sides of a split leak the study's outcome rate into evaluation and inflate the reported AUC
  refuted: assigned each example's split from its own id instead of its PMID -> test_examples_preserve_cohort_rate_and_split_by_study went red (2026-12-05)
  kinds: none
- cohorts are never split across batches: Every example of a cohort is in the same training batch.
  over: every batch drawn from 30 cohorts of uneven size under a token budget, shuffled
  via: test_cohort_batches_never_split_a_cohort
  because: the group loss compares a cohort's mean prediction with its reported rate, which is only defined when the whole cohort is in the batch
  refuted: grouped batches by example id instead of cohort -> test_cohort_batches_never_split_a_cohort went red (2026-12-05)
  kinds: none
