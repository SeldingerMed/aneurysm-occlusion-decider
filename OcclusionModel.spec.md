# Aneurysm occlusion decider

A decision model of angiographic occlusion after endovascular treatment of intracranial aneurysms, with the evidence pipeline it is trained and benchmarked on.

## trust levels
- literature (outside): abstracts, full texts and case tables published by others, fetched from PubMed, Europe PMC and the FDA
- extraction (outside): rows and patients a language model read out of the literature, before any check
- case (outside): the aneurysm description a caller hands the released model
- evidence: verified rows and patients kept under the data root
- model: the released components and the probabilities they return

## invariants
