# Reverse CoC overfit and held-out evaluation

## Experimental setup

The 5-, 20-, 40-, and 60-example runs each started independently from the official Alpamayo-1.5 checkpoint. They used attention-only LoRA, CoC-only loss, 100 epochs, and the same examples for training and validation. All selected labels were reviewed and their ground truth describes reverse motion. The 20-example set contains the original 5 examples. The 40- and 60-example sets extend the same nested selection.

The generation evaluation used greedy decoding. Text match ignores case and punctuation. A direction match requires generated CoC to explicitly include a reverse expression.

## Memorization results

| CoC examples | Source records | Optimizer steps | Final train loss | Final validation loss | Base reverse outputs | LoRA reverse outputs | Normalized text matches | LoRA CoC token NLL |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 4 | 500 | 0.0129 | 0.0130 | 0/5 | 5/5 | 5/5 | 0.0137 |
| 20 | 19 | 2,000 | 0.0058 | 0.0060 | 0/20 | 20/20 | 20/20 | 0.0062 |
| 40 | 25 | 4,000 | 0.0049 | 0.0051 | 0/40 | 40/40 | 40/40 | 0.0052 |
| 60 | 39 | 6,000 | 0.0036 | 0.0051 | 0/60 | 60/60 | 60/60 | 0.0053 |

## Held-out evaluation of the 60-example adapter

Ten additional approved reverse CoCs came from ten records in the record-disjoint validation split. Neither the events nor their source records appeared in the 60-example training set. Each selected record contributed one event.

| Metric | Official base | 60-example LoRA |
| --- | ---: | ---: |
| Generated reverse CoC | 0/10 | 10/10 |
| Normalized text match | 0/10 | 0/10 |
| CoC token NLL | 4.60 | 1.72 |

The LoRA outputs consistently stated that the vehicle was reversing through the port aisle and described maintaining clearance. Individual vehicle and scene details sometimes differed from the ground truth. The result supports generalization of reverse direction to these ten unseen records, with detail-level CoC fidelity still varying.

## Local run artifacts

The checkpoints and per-example predictions are machine-local under `.training_outputs/confirmed_vla_kl_lora/` and are excluded from Git.

- Five-example run uses `five_sample_official_overfit_run/`
- Twenty-example run uses `twenty_sample_official_overfit_run_v2/` and `twenty_sample_official_overfit_eval/`
- Forty-example run uses `40_sample_official_overfit_run/` and `40_sample_official_overfit_eval/`
- Sixty-example run uses `60_sample_official_overfit_run/` and `60_sample_official_overfit_eval/`
- Held-out evaluation uses `sixty_sample_heldout_eval/`

These are small, reverse-only experiments with training and validation examples shared for the overfit runs. They measure the training path's ability to learn and express the target behavior. The ten-example held-out evaluation measures direction transfer across unseen records, while its sample size is too small to characterize broad performance.
