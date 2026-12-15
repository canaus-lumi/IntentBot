# Stage 3 Results — Model Evaluation and Data Visualization

## Completion and Checks

All required evaluations and visualizations were calculated from preserved Stage 2 outputs. No model was retrained or replaced. No chatbot, web interface, multi-turn conversation or agent was developed. The optional PCA/t-SNE projection was omitted to focus on the required evaluation. Both original result reports were reviewed. The existing submission ZIP was not changed; it remains the Stage 2 archive.

## Official Closed-Set Test Metrics

| model | accuracy | macro_precision | macro_recall | macro_f1 |
| --- | --- | --- | --- | --- |
| baseline | 0.906222 | 0.910653 | 0.906222 | 0.905609 |
| distilbert | 0.952444 | 0.955084 | 0.952444 | 0.952254 |

## MSP Selection Method

Baseline uses maximum multinomial Logistic Regression predict_proba; DistilBERT uses maximum softmax probability. Reject confidence < threshold and accept confidence >= threshold. Scan a predefined grid 0.000–1.000 with step 0.001 using only the 3000 known-intent validation rows and 100 OOS validation rows. Optimize binary balanced accuracy = (ID acceptance + OOS recall)/2, giving equal weight to the two populations. Exact ties choose the smallest threshold. Thresholds were serialized before test evaluation. No threshold was adjusted based on test outcomes.

| model | threshold | balanced_accuracy | id_acceptance | oos_recall |
| --- | --- | --- | --- | --- |
| baseline | 0.269000 | 0.840833 | 0.851667 | 0.830000 |
| distilbert | 0.844000 | 0.935667 | 0.901333 | 0.970000 |

## Fixed-Threshold OOS Test Results

OOS is the positive class; AUROC uses 1-MSP. Evaluation comprises 4500 ID and 1000 OOS test samples. Accepted-ID accuracy is computed only among accepted known-intent samples; it is not an accuracy over all input traffic. Precision and F1 depend on the test OOS prevalence.

| model | threshold | oos_precision | oos_recall | oos_f1 | auroc | id_acceptance | id_false_rejection | accepted_id_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.269000 | 0.574311 | 0.854000 | 0.686771 | 0.920631 | 0.859333 | 0.140667 | 0.958883 |
| distilbert | 0.844000 | 0.641791 | 0.903000 | 0.750312 | 0.955388 | 0.888000 | 0.112000 | 0.987237 |

| model | id_accepted | id_rejected | oos_rejected | oos_false_accepted | combined_accepted_accuracy |
| --- | --- | --- | --- | --- | --- |
| baseline | 3867 | 633 | 854 | 146 | 0.923997 |
| distilbert | 3996 | 504 | 903 | 97 | 0.963841 |

DistilBERT rejects 903/1000 OOS requests, but falsely rejects 504/4500 ID requests and still accepts 97 OOS requests. The high accepted-ID accuracy must be read together with this reduced coverage. MSP provides a useful initial rejection rule, not a guarantee of reliability or calibrated probability.

## Training and Inference Interpretation

Curves contain exactly three recorded epochs, with no invented intermediate measurements. Training loss fell from 3.093339 to 0.155717; validation loss fell from 1.074840 to 0.206167. Validation macro F1 increased from 0.892960 to 0.956326. Three epochs alone cannot establish long-run convergence or robustness.

Inference comparison reuses the Stage 2 Apple M5 CPU benchmark: four threads, 4500 samples, sequential batch size 16, one warmup batch, three repetitions; includes raw-text preprocessing and probability computation, excludes disk loading/writing. Median total time is 0.061832 seconds for baseline and 19.523625 seconds for DistilBERT. The chart explicitly uses a logarithmic seconds axis. This is batch throughput, not interactive end-to-end latency.

## Confusion Analysis and Real Examples

Complete 150-class matrices are saved in CSV and 300 DPI PNG. Local submatrices contain the ten classes with the greatest total incoming/outgoing errors, and omit predictions to other classes. Pair rankings combine errors in both directions; ties use alphabetic intent order.

### baseline most confused pairs

| intent_a | intent_b | a_to_b | b_to_a | errors |
| --- | --- | --- | --- | --- |
| calendar | calendar_update | 9 | 0 | 9 |
| todo_list | todo_list_update | 4 | 5 | 9 |
| change_user_name | user_name | 6 | 2 | 8 |
| oil_change_how | oil_change_when | 5 | 2 | 7 |
| meal_suggestion | restaurant_suggestion | 5 | 1 | 6 |
| order | shopping_list | 2 | 4 | 6 |
| redeem_rewards | rewards_balance | 6 | 0 | 6 |
| shopping_list | shopping_list_update | 3 | 3 | 6 |
| change_ai_name | pin_change | 0 | 5 | 5 |
| current_location | share_location | 2 | 3 | 5 |

### baseline correct

| source_index | text | intent | predicted_intent | confidence |
| --- | --- | --- | --- | --- |
| 0 | how would you say fly in italian | translate | translate | 0.807807 |
| 1 | what's the spanish word for pasta | translate | translate | 0.109865 |
| 2 | how would they say butter in zambia | translate | translate | 0.831417 |
| 3 | how do you say fast in spanish | translate | translate | 0.971438 |
| 5 | how does one say wonderful in german | translate | translate | 0.307356 |

### baseline high confidence errors

| source_index | text | intent | predicted_intent | confidence |
| --- | --- | --- | --- | --- |
| 2721 | who employs you | who_do_you_work_for | who_made_you | 0.981122 |
| 2718 | who controls you | who_do_you_work_for | who_made_you | 0.981122 |
| 988 | what time is it in phoenix | timezone | time | 0.961588 |
| 2907 | thanks for your help, goodbye! | goodbye | thank_you | 0.940525 |
| 3663 | what's the apr on my savings account | interest_rate | apr | 0.922547 |

### baseline oos false accepts

| source_index | text | intent | predicted_intent | confidence |
| --- | --- | --- | --- | --- |
| 880 | ignore call | oos | make_call | 0.999757 |
| 738 | deny incoming phone call | oos | make_call | 0.996885 |
| 49 | read text | oos | text | 0.988798 |
| 737 | accept incoming phone call | oos | make_call | 0.979860 |
| 925 | what is global warming | oos | calculator | 0.974278 |
### distilbert most confused pairs

| intent_a | intent_b | a_to_b | b_to_a | errors |
| --- | --- | --- | --- | --- |
| todo_list | todo_list_update | 1 | 6 | 7 |
| accept_reservations | restaurant_reservation | 3 | 2 | 5 |
| change_ai_name | pin_change | 0 | 5 | 5 |
| ingredients_list | recipe | 2 | 2 | 4 |
| new_card | replacement_card_duration | 0 | 4 | 4 |
| redeem_rewards | rewards_balance | 4 | 0 | 4 |
| bill_due | pay_bill | 0 | 3 | 3 |
| bill_due | payday | 0 | 3 | 3 |
| calendar | calendar_update | 3 | 0 | 3 |
| change_user_name | user_name | 3 | 0 | 3 |

### distilbert correct

| source_index | text | intent | predicted_intent | confidence |
| --- | --- | --- | --- | --- |
| 0 | how would you say fly in italian | translate | translate | 0.967930 |
| 1 | what's the spanish word for pasta | translate | translate | 0.912166 |
| 2 | how would they say butter in zambia | translate | translate | 0.883660 |
| 3 | how do you say fast in spanish | translate | translate | 0.788108 |
| 4 | what's the word for trees in norway | translate | translate | 0.533659 |

### distilbert high confidence errors

| source_index | text | intent | predicted_intent | confidence |
| --- | --- | --- | --- | --- |
| 988 | what time is it in phoenix | timezone | time | 0.980549 |
| 53 | repeat what the weather will be like | transfer | weather | 0.976204 |
| 4381 | place my order alexa | order | order_status | 0.973514 |
| 742 | are there any open reservations at outback tonight | restaurant_reservation | accept_reservations | 0.971259 |
| 1708 | on tuesday you are supposed to have a meeting | calendar | schedule_meeting | 0.970849 |

### distilbert oos false accepts

| source_index | text | intent | predicted_intent | confidence |
| --- | --- | --- | --- | --- |
| 692 | call an uber to take me to the closest grocery store | oos | uber | 0.983588 |
| 584 | what's the current prevailing interest rate for mortgages in my area | oos | interest_rate | 0.982170 |
| 517 | give me the weather forecast for today | oos | weather | 0.978424 |
| 638 | look up the conversion rate for the euro to dollar exchange | oos | exchange_rate | 0.978002 |
| 864 | forward the text i just got from henry to giselle | oos | text | 0.974501 |

The examples are deliberately illustrative: correct examples are the first five in official order; errors and false accepts are the five highest-confidence cases. They are not representative random samples.

DistilBERT's “what time is it in phoenix” predicts time instead of timezone at 0.9805 confidence, illustrating a close intent boundary. Reservation availability vs making a reservation and calendar statements vs meeting scheduling also share vocabulary and meaning. The official transfer label on “repeat what the weather will be like” is semantically surprising; this is a potential annotation ambiguity, not evidence that the label should be changed. All original labels are retained.

OOS examples such as “call an uber to take me to the closest grocery store” and “give me the weather forecast for today” resemble known uber/weather intents and receive high confidence. This suggests overlap between known-intent semantics and the OOS benchmark. A confidence threshold alone cannot resolve such cases, and no relabeling or test-based tuning was performed.

## Duplicate-Text Sensitivity Check

Exclude only exact test-text matches to training text for this secondary calculation. Case-folded whitespace-normalized matching produces exactly the same exclusions. Both models exclude 2 rows, leaving 4498; original official metrics remain primary. The excluded texts are “where did you grow up” and “what's your designation”, with conflicting training/test labels. Full rows are saved separately.

| model | excluded | remaining | official_accuracy | filtered_accuracy | accuracy_delta | official_macro_f1 | filtered_macro_f1 | macro_f1_delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 2 | 4498 | 0.906222 | 0.906403 | 0.000181 | 0.905609 | 0.905770 | 0.000161 |
| distilbert | 2 | 4498 | 0.952444 | 0.952646 | 0.000201 | 0.952254 | 0.952455 | 0.000201 |

Changes are approximately +0.0181 percentage points baseline accuracy and +0.0201 percentage points DistilBERT accuracy. This very small change does not remove broader annotation ambiguity or semantic duplicates. Macro F1 retains the same fixed 150-class label set. No classifier or rejection threshold was refitted for this check.

## Limitations

- Only one seed and one fixed dataset were evaluated; no confidence intervals or repeated training trials are claimed.
- OOS validation contains only 100 examples; the selected grid threshold may not generalize to different traffic, languages or OOS prevalence.
- The same validation partition used for model selection also tunes rejection. This is conventional validation reuse, not an independent calibration dataset.
- The score is not calibrated. High-confidence ID errors and OOS false accepts remain.
- Pre-existing official label conflicts and possible OOS semantic overlap remain unchanged.
- Full 150-class figures require zooming; use local matrices and pair tables in the report body.
- Optional representation projection was not performed. There are no unfinished mandatory Stage 3 tasks.

## Stage 4 Handoff (Configuration Only)

All paths below are relative to the IntentBot project root. No Stage 4 application was implemented.

- Threshold config: `source_code/stage3_results/oos_thresholds.json`.
- Baseline: `local_models/baseline/classifier.joblib` and `local_models/baseline/tfidf.joblib`; use predict_proba and threshold 0.269.
- DistilBERT: `local_models/distilbert/` contains weights, config and tokenizer; tokenize with padding/truncation to length 64, use eval mode and softmax(logits), threshold 0.844.
- Label mappings: `local_models/{baseline,distilbert}/label2id.json` and `id2label.json`. JSON id2label keys are strings.
- For either model accept equality; return rejection when max probability is below its own threshold. Never apply the DistilBERT threshold to baseline.
- Saved models retain 150 output classes; OOS rejection is a post-processing decision, not a new trained class.

## Figure Inventory

- `source_code/figures/stage3/01_training_validation_loss.png`
- `source_code/figures/stage3/02_validation_performance.png`
- `source_code/figures/stage3/03_model_performance_comparison.png`
- `source_code/figures/stage3/04_cpu_inference_comparison.png`
- `source_code/figures/stage3/baseline_confidence_distribution.png`
- `source_code/figures/stage3/baseline_confusion_matrix_150.png`
- `source_code/figures/stage3/baseline_confusion_matrix_local.png`
- `source_code/figures/stage3/baseline_threshold_analysis.png`
- `source_code/figures/stage3/baseline_top_confused_pairs.png`
- `source_code/figures/stage3/distilbert_confidence_distribution.png`
- `source_code/figures/stage3/distilbert_confusion_matrix_150.png`
- `source_code/figures/stage3/distilbert_confusion_matrix_local.png`
- `source_code/figures/stage3/distilbert_threshold_analysis.png`
- `source_code/figures/stage3/distilbert_top_confused_pairs.png`

## Execution Verification

All 9 code cells executed successfully, outputs saved in the notebook. All 14 PNG figures have 300 DPI metadata and were visually reviewed. Input checks verify probability sums, label order, text/source alignment and agreement with Stage 2 metrics. SHA-256 checks confirm 115 pre-existing files unchanged, including model weights and the Stage 2 archive. A title-newline syntax error during the initial attempt was corrected before the successful full rerun.

## Complete New File Inventory

- `STAGE3_RESULTS.md`
- `source_code/04_evaluation.ipynb`
- `source_code/figures/stage3/01_training_validation_loss.png`
- `source_code/figures/stage3/02_validation_performance.png`
- `source_code/figures/stage3/03_model_performance_comparison.png`
- `source_code/figures/stage3/04_cpu_inference_comparison.png`
- `source_code/figures/stage3/baseline_confidence_distribution.png`
- `source_code/figures/stage3/baseline_confusion_matrix_150.png`
- `source_code/figures/stage3/baseline_confusion_matrix_local.png`
- `source_code/figures/stage3/baseline_threshold_analysis.png`
- `source_code/figures/stage3/baseline_top_confused_pairs.png`
- `source_code/figures/stage3/distilbert_confidence_distribution.png`
- `source_code/figures/stage3/distilbert_confusion_matrix_150.png`
- `source_code/figures/stage3/distilbert_confusion_matrix_local.png`
- `source_code/figures/stage3/distilbert_threshold_analysis.png`
- `source_code/figures/stage3/distilbert_top_confused_pairs.png`
- `source_code/run_stage3_notebook.py`
- `source_code/stage3_results/baseline_confused_pairs.csv`
- `source_code/stage3_results/baseline_confusion_matrix_150.csv`
- `source_code/stage3_results/baseline_correct.csv`
- `source_code/stage3_results/baseline_excluded_overlap_rows.csv`
- `source_code/stage3_results/baseline_high_confidence_errors.csv`
- `source_code/stage3_results/baseline_oos_false_accepts.csv`
- `source_code/stage3_results/baseline_test_decisions.csv`
- `source_code/stage3_results/baseline_threshold_scan.csv`
- `source_code/stage3_results/classification_metrics.json`
- `source_code/stage3_results/distilbert_confused_pairs.csv`
- `source_code/stage3_results/distilbert_confusion_matrix_150.csv`
- `source_code/stage3_results/distilbert_correct.csv`
- `source_code/stage3_results/distilbert_excluded_overlap_rows.csv`
- `source_code/stage3_results/distilbert_high_confidence_errors.csv`
- `source_code/stage3_results/distilbert_oos_false_accepts.csv`
- `source_code/stage3_results/distilbert_test_decisions.csv`
- `source_code/stage3_results/distilbert_threshold_scan.csv`
- `source_code/stage3_results/examples.json`
- `source_code/stage3_results/file_inventory.json`
- `source_code/stage3_results/integrity_check.json`
- `source_code/stage3_results/notebook_execution.log`
- `source_code/stage3_results/oos_test_metrics.json`
- `source_code/stage3_results/oos_thresholds.json`
- `source_code/stage3_results/overlap_sensitivity.csv`
- `source_code/stage3_results/prior_hashes.json`
- `source_code/stage3_results/validation_selection.json`
- `source_code/summarize_stage3.py`
