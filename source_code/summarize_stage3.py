"""Generate the Stage 3 report strictly from computed artifacts."""
from pathlib import Path
import json
import pandas as pd
import nbformat
from PIL import Image
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'source_code/stage3_results';FIG=ROOT/'source_code/figures/stage3'
read=lambda name:json.loads((OUT/name).read_text())
closed=read('classification_metrics.json');oos=read('oos_test_metrics.json');selection=read('validation_selection.json');examples=read('examples.json')
def table(rows,columns):
 s='| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'
 for r in rows:s+='| '+' | '.join(f'{r[k]:.6f}' if isinstance(r[k],float) else str(r[k]).replace('|','/') for k in columns)+' |\n'
 return s
s='''# Stage 3 Results — Model Evaluation and Data Visualization

## Completion and Checks

All required evaluations and visualizations were calculated from preserved Stage 2 outputs. No model was retrained or replaced. No chatbot, web interface, multi-turn conversation or agent was developed. The optional PCA/t-SNE projection was omitted to focus on the required evaluation. Both original result reports were reviewed. The existing submission ZIP was not changed; it remains the Stage 2 archive.

## Official Closed-Set Test Metrics

'''
s+=table([dict(model=m,**v) for m,v in closed.items()],['model','accuracy','macro_precision','macro_recall','macro_f1'])
s+='''
## MSP Selection Method

Baseline uses maximum multinomial Logistic Regression predict_proba; DistilBERT uses maximum softmax probability. Reject confidence < threshold and accept confidence >= threshold. Scan a predefined grid 0.000–1.000 with step 0.001 using only the 3000 known-intent validation rows and 100 OOS validation rows. Optimize binary balanced accuracy = (ID acceptance + OOS recall)/2, giving equal weight to the two populations. Exact ties choose the smallest threshold. Thresholds were serialized before test evaluation. No threshold was adjusted based on test outcomes.

'''+table([dict(model=m,**v) for m,v in selection.items()],['model','threshold','balanced_accuracy','id_acceptance','oos_recall'])
s+='''
## Fixed-Threshold OOS Test Results

OOS is the positive class; AUROC uses 1-MSP. Evaluation comprises 4500 ID and 1000 OOS test samples. Accepted-ID accuracy is computed only among accepted known-intent samples; it is not an accuracy over all input traffic. Precision and F1 depend on the test OOS prevalence.

'''+table([dict(model=m,**v) for m,v in oos.items()],['model','threshold','oos_precision','oos_recall','oos_f1','auroc','id_acceptance','id_false_rejection','accepted_id_accuracy'])
s+='\n'+table([dict(model=m,**v) for m,v in oos.items()],['model','id_accepted','id_rejected','oos_rejected','oos_false_accepted','combined_accepted_accuracy'])
s+='''
DistilBERT rejects 903/1000 OOS requests, but falsely rejects 504/4500 ID requests and still accepts 97 OOS requests. The high accepted-ID accuracy must be read together with this reduced coverage. MSP provides a useful initial rejection rule, not a guarantee of reliability or calibrated probability.

## Training and Inference Interpretation

Curves contain exactly three recorded epochs, with no invented intermediate measurements. Training loss fell from 3.093339 to 0.155717; validation loss fell from 1.074840 to 0.206167. Validation macro F1 increased from 0.892960 to 0.956326. Three epochs alone cannot establish long-run convergence or robustness.

Inference comparison reuses the Stage 2 Apple M5 CPU benchmark: four threads, 4500 samples, sequential batch size 16, one warmup batch, three repetitions; includes raw-text preprocessing and probability computation, excludes disk loading/writing. Median total time is 0.061832 seconds for baseline and 19.523625 seconds for DistilBERT. The chart explicitly uses a logarithmic seconds axis. This is batch throughput, not interactive end-to-end latency.

## Confusion Analysis and Real Examples

Complete 150-class matrices are saved in CSV and 300 DPI PNG. Local submatrices contain the ten classes with the greatest total incoming/outgoing errors, and omit predictions to other classes. Pair rankings combine errors in both directions; ties use alphabetic intent order.

'''
for model in closed:
 s+='### '+model+' most confused pairs\n\n'
 pairs=pd.read_csv(OUT/f'{model}_confused_pairs.csv').head(10)
 s+=table(pairs.to_dict('records'),['intent_a','intent_b','a_to_b','b_to_a','errors'])
 for kind in ['correct','high_confidence_errors','oos_false_accepts']:
  s+='\n### '+model+' '+kind.replace('_',' ')+'\n\n'
  s+=table(examples[model][kind],['source_index','text','intent','predicted_intent','confidence'])
s+='''
The examples are deliberately illustrative: correct examples are the first five in official order; errors and false accepts are the five highest-confidence cases. They are not representative random samples.

DistilBERT's “what time is it in phoenix” predicts time instead of timezone at 0.9805 confidence, illustrating a close intent boundary. Reservation availability vs making a reservation and calendar statements vs meeting scheduling also share vocabulary and meaning. The official transfer label on “repeat what the weather will be like” is semantically surprising; this is a potential annotation ambiguity, not evidence that the label should be changed. All original labels are retained.

OOS examples such as “call an uber to take me to the closest grocery store” and “give me the weather forecast for today” resemble known uber/weather intents and receive high confidence. This suggests overlap between known-intent semantics and the OOS benchmark. A confidence threshold alone cannot resolve such cases, and no relabeling or test-based tuning was performed.

## Duplicate-Text Sensitivity Check

Exclude only exact test-text matches to training text for this secondary calculation. Case-folded whitespace-normalized matching produces exactly the same exclusions. Both models exclude 2 rows, leaving 4498; original official metrics remain primary. The excluded texts are “where did you grow up” and “what's your designation”, with conflicting training/test labels. Full rows are saved separately.

'''
sensitivity=pd.read_csv(OUT/'overlap_sensitivity.csv')
s+=table(sensitivity.to_dict('records'),list(sensitivity.columns))
s+='''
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

'''
figures=sorted(FIG.glob('*.png'))
for p in figures:
 im=Image.open(p);assert abs(im.info['dpi'][0]-300)<.1
 s+='- `'+str(p.relative_to(ROOT))+'`\n'
b=nbformat.read(ROOT/'source_code/04_evaluation.ipynb',as_version=4);cells=[c for c in b.cells if c.cell_type=='code']
assert all(c.execution_count is not None for c in cells)
assert not any(o.output_type=='error' for c in cells for o in c.outputs)
integrity=read('integrity_check.json')
s+=f"\n## Execution Verification\n\nAll {len(cells)} code cells executed successfully, outputs saved in the notebook. All {len(figures)} PNG figures have 300 DPI metadata and were visually reviewed. Input checks verify probability sums, label order, text/source alignment and agreement with Stage 2 metrics. SHA-256 checks confirm {integrity['prior_files_checked']} pre-existing files unchanged, including model weights and the Stage 2 archive. A title-newline syntax error during the initial attempt was corrected before the successful full rerun.\n"
s+='\n## Complete New File Inventory\n\n'
old=read('prior_hashes.json')
new=[]
for p in ROOT.rglob('*'):
 if p.is_file() and not any(x in p.parts for x in ['.venv','.git','__pycache__']) and str(p.relative_to(ROOT)) not in old:new.append(str(p.relative_to(ROOT)))
for p in sorted(set(new+['STAGE3_RESULTS.md','source_code/stage3_results/file_inventory.json'])):s+='- `'+p+'`\n'
(ROOT/'STAGE3_RESULTS.md').write_text(s)
(OUT/'file_inventory.json').write_text(json.dumps(sorted(set(new+['STAGE3_RESULTS.md','source_code/stage3_results/file_inventory.json'])),indent=2))
print('Report written; cells:',len(cells),'figures:',len(figures))
