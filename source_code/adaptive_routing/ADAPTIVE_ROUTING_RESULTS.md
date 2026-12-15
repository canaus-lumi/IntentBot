# Adaptive Intent Routing

Inspired by [Zaera et al., ACL 2025](https://aclanthology.org/2025.acl-industry.25/). This offline cascade uses two fixed classifiers, with no LLM or claim of reproduction. The test split was previously used for V1 evaluation, so this is an incremental exploration on the same benchmark.

The 732 thresholds (0.269–1.000) were scanned on 3,000 ID and 100 OOS validation requests. The all-DistilBERT reference had 89.33% ID correct acceptance and 97% OOS recall. The selected 0.773 had 89.90% and 96%, and the fewest DistilBERT calls among feasible thresholds (1,705/3,100). Equal call counts favor the higher threshold. The selection was serialized before loading test predictions.

Accuracy and macro F1 use all ID argmax predictions before rejection. Accepted-ID accuracy uses only accepted ID rows. Correct acceptance divides correct accepted ID rows by all ID rows. All OOS metrics treat rejection of OOS as positive.

On 5,500 test requests, 2,173 bypassed DistilBERT and 3,327 were routed to it. The second stage corrected and accepted 139 baseline ID classification errors, including “am i safe to go to africa” (vaccines → travel_alert). Twenty direct high-confidence ID errors bypassed the second stage, including “i need milk on my shopping list” (shopping_list_update → shopping_list). The cascade accepted 103 OOS requests versus 97 with DistilBERT alone, including “add mary to my phone plan, please” (sync_device). Additional real rows are in evaluation_results.json and the notebook.

The full CPU runs used four threads, the same original ID-then-OOS input order, outer batches of 16 and compact fallback sub-batches. Timing includes tokenization/vectorization, classification and the routing decision, after warmup. Each live timed run's predictions, acceptance and routes matched the saved evaluation. Medians were 0.092 s, 25.333 s and 16.328 s for baseline, DistilBERT and adaptive respectively (35.55% reduction from DistilBERT). Batch throughput may differ from interactive latency. The OOS constraint was exactly at its tolerance on 100 validation examples. An independent validation set is advisable before deployment.

From this directory run adaptive_routing.py with the project environment to repeat. Set INTENTBOT_MODEL_DIR if model bundles live in a different location. Open 05_adaptive_routing.ipynb for results, figures and error examples.
