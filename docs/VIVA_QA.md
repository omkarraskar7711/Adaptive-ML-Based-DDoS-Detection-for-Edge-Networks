# Viva questions with simple answers

1. **What problem does the project solve?** It detects DDoS flows from flow statistics and keeps the model usable when traffic changes.
2. **What is DDoS?** Many sources flood a target with traffic so legitimate users cannot be served.
3. **Detection vs blocking?** Detection labels traffic as suspicious. Blocking changes the network (firewall, rate limits). This project only detects, offline.
4. **Why flow features instead of raw packets?** Flows summarise a conversation (duration, packet counts, sizes), so models are small and fast.
5. **Which dataset?** CIC-DDoS2019 (Canadian Institute for Cybersecurity), 01-12 training day, one CSV per attack type.
6. **Why not load the full dataset?** It is many GB. We read in chunks and keep a bounded random sample per label.
7. **Why remove IPs, ports, Flow ID, Inbound?** The model could memorise them (shortcut learning) and fail on other networks.
8. **Why a chronological split?** Random splits put near-identical neighbouring flows in train and test, inflating scores. Chronological keeps training earlier than testing.
9. **Is leakage fully gone?** No. Neighbouring flows at split boundaries can still be similar. That is in the limitations.
10. **Why compare three models?** Different bias/variance and cost. Decision Tree is simplest, Random Forest is robust, XGBoost is often most accurate. We choose by validation F1.
11. **Why a validation set and a test set?** Validation chooses the model; the test set stays untouched to give an honest estimate.
12. **Why is accuracy not enough?** Classes are imbalanced. Precision, recall, F1 and false-positive rate show the cost of missed attacks and false alarms.
13. **What is the false-positive rate and why does it matter?** Share of benign flows flagged as attacks. If blocking were enabled, these are legitimate users harmed.
14. **What is drift?** The data distribution changes over time (new attacks, new traffic), so a model trained earlier degrades.
15. **What is PSI?** Population Stability Index: compares a feature's binned distribution now vs in training. Above about 0.25 is a major shift.
16. **Can PSI prove the model is worse?** No. It sees input change only. That is why we also monitor recall/FPR using labels.
17. **How is your model adaptive?** On drift or performance drop it retrains a candidate with new labelled data and deploys it only if it passes validation guards.
18. **What are the guards?** A newer guard set must show gain, the frozen validation set must not regress (F1, FPR), and new data is capped relative to training size.
19. **Why test-then-train?** Each batch is predicted before the model learns from it, which avoids evaluating on data it already trained on.
20. **What is model poisoning?** An attacker or error corrupts labels so the updated model learns wrong behaviour. We cap new-data influence, use trusted labels, and run a label-flip stress test. This is not complete protection.
21. **Did adaptation always help?** Report what YOUR run shows. Check recall AND false-positive rate; improvement in one can cost the other.
22. **How did you measure latency, CPU and memory?** `measure_inference` in `src/common.py` using perf_counter and psutil, on your laptop.
23. **Is this real-time protection?** No. It is an offline replay. Real-time needs a flow exporter and a tested streaming pipeline.
24. **Why is it "edge"-suitable?** Small tree models, millisecond-scale inference, modest memory. We simulate this on a laptop; we did not test edge hardware.
25. **Future work?** Live flow capture, session-aware splits, external test day (03-11), incremental learners, stronger poisoning defences, edge-device benchmarks.
