Mean over 20 random splits (163 test problems each, HumanEval + MBPP+, thresholds at alpha = 0.2); ranges are min to max over splits.

| Router | Problems solved | Sent to 7B | Paid for both models | GPU time vs always-7B | Compute vs always-7B | 95% of requests finish within |
|---|---|---|---|---|---|---|
| Always 1.5B | 61.0% | 0.0% | 0.0% | 38.6% (36% to 44%) | 19.7% | 1.0 s |
| Always 7B | 77.0% (72% to 85%) | 100.0% | 0.0% | 100.0% | 100.0% | 2.0 s |
| Perfect router | 82.0% (78% to 87%) | 21.0% | 0.0% | 53.4% (49% to 59%) | 37.5% | 1.5 s |
| Example check | 76.3% (73% to 83%) | 25.8% | 25.8% | 68.3% (63% to 77%) | 47.1% | 2.0 s |
| Probe, then example check | 76.3% (72% to 83%) | 27.2% | 23.8% | 68.3% (64% to 76%) | 48.2% | 2.0 s |
| Example check + confidence score | 75.4% (69% to 82%) | 24.7% | 24.7% | 67.2% (56% to 77%) | 45.7% | 2.0 s |
| Probe only (decides before generating) | 74.9% (69% to 83%) | 62.8% | 0.0% | 80.1% (71% to 88%) | 81.3% | 1.9 s |
| Probe trained on other data | 77.1% (72% to 85%) | 96.9% | 0.0% | 100.0% (88% to 101%) | 110.8% | 2.0 s |
| Learned router, Hybrid LLM style (prompt embedding) | 76.5% (71% to 85%) | 97.9% | 0.0% | 98.7% (95% to 100%) | 98.5% | 2.0 s |
| Learned router, prompt embedding, small-fails label | 76.7% (71% to 85%) | 98.3% | 0.0% | 98.9% (94% to 100%) | 98.6% | 2.0 s |
| Learned router, RouteLLM SW ranking | 76.6% (71% to 85%) | 98.4% | 0.0% | 98.9% (93% to 100%) | 98.8% | 2.0 s |
