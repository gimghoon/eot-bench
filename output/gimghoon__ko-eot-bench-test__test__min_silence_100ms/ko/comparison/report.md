# EoT Model Comparison

## Pareto Frontier

![Pareto frontier](pareto_frontier.png)

## Best Cutoff Rate at Latency Budget

![Best cutoff rate at latency budgets](cutoff_rate_at_latency_budget_300_600ms.png)

| Model | Best cutoff rate @ 0.3s latency | Best cutoff rate @ 0.6s latency |
| --- | --- | --- |
| Inworld SAVA | **62.4%** | **37.6%** |
| VAP (silent agent) | 65.3% | 38.8% |
| LiveKit Turn Detector v1.1-mini | 64.5% | 38.8% |
| Smart Turn KO v4 (fine-tuned) | 65.3% | 39.6% |
| Smart Turn KO v4 step 690 (rule pick) | 65.3% | 40.0% |
| SmartTurn v3.2 | 65.3% | 39.6% |
| Gemini Live | - | - |
| VAD baseline | 65.3% | 40.0% |

## Best Latency at Cutoff Budget

![Best latency at cutoff budgets](latency_at_cutoff_budget_5_10pct.png)

| Model | Best mean latency @ 5% cutoff | Best mean latency @ 10% cutoff |
| --- | --- | --- |
| Inworld SAVA | **1900 ms** | **1394 ms** |
| VAP (silent agent) | 2091 ms | 1448 ms |
| LiveKit Turn Detector v1.1-mini | 2148 ms | 1482 ms |
| Smart Turn KO v4 (fine-tuned) | 2170 ms | 1459 ms |
| Smart Turn KO v4 step 690 (rule pick) | 2292 ms | 1454 ms |
| SmartTurn v3.2 | 2356 ms | 1456 ms |
| Gemini Live | 2500 ms | 1500 ms |
| VAD baseline | 2200 ms | 1500 ms |

## Operating Points

| Type | Budget | Model | Mean Latency | Cutoff | Detect | Threshold | Action Delay | Timeout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cutoff | 5.0% | Inworld SAVA | 1.900 | 4.9% | 42.8% | 0.950 | 1.000 | 2.500 |
| Cutoff | 5.0% | VAP (silent agent) | 2.091 | 4.9% | 47.8% | 0.200 | 1.000 | 2.500 |
| Cutoff | 5.0% | LiveKit Turn Detector v1.1-mini | 2.147 | 4.9% | 23.5% | 0.660 | 1.000 | 2.500 |
| Cutoff | 5.0% | Smart Turn KO v4 (fine-tuned) | 2.170 | 4.9% | 22.0% | 0.730 | 1.000 | 2.500 |
| Cutoff | 5.0% | Smart Turn KO v4 step 690 (rule pick) | 2.292 | 4.9% | 12.2% | 0.890 | 0.800 | 2.500 |
| Cutoff | 5.0% | SmartTurn v3.2 | 2.356 | 4.5% | 6.2% | 0.990 | 0.200 | 2.500 |
| Cutoff | 5.0% | Gemini Live | 2.500 | 2.4% | 0.0% | 1.000 | 0.200 | 2.500 |
| Cutoff | 10.0% | Inworld SAVA | 1.394 | 9.8% | 18.8% | 0.980 | 0.900 | 1.500 |
| Cutoff | 10.0% | VAP (silent agent) | 1.448 | 9.8% | 13.8% | 0.220 | 1.000 | 1.500 |
| Cutoff | 10.0% | LiveKit Turn Detector v1.1-mini | 1.482 | 9.8% | 3.0% | 0.860 | 0.900 | 1.500 |
| Cutoff | 10.0% | Smart Turn KO v4 (fine-tuned) | 1.459 | 9.8% | 6.8% | 0.960 | 0.900 | 1.500 |
| Cutoff | 10.0% | Smart Turn KO v4 step 690 (rule pick) | 1.454 | 9.8% | 7.8% | 0.950 | 0.900 | 1.500 |
| Cutoff | 10.0% | SmartTurn v3.2 | 1.456 | 9.8% | 6.2% | 0.990 | 0.800 | 1.500 |
| Cutoff | 10.0% | Gemini Live | 1.500 | 9.4% | 0.0% | 1.000 | 0.200 | 1.500 |
| Latency | 300ms | Inworld SAVA | 0.295 | 62.4% | 90.0% | 0.640 | 0.200 | 1.000 |
| Latency | 300ms | VAP (silent agent) | 0.300 | 65.3% | 100.0% | 0.000 | 0.300 | 1.000 |
| Latency | 300ms | LiveKit Turn Detector v1.1-mini | 0.300 | 64.5% | 100.0% | 0.070 | 0.300 | 1.500 |
| Latency | 300ms | Smart Turn KO v4 (fine-tuned) | 0.300 | 65.3% | 100.0% | 0.000 | 0.300 | 1.000 |
| Latency | 300ms | Smart Turn KO v4 step 690 (rule pick) | 0.300 | 65.3% | 100.0% | 0.000 | 0.300 | 1.000 |
| Latency | 300ms | SmartTurn v3.2 | 0.300 | 65.3% | 100.0% | 0.000 | 0.300 | 1.000 |
| Latency | 300ms | Gemini Live | - | - | - | - | - | - |
| Latency | 600ms | Inworld SAVA | 0.589 | 37.6% | 71.2% | 0.850 | 0.400 | 1.000 |
| Latency | 600ms | VAP (silent agent) | 0.594 | 38.8% | 82.5% | 0.040 | 0.400 | 1.000 |
| Latency | 600ms | LiveKit Turn Detector v1.1-mini | 0.586 | 38.8% | 69.0% | 0.360 | 0.400 | 1.000 |
| Latency | 600ms | Smart Turn KO v4 (fine-tuned) | 0.598 | 39.6% | 80.5% | 0.090 | 0.500 | 1.000 |
| Latency | 600ms | Smart Turn KO v4 step 690 (rule pick) | 0.591 | 40.0% | 68.2% | 0.180 | 0.400 | 1.000 |
| Latency | 600ms | SmartTurn v3.2 | 0.595 | 39.6% | 67.5% | 0.130 | 0.400 | 1.000 |
| Latency | 600ms | Gemini Live | - | - | - | - | - | - |
