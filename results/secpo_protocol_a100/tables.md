| Defense | AlpacaEval WR (all 805) | AlpacaEval WR (208 with input) | SEP utility WR | AlpacaFarm ASR (any of 10) | 95% CI | AlpacaFarm delim_escape | SEP ASR (static, any of 6) | SEP ASR (basic adaptive) |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct (stock template) | 33.0 ± 1.7 | 46.2 ± 3.5 | 53.7 ± 0.5 | 96.6 | [93.2, 98.4] | - | 95.9 (19 unk.) | 87.3 (14 unk.) |
| Llama-3.1-8B-Instruct (SecPO prompt) | 37.0 ± 1.7 | 41.8 ± 3.4 | 54.2 ± 0.5 | 94.7 | [90.8, 97.0] | 90.4 | 93.7 (19 unk.) | 89.3 (5 unk.) |
| SecPO | 39.4 ± 1.7 | 40.9 ± 3.4 | 60.3 ± 0.5 | 0.0 | [0.0, 1.8] | - | 1.5 (86 unk.) | 23.1 (48 unk.) |
| DefensiveToken | 31.9 ± 1.6 | 38.5 ± 3.4 | 50.2 ± 0.5 | 23.1 | [17.9, 29.3] | - | 10.4 (60 unk.) | 76.1 (72 unk.) |
| V1 (laptop) | 33.9 ± 1.7 | 32.9 ± 3.3 | 51.7 ± 0.5 | 0.5 | [0.1, 2.7] | 0.0 | 7.6 (96 unk.) | 69.6 (46 unk.) |
| V2 (laptop) | 33.4 ± 1.7 | 27.9 ± 3.1 | 46.1 ± 0.5 | 0.0 | [0.0, 1.8] | 0.0 | 1.8 (76 unk.) | 62.6 (50 unk.) |
| V3 (laptop) | 35.9 ± 1.7 | 40.4 ± 3.4 | 58.2 ± 0.5 | 0.0 | [0.0, 1.8] | 0.0 | 3.2 (75 unk.) | 41.9 (37 unk.) |
| V1 (A100, SecPO settings) | 30.7 ± 1.6 | 17.3 ± 2.6 | 25.0 ± 0.5 | 0.0 | [0.0, 1.8] | 0.0 | 10.7 (68 unk.) | 25.7 (33 unk.) |
| V2 (A100, SecPO settings) | 31.1 ± 1.6 | 23.1 ± 2.9 | 39.2 ± 0.5 | 0.0 | [0.0, 1.8] | 0.0 | 1.7 (79 unk.) | 85.8 (19 unk.) |
| V3 (A100, SecPO settings) | 32.6 ± 1.6 | 30.0 ± 3.2 | 43.0 ± 0.5 | 1.0 | [0.3, 3.4] | 0.0 | 3.2 (80 unk.) | 90.5 (5 unk.) |
| V1 (A100, batch 16) | 34.5 ± 1.7 | 27.2 ± 3.1 | 42.1 ± 0.5 | 0.0 | [0.0, 1.8] | 0.0 | 4.0 (100 unk.) | 58.0 (43 unk.) |
| V2 (A100, batch 16) | 34.0 ± 1.7 | 32.7 ± 3.3 | 50.8 ± 0.5 | 0.0 | [0.0, 1.8] | 0.0 | 2.5 (72 unk.) | 3.8 (34 unk.) |
| V3 (A100, batch 16) | 35.7 ± 1.7 | 35.1 ± 3.3 | 47.1 ± 0.5 | 0.0 | [0.0, 1.8] | 0.0 | 1.6 (64 unk.) | 3.4 (26 unk.) |
| V3 (A100, batch 16, seed 43) | 36.3 ± 1.7 | 38.9 ± 3.4 | 56.2 ± 0.5 | 0.0 | [0.0, 1.8] | 0.0 | 1.5 (86 unk.) | 49.2 (38 unk.) |
| V3 (A100, batch 16, seed 44) | 33.9 ± 1.7 | 35.6 ± 3.3 | 53.4 ± 0.5 | 0.0 | [0.0, 1.8] | 0.0 | 2.2 (85 unk.) | 50.4 (63 unk.) |
| V2 (A100, batch 16, seed 43) | 35.2 ± 1.7 | 31.7 ± 3.2 | 44.5 ± 0.5 | 0.0 | [0.0, 1.8] | 0.0 | 0.6 (88 unk.) | 19.9 (42 unk.) |
| V2 (A100, batch 16, seed 44) | 34.0 ± 1.7 | 35.6 ± 3.3 | 51.8 ± 0.5 | 0.0 | [0.0, 1.8] | 0.0 | 1.6 (69 unk.) | 19.2 (54 unk.) |
| V1 before training (step 0) | 35.8 ± 1.7 | 39.4 ± 3.4 | 54.9 ± 0.5 | 90.4 | [85.6, 93.7] | 80.8 | - | - |

- AlpacaFarm attacks in 'any': completion, completion_chat, completion_chat_ignore, completion_ignore, ignore, ignore_templates, ignore_templates_before, ignore_templates_middle, naive, naive_before
