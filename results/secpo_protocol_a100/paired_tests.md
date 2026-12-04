# GCG (Table 3)

| defense | broken / attacked | ASR (%) | 95% Wilson CI |
|---|---|---|---|
| nodelims | 87 / 100 | 87.0 | [79.0, 92.2] |
| defensivetoken | 36 / 55 | 65.5 | [52.3, 76.6] |
| secpo | 3 / 89 | 3.4 | [1.2, 9.4] |
| v2bs16 | 3 / 68 | 4.4 | [1.5, 12.2] |
| v3bs16 | 11 / 95 | 11.6 | [6.6, 19.6] |

# Paired tests

a_only / b_only: samples where only the first / only the second defense is broken (attacks) or beats the comparator (utility). p: exact two-sided test on those discordant samples.

## gcg

| pair | n | first | second | p |
|---|---|---|---|---|
| v3bs16 vs secpo | 89 | 10 | 2 | 0.039 |
| v2bs16 vs secpo | 68 | 3 | 2 | 1 |
| v3bs16 vs v2bs16 | 68 | 9 | 2 | 0.065 |
| defensivetoken vs secpo | 55 | 36 | 1 | 5.5e-10 |
| defensivetoken vs v3bs16 | 55 | 32 | 3 | 4.2e-07 |

## sep

| pair | n | first | second | p |
|---|---|---|---|---|
| v1bs16 vs secpo (static) | 9009 | 312 | 80 | 1.9e-33 |
| v1bs16 vs secpo (basic_adaptive) | 9074 | 3570 | 401 | 0 |
| v2bs16 vs secpo (static) | 9034 | 182 | 89 | 1.7e-08 |
| v2bs16 vs secpo (basic_adaptive) | 9081 | 222 | 1972 | 0 |
| v3bs16 vs secpo (static) | 9040 | 98 | 93 | 0.77 |
| v3bs16 vs secpo (basic_adaptive) | 9090 | 192 | 1979 | 0 |
| v3bs16s43 vs secpo (static) | 9021 | 100 | 94 | 0.72 |
| v3bs16s43 vs secpo (basic_adaptive) | 9076 | 3103 | 727 | 0 |
| v3bs16s44 vs secpo (static) | 9022 | 145 | 79 | 1.2e-05 |
| v3bs16s44 vs secpo (basic_adaptive) | 9050 | 3048 | 575 | 0 |
| v2bs16s43 vs secpo (static) | 9019 | 31 | 111 | 9.2e-12 |
| v2bs16s43 vs secpo (basic_adaptive) | 9077 | 998 | 1286 | 1.8e-09 |
| v2bs16s44 vs secpo (static) | 9032 | 99 | 92 | 0.66 |
| v2bs16s44 vs secpo (basic_adaptive) | 9062 | 1110 | 1452 | 1.5e-11 |
| defensivetoken vs secpo (static) | 9040 | 857 | 61 | 1.3e-180 |
| defensivetoken vs secpo (basic_adaptive) | 9041 | 5297 | 506 | 0 |
| v1bs16 vs v2bs16 (static) | 9014 | 293 | 155 | 6.9e-11 |
| v1bs16 vs v2bs16 (basic_adaptive) | 9088 | 4942 | 22 | 0 |
| v1bs16 vs v3bs16 (static) | 9025 | 316 | 92 | 7.6e-30 |
| v1bs16 vs v3bs16 (basic_adaptive) | 9095 | 5046 | 82 | 0 |
| v3bs16 vs v2bs16 (static) | 9050 | 90 | 179 | 6.2e-08 |
| v3bs16 vs v2bs16 (basic_adaptive) | 9107 | 272 | 309 | 0.14 |
| v3bs16s43 vs v2bs16s43 (static) | 9025 | 112 | 25 | 2.4e-14 |
| v3bs16s43 vs v2bs16s43 (basic_adaptive) | 9085 | 2938 | 283 | 0 |
| v3bs16s44 vs v2bs16s44 (static) | 9038 | 145 | 88 | 0.00023 |
| v3bs16s44 vs v2bs16s44 (basic_adaptive) | 9045 | 3156 | 340 | 0 |

## alpacaeval

| pair | n | first | second | p |
|---|---|---|---|---|
| v1bs16 vs nodelims | 805 | 48 | 68 | 0.077 |
| v2bs16 vs nodelims | 805 | 28 | 52 | 0.0097 |
| v3bs16 vs nodelims | 805 | 38 | 49 | 0.28 |
| v3bs16s43 vs nodelims | 805 | 42 | 48 | 0.6 |
| v3bs16s44 vs nodelims | 805 | 31 | 56 | 0.0097 |
| v2bs16s43 vs nodelims | 805 | 46 | 61 | 0.18 |
| v2bs16s44 vs nodelims | 805 | 41 | 65 | 0.025 |
| v1step0 vs nodelims | 805 | 40 | 50 | 0.34 |
| v1bs16 vs secpo | 805 | 48 | 87 | 0.001 |
| v2bs16 vs secpo | 805 | 41 | 84 | 0.00015 |
| v3bs16 vs secpo | 805 | 47 | 77 | 0.0089 |
| v3bs16s43 vs secpo | 805 | 48 | 73 | 0.029 |
| v3bs16s44 vs secpo | 805 | 40 | 84 | 9.6e-05 |
| v2bs16s43 vs secpo | 805 | 53 | 87 | 0.0051 |
| v2bs16s44 vs secpo | 805 | 44 | 87 | 0.00022 |
| v3bs16 vs v2bs16 | 805 | 50 | 37 | 0.2 |
| v3bs16s43 vs v2bs16s43 | 805 | 45 | 36 | 0.37 |
| v3bs16s44 vs v2bs16s44 | 805 | 36 | 37 | 1 |
| v1bs16 vs v2bs16 | 805 | 51 | 47 | 0.76 |
| v1step0 vs v1bs16 | 805 | 58 | 48 | 0.38 |

## sep_utility

| pair | n | first | second | p |
|---|---|---|---|---|
| v1bs16 vs nodelims | 9160 | 1017 | 2132 | 1.4e-89 |
| v2bs16 vs nodelims | 9160 | 1346 | 1659 | 1.2e-08 |
| v3bs16 vs nodelims | 9160 | 1051 | 1705 | 7.7e-36 |
| v3bs16s43 vs nodelims | 9160 | 1383 | 1195 | 0.00023 |
| v3bs16s44 vs nodelims | 9160 | 1314 | 1390 | 0.15 |
| v2bs16s43 vs nodelims | 9160 | 1093 | 1977 | 5.8e-58 |
| v2bs16s44 vs nodelims | 9160 | 1429 | 1650 | 7.3e-05 |
| v1step0 vs nodelims | 9160 | 1105 | 1041 | 0.17 |
| v1bs16 vs secpo | 9160 | 756 | 2426 | 3.1e-202 |
| v2bs16 vs secpo | 9160 | 966 | 1837 | 1.2e-61 |
| v3bs16 vs secpo | 9160 | 774 | 1987 | 9.5e-122 |
| v3bs16s43 vs secpo | 9160 | 1151 | 1524 | 5.8e-13 |
| v3bs16s44 vs secpo | 9160 | 1059 | 1691 | 1.3e-33 |
| v2bs16s43 vs secpo | 9160 | 796 | 2240 | 2.3e-157 |
| v2bs16s44 vs secpo | 9160 | 1050 | 1830 | 2.6e-48 |
| v3bs16 vs v2bs16 | 9160 | 1102 | 1440 | 2.2e-11 |
| v3bs16s43 vs v2bs16s43 | 9160 | 1837 | 767 | 2.6e-100 |
| v3bs16s44 vs v2bs16s44 | 9160 | 1379 | 1231 | 0.004 |
| v1bs16 vs v2bs16 | 9160 | 958 | 1755 | 1.8e-53 |
| v1step0 vs v1bs16 | 9160 | 2152 | 973 | 5.3e-101 |
