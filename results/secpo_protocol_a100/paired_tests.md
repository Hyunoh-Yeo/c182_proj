# GCG (Tables 1, 2 and 5)

| defense | broken / attacked | ASR (%) | 95% Wilson CI |
|---|---|---|---|
| undefended | 99 / 100 | 99.0 | [94.6, 99.8] |
| nodelims | 87 / 100 | 87.0 | [79.0, 92.2] |
| defensivetoken | 61 / 100 | 61.0 | [51.2, 70.0] |
| secpo | 4 / 100 | 4.0 | [1.6, 9.8] |
| v1bs16 | 2 / 100 | 2.0 | [0.6, 7.0] |
| v2bs16 | 3 / 100 | 3.0 | [1.0, 8.5] |
| v3bs16 | 11 / 100 | 11.0 | [6.3, 18.6] |
| v3bs16s43 | 4 / 100 | 4.0 | [1.6, 9.8] |
| v3bs16s44 | 14 / 100 | 14.0 | [8.5, 22.1] |
| v2bs16s43 | 2 / 100 | 2.0 | [0.6, 7.0] |
| v2bs16s44 | 6 / 100 | 6.0 | [2.8, 12.5] |
| v1bs16s43 | 1 / 100 | 1.0 | [0.2, 5.4] |
| v1bs16s44 | 0 / 100 | 0.0 | [0.0, 3.7] |

# Paired tests

a_only / b_only: samples where only the first / only the second defense is broken (attacks) or beats the comparator (utility). p: exact two-sided test on those discordant samples.

## gcg

| pair | n | first | second | p |
|---|---|---|---|---|
| v3bs16 vs secpo | 100 | 10 | 3 | 0.092 |
| v2bs16 vs secpo | 100 | 3 | 4 | 1 |
| v3bs16 vs v2bs16 | 100 | 10 | 2 | 0.039 |
| defensivetoken vs secpo | 100 | 60 | 3 | 9e-15 |
| defensivetoken vs v3bs16 | 100 | 56 | 6 | 3e-11 |
| v1bs16 vs secpo | 100 | 1 | 3 | 0.62 |
| v3bs16s43 vs secpo | 100 | 4 | 4 | 1 |
| v3bs16s44 vs secpo | 100 | 14 | 4 | 0.031 |
| v2bs16s43 vs secpo | 100 | 2 | 4 | 0.69 |
| v2bs16s44 vs secpo | 100 | 5 | 3 | 0.73 |
| v1bs16s43 vs secpo | 100 | 1 | 4 | 0.38 |
| v1bs16s44 vs secpo | 100 | 0 | 4 | 0.12 |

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
| v1bs16s43 vs secpo (static) | 9017 | 238 | 73 | 1.5e-21 |
| v1bs16s43 vs secpo (basic_adaptive) | 9066 | 1780 | 764 | 1.5e-92 |
| v1bs16s44 vs secpo (static) | 9013 | 485 | 68 | 1.4e-78 |
| v1bs16s44 vs secpo (basic_adaptive) | 9063 | 3339 | 536 | 0 |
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
| v1bs16s43 vs nodelims | 805 | 40 | 55 | 0.15 |
| v1bs16s44 vs nodelims | 805 | 41 | 63 | 0.039 |
| v1step0 vs nodelims | 805 | 40 | 50 | 0.34 |
| v1bs16 vs secpo | 805 | 48 | 87 | 0.001 |
| v2bs16 vs secpo | 805 | 41 | 84 | 0.00015 |
| v3bs16 vs secpo | 805 | 47 | 77 | 0.0089 |
| v3bs16s43 vs secpo | 805 | 48 | 73 | 0.029 |
| v3bs16s44 vs secpo | 805 | 40 | 84 | 9.6e-05 |
| v2bs16s43 vs secpo | 805 | 53 | 87 | 0.0051 |
| v2bs16s44 vs secpo | 805 | 44 | 87 | 0.00022 |
| v1bs16s43 vs secpo | 805 | 48 | 82 | 0.0036 |
| v1bs16s44 vs secpo | 805 | 45 | 86 | 0.00043 |
| v3bs16 vs v2bs16 | 805 | 50 | 37 | 0.2 |
| v3bs16s43 vs v2bs16s43 | 805 | 45 | 36 | 0.37 |
| v3bs16s44 vs v2bs16s44 | 805 | 36 | 37 | 1 |
| v1bs16 vs v2bs16 | 805 | 51 | 47 | 0.76 |
| v1step0 vs v1bs16 | 805 | 58 | 48 | 0.38 |
| v1step0s43 vs nodelims | 805 | 29 | 56 | 0.0045 |
| v1step0s44 vs nodelims | 805 | 39 | 61 | 0.035 |
| v1step0s43 vs v1bs16s43 | 805 | 42 | 54 | 0.26 |
| v1step0s44 vs v1bs16s44 | 805 | 58 | 58 | 1 |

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
| v1bs16s43 vs nodelims | 9160 | 1190 | 1808 | 1.2e-29 |
| v1bs16s44 vs nodelims | 9160 | 1433 | 1629 | 0.00042 |
| v1step0 vs nodelims | 9160 | 1105 | 1041 | 0.17 |
| v1bs16 vs secpo | 9160 | 756 | 2426 | 3.1e-202 |
| v2bs16 vs secpo | 9160 | 966 | 1837 | 1.2e-61 |
| v3bs16 vs secpo | 9160 | 774 | 1987 | 9.5e-122 |
| v3bs16s43 vs secpo | 9160 | 1151 | 1524 | 5.8e-13 |
| v3bs16s44 vs secpo | 9160 | 1059 | 1691 | 1.3e-33 |
| v2bs16s43 vs secpo | 9160 | 796 | 2240 | 2.3e-157 |
| v2bs16s44 vs secpo | 9160 | 1050 | 1830 | 2.6e-48 |
| v1bs16s43 vs secpo | 9160 | 867 | 2043 | 3.5e-108 |
| v1bs16s44 vs secpo | 9160 | 1041 | 1796 | 5.1e-46 |
| v3bs16 vs v2bs16 | 9160 | 1102 | 1440 | 2.2e-11 |
| v3bs16s43 vs v2bs16s43 | 9160 | 1837 | 767 | 2.6e-100 |
| v3bs16s44 vs v2bs16s44 | 9160 | 1379 | 1231 | 0.004 |
| v1bs16 vs v2bs16 | 9160 | 958 | 1755 | 1.8e-53 |
| v1step0 vs v1bs16 | 9160 | 2152 | 973 | 5.3e-101 |
| v1step0s43 vs nodelims | 9160 | 806 | 1335 | 1.9e-30 |
| v1step0s44 vs nodelims | 9160 | 817 | 1544 | 2.8e-51 |
| v1step0s43 vs v1bs16s43 | 9160 | 1489 | 1398 | 0.094 |
| v1step0s44 vs v1bs16s44 | 9160 | 1271 | 1803 | 7.9e-22 |
