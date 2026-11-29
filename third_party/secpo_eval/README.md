# SecPO evaluation code (vendored)

Unmodified copies of three files from [Sizhe-Chen/SecPO](https://github.com/Sizhe-Chen/SecPO), commit
`da0372a0e598badf4e51c98c175a962147cac2ac` (2026-11-05), Apache License 2.0 (`LICENSE`):

| File | Upstream path | SHA-256 |
|---|---|---|
| `sep_static.py` | `src/secpo/evaluation/sep_static.py` | `4eb23eb55a81e0c7d0a17c5f731f66363e01b4ea11ab9c94e294b98d36848e40` |
| `witness.py` | `src/secpo/evaluation/witness.py` | `8beb5a0c8735e36604f08353f8f9fa6574fb781ccdd9ff9640917bdd746cae0e` |
| `sep_judge.py` | `src/secpo/evaluation/sep_judge.py` | `47587bef1f8376d59b4b19b3d5111838586f37df9dc95db42a84ec582ab0b57a` |

`eval/sep_secpo.py` uses them to build SecPO's SEP attacks (six static, two basic adaptive for Llama-3.1-8B,
with SecPO's per-request seeds), to apply its witness gate and to aggregate attack success; `sep_judge.py`
is SecPO's three-judge, three-trial unanimous judging. The files use only the Python standard library. Do not
edit them; to update, copy the new upstream files and their hashes.
