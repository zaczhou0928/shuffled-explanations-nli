# T5 reference run (Appendix H of the report)

The folder `t5_reproduction/` holds the code for the shuffled-rationale run in the original recipe
of Hsieh et al. (2023): T5 v1.1 Base, task-prefix objective, 12.5% of e-SNLI, one seed. It was run
on a Colab T4 and is independent of the main pipeline in `src/`.

| File | Purpose |
|---|---|
| `t5_reproduction/README.md` | Method, settings and how to reproduce |
| `t5_reproduction/train_group_c.py` | Wrapper around the upstream trainer that shuffles rationale tokens |
| `t5_reproduction/run_group_c.sh` | Clones the upstream repository and launches the wrapper |
| `t5_reproduction/observed_results.txt` | Output of the original run |
| `t5_reproduction/requirements.txt` | Package versions used on Colab |

Test accuracy on the 9,824 SNLI test pairs: answer only 8,622 (87.76%), intact rationale 8,792
(89.50%), shuffled rationale 8,633 (87.88%).
