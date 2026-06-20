| controller | cost_rank | objective_rank | carbon_rank | VPP_RMSE_rank | DR_success_rank | DR_violation_rank | terminal_SOC_rank | average_rank | best_tradeoff_flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Residual Safe-SAC v2 | 5.0 | 1.0 | 3.0 | 4.0 | 3.0 | 3.0 | 2.0 | 3.0 | True |
| residual Safe-SAC | 1.0 | 3.0 | 1.0 | 6.0 | 2.0 | 2.0 | 8.0 | 3.2857142857142856 | False |
| tou_self_consumption | 3.0 | 5.0 | 4.0 | 1.0 | 5.0 | 5.0 | 5.0 | 4.0 | False |
| greedy_tracking | 6.0 | 4.0 | 6.0 | 3.0 | 4.0 | 4.0 | 4.0 | 4.428571428571429 | False |
| rule_based | 2.0 | 7.0 | 2.0 | 2.0 | 6.0 | 7.0 | 6.0 | 4.571428571428571 | False |
| direct Safe-SAC | 8.0 | 8.0 | 8.0 | 7.0 | 1.0 | 1.0 | 3.0 | 5.142857142857143 | False |
| carbon_aware | 4.0 | 6.0 | 5.0 | 5.0 | 6.0 | 6.0 | 7.0 | 5.571428571428571 | False |
| no_battery | 7.0 | 2.0 | 7.0 | 8.0 | 8.0 | 8.0 | 1.0 | 5.857142857142857 | False |

Note: no_battery is excluded from best_tradeoff_flag selection because it has no controllable VPP flexibility.
