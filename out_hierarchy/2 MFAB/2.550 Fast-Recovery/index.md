## 2.550 Fast Recovery

If the option value is True, the recovery from numerical infeasibilty is faster at the cost of solution quality. At times, CPLEX finds the solution to be optimal infeasible. If Fast Recovery is True, these infeasibilities are ignored and the solver continues without going into a complete infeasibility recovery (through reopt of all preceding objective levels).

Default: True

