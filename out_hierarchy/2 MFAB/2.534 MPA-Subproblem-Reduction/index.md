## 2.534 MPA Subproblem Reduction

If the option value is set to a value greater than 0, tight MPA sub-problems are reduced by eliminating singleton and doubleton rows.

Default value: 0

Pfd: MPA OPTINFEASIBLE IS OPTIMAL

Optimal solutions sometimes contain small infeasibilities because of round-off errors. This causes MPA

to indicate the problem as infeasible. If the option value is set to True, such small infeasibilities are ignored.

Default: False

Chapter 4. Generate a master plan

964

Pfd: MPA ZERO RHS TOL

At times, the MPA solver stops responding because the master problem is on the edge of feasibility and infeasibility. If the option is set to a valid integer (for example, 6) the LPOpt solver verifies whether the RHS values of constraints, upper, and lower bounds (of the master problem) are insignificant (less than 10^-6). If the numbers are insignificant, the solver sets the small RHS numbers and bounds to zero. This prevents CPLEX from becoming infeasible during the bound shifting step.

If the option value is 0, no adjustment is performed.

Default value: 0

