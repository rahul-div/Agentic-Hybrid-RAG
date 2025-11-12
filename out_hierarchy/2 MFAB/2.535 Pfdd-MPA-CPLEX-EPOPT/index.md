## 2.535 Pfdd: MPA CPLEX EPOPT

The option sets the optimality tolerance used by CPLEX when solving the master problem. It is different from the pfdd: MPA OPTIMALITY TOL parameter, which is used inside MPA to determine whether a path is considered to be an improving path.

Default value: 1.00e-06

Pfdd: MPA FEASIBILITY TOL

When the MPA solver is used, the option value helps to decide if a problem is really infeasible (and inform LPOPT). Set it to a high value to overcome infeasibilities with ill-conditioned problems.

Default value: 1.00e-07

Pfdd: MPA OPTIMALITY TOL

The option value is the tolerance used by the MPA solver for deciding whether the solution arrived at is optimal or if paths must be added to improve the optimal solution. For some situations, the option has

to be tightened if MPA is not arriving at the optimal plan by default.

Default value: 1.00e-07

Pfdd:CPX PARAM EPRHS

Specifies the CPLEX Feasibility Tolerance during the campaign planning while using the MPA solver.

Default: 1e-06

