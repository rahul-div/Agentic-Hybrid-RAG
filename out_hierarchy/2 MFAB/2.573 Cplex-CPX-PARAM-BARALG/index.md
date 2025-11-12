## 2.573 Cplex: CPX PARAM BARALG

If the Barrier algorithm is used for optimization, the standard barrier algorithm is used by default (same behavior as setting Cplex: CPX\_PARAM\_BARRIER to 3). In most cases, this is the fastest algorithm. In some cases, the standard barrier algorithm might show a slow rate of convergence because of which CPLEX stops optimization and LP might term the problem as infeasible. In these cases, you can specify the Cplex: CPX\_PARAM\_BARRIER option value as 1 to use a different infeasibility estimate start BARRIER algorithm instead of the standard BARRIER algorithm. You can set the option value as 2 to use the infeasibility constant start BARRIER algorithm.

Default: 0

