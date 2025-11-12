## 2.591 Alternate Solve

This functionality allows to solve each LP objective in two parallel threads (main thread and alternate solve thread). In the main thread, the objective is solved with user-defined parameter settings. In the alternate solve thread, the objective is solved with CPX\_PARAM\_ADVIND parameter set to 2 (that is CPLEX advanced start enabled with presolve) and LP Method set as Primal Simplex.

When one of the two threads completes solving an objective, the solve on the other thread is terminated automatically and it starts to solve the next objective using two parallel threads. This process continues for all the objectives. This process of solving each objective in two parallel threads helps to reduce the run time of Generate Master Plan (LPOpt) process.

To enable this functionality, in the Advanced Tab of the Generate Master Plan (LPOpt) process page, set the enable\_alternate\_solve option to 1. If the option is set to 0 (default), the Alternate Solve functionality is disabled. The following options helps to tune the performance of this functionality:

| Option                     | Description                                                                             |
|----------------------------|-----------------------------------------------------------------------------------------|
| alt_solve_cpx_param_epmrk  | Parameter to choose the Markowitz tolerance value on the alternate solve thread.        |
| alt_solve_cpx_param_pprind | Parameter to choose the Primal Simplex Pricing algorithm on the alternate solve thread. |

Note : Alternate Solve functionality is not supported when LPOpt solver is set as MPA in the Generate Master Plan (LPOpt) page.

