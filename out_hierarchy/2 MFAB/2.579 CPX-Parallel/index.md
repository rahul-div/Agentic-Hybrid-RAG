## 2.579 CPX Parallel

Typically, the LP method associated with an objective is changed as and when run-time degrades, often resulting in a production-down situation. To avoid this, you can make LPOpt try different combination of optimization methods in parallel for each objective and let LPOpt use the solution of the fastest method in the solution sequence. The other slow methods for the objective are stopped. The next objective is again run in all selected methods in parallel. You can select one of the following option values:

- l Primal Barrier: The objective is solved in parallel using the Primal and Barrier algorithms.
- l Primal Barrier Dual : The objective is solved in parallel using all three algorithms. In this case, the memory usage is twice the regular run of using only one method.
- l Primal Dual : The objective is solved in parallel using the Primal and Dual algorithms.

Note : The CPX Parallel option is not valid when the MPA solver is used.

Default: No value is specified. Parallel runs do not happen.

