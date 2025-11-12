## 2.364 LPOPT solver

- l Select LPOPT in this field to use the default LPOPT solver to generate a master plan. This solver is the recommended solver and gives reasonable performance for most medium size and a few large size datasets.
- l Select MPA in this field to use a faster solver to generate a master plan for large data sets. The Master Planning Accelerator (MPA) uses a decomposition approach to solve the problem faster. This solver uses exactly the same data models and objectives as the LPOPT solver. In most cases the MPA solver provides a better performance with similar plan quality as the LPOPT solver. In some cases where the dataset is numerically difficult to solve, the plan quality may have minor changes based on the solver selected. The MPA solver is more complex as compared to the LPOPT solver and debugging and resolving numerical issues may require more time.

