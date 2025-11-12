## 2.1177 Add planned order to an intermediate production step

You can add a planned order to an intermediate production step, using the Master Planner Workbench edit feature. For example, consider adding a planned order load quantity of 60 on a particular time bucket whose bucket size is 1D and the fixed load duration for the production step is 3D. When generating the planned order, Calculate Master Plan does not split the load quantity across multiple buckets, although the three buckets have enough load capacity. Instead, it allows you to add the planned order on the chosen bucket. However, Calculate Master Plan considers fixed load duration of the production step, while calculating time to load the previous and next steps.

