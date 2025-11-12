## 0.614 Minimum utilization

When creating an objective set in the Define Optimization Goals process page, after you enter the Independent Demand objectives, do the following:

1. Enter the Minimize operation plans in plan horizon objective to ensure that unnecessary operation plans are not created to meet the minimum utilization objective.
2. Enter the Respect minimum resource utilization limit objective, for the solver to consider the minimum utilization percentage when the Generate Master Plan (LpOpt) process is run.

Note : In the OrderBy field in the Define Optimization Goals process page, select Need date descending if it is important to ensure minimum utilization in time-buckets closer to the Just in Time (JIT) time bucket.

