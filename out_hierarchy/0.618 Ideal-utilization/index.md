## 0.618 Ideal utilization

When creating an objective set in the Define Optimization Goals process page, after you enter the Independent Demand objectives, perform the following:

1. Enter the Minimize operation plans in plan horizon objective to ensure that unnecessary operation plans are not created to meet the ideal utilization objective.
2. Enter the Respect ideal resource utilization limit objective, for the solver to consider the ideal utilization percentage when the Generate Master Plan (LpOpt) process is run.

Note : In the OrderBy field associated with this objective, select Need date descending if it is important to ensure ideal utilization in time-buckets closer to the Just in Time (JIT) time bucket.

