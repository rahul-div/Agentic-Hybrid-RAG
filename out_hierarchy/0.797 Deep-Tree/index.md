## 0.797 Deep Tree

Use the coverage duration feature

Enterprise Supply Planning uses the Master Production Schedule rule (MPS planning rule), specified in SKUPlanningParam:MPSRule, to calculate supplies (planned orders, planned arrivals, and planned purchases) for SKUs. Enterprise Supply Planning supports the following rules:

- l Coverage (SKUPlanningParam:MPSRule is 1 )
- l Lot for Lot (SKUPlanningParam:MPSRule is 3 )

The Calculate Master Plan process calculates supplies based on the specified rule.

To use the coverage Master Production Schedule rule:

1. In SKUPlanningParam:MPSRule enter 1 .
2. In SKUPlanningParam:MPSCovDur, enter the duration for which demands are to be covered by planned orders, planned arrivals, and planned purchases.

Note : The SKUPlanningParam:MPSCovDur value must be greater than zero.

Note : If you set a rule other than the ones supported by Enterprise Supply Planning, the system uses the Lot for Lot rule by default.

