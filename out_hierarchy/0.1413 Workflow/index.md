## 0.1413 Workflow

When you set up data, Define the inputs for big bucket campaign planning and run the Generate Master Plan (LPOpt) process. The campaign planning heuristic works as follows:

1. For the first time bucket in the campaign planning horizon, the master plan is generated without the campaign planning constraints.
2. The campaign planning heuristic looks ahead for the number of buckets specified in the CampaignBucketWeight table and ranks the production methods in the production family, based on the following:

- l The weights assigned in CampaingBucketWeight:Wgt and the consumption profile in the master plan.
- l Parameters of the Campaign Planning objective. This is a combined objective to perform the following based on the weight of each of the following items:
- l Maximize demand satisfaction
- l Minimize lateness
- l Minimize operation plans
- l Minimize inventory

See Define Optimization Goals process page.

3. Based on the ranks, the campaign planning constraints such as Max Starts Per Bucket , Max Num ChgOver , and Campaign Working Bucket (specified by the attributes of the Production Family calendar), and other constraints such as ProductionMethod:CampaignMinQty, ProductionMethod:CampaignPriority, and SKUPlanningParam:CampaignMinProdDur, the process selects certain production methods that can start in the current time bucket and disables the other production methods.

Note : If the campaign planning heuristic considers the minimum run time defined, the selected operations are bound by the CampaignMinQty.

4. The master plan is regenerated using the LP problem with the campaign planning constraints (campaigned LP problem) as the input.
5. Repeat the process from step 2, for the next time bucket and continue till the end of the campaign planning horizon or till the end of the planning horizon.

Note : If the consumption profile of the master plan suggests that certain production methods must be active to consume supply coming through VehicleLoadLine and SchedRcpts, the production methods are not disabled even if the campaign planning constraints are violated.

