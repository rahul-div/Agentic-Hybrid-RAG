## 0.1412 Deep Tree and MAP

Do not support this method of campaign planning.

LPOpt

Supports big bucket campaign planning.

Define the inputs for big bucket campaign planning

1. Define a production family calendar as follows:
- a. In the Cal table, enter the values to define a Production Family calendar (Cal:Type is 24 ).
- b. In the CalPattern table, enter the values to define a pattern for the Production Family calendar.
- c. In the CalAttribute:Attribute column, enter the following:
5. l 50 - Max Starts Per Bucket : In the corresponding CalAttribute:Value column, enter the maximum number of production methods that can start in a bucket, for a production family. For example, if there are eight production methods in a production family and for a time bucket this attribute value is five, when campaign planning is run, only five production methods can start in the bucket even if there is capacity to start all eight production methods.
6. l 51 - Max Num ChgOver : In the corresponding CalAttribute:Value column, enter the maximum number of changeovers that can happen from a time bucket to the next. A changeover involves stopping a production method in the previous time bucket and starting a new production method in the current time bucket.

- l 54 - Campaign Working Bucket : During campaign planning, if you want to specify a specific time bucket as a holiday, in the corresponding CalAttribute:Value column, enter 0 . If the minimum run time is considered during campaign planning, the time bucket for which a holiday is declared is not considered when counting the number of buckets in which the SKU must be produced.
- d. To associate the calendar with a production family, in the ProductionFamily:ProdFamilyCal column, enter the Production Family calendar name.
2. To specify a minimum run time for a SKU, to be considered when the campaign planning heuristic is run, in the SKUPlanningParam:CampaignMinProdDur column, enter an appropriate value.
3. In the following columns of the of the ProductionMethod table, enter the appropriate values:
- l CampaignMinQty

Note : If the minimum run time constraint is specified, you must specify a CampaignMinQty value. The CampaignMinQty must be set to the minimum lot-size defined and this must be equal to the incremental lot-size.

If the production must newly start on a SKU in the current bucket, the process verifies if it is possible to produce it within the minimum run time period. If it is possible, the plan orders are bound by the CampaignMinQty specified, for the current and next buckets.

- l CampaignPriority
- l EveryBucketLoadSw
- l LastCampaignStartSw
- l ProdFamily
4. Assign weights to time buckets, using the CampaignBucketWeight table.
5. In the Generate Master Plan (LPOpt) process page, from the Campaign Workflow drop-down list, select Big Bucket and in the fields that are enabled, enter the appropriate values.

