## 2.383 Campaign Workflow

Select one of the following:

- l None : The master plan is not run through the campaign planning heuristic.
- l Big Bucket : The master plan is run through the big bucket campaign planning heuristic. See Big bucket campaign planning. If this value is selected, the following fields are enabled:
- o Duration : Duration for which campaign planning is performed. For example, if  Plan Duration is 90D and the value entered in this field is 10D, campaign planning is performed for the first ten days from Start date, provided the campaign planning Freeze Duration is 0D. The default value of this field is 7D.
- o Freeze Duration : Duration from Start Date during which the master plan is frozen and campaign planning is not performed. For example, if Plan Duration is 90D, Duration is 10D, and the value entered in this field is 2D, campaign planning is not performed during the first two days from Start Date. Campaign planning is performed from the third day to the tenth day. The default value of this field is 0D.
- o Respect Campaign Min Qty : Specifies whether ProductionMethod:CampaignMinQty is considered when the campaign planning heuristic is run, if the Minimize campaign minimum quantity violation objective is part of the objective set used.

Note : If the check box is selected, the Generate Master Plan (LPOpt) process tries to meet ProductionMethod:CampaignMinQty. If by meeting ProductionMethod:CampaignMinQty the material and capacity constraints are violated, the ProductionMethod:CampaignMinQty is not respected.

- o Respect Campaign Priority : Specifies whether ProductionMethod:CampaignPriority is considered when the campaign planning heuristic is run.
- o Respect Campaign Min Prod Dur : Specifies whether SKUPlanningParam:CampaignMinProdDur is considered when the campaign planning heuristic is run.

Note : The Generate Master Plan (LPOpt) process converts a duration ( Duration and Freeze Duration ) that is specified in days into time buckets. For example, if Duration is 20D and the planning horizon is split into10 daily LP buckets followed by 10 weekly LP buckets, the 20 days campaign duration is converted to 12 campaign buckets (10 daily buckets and two weekly buckets, that is, 24 days) although the 12 campaign buckets are an over-estimation of the actual campaign duration.

