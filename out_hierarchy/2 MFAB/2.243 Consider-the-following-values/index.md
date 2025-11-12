## 2.243 Consider the following values:

- l SKUPlanningParam:MPSRule = 1
- l SKUPlanningParam:MPSCovDur = 7 days
- l ProductionMethod:MinQty = 200
- l ProductionMethod:IncQty = 75

Note : All the plan orders created in this scenario are the aggregated plan orders.

In this scenario, there is a demand (Priority1) of 500 units on 28th April at the Plant as the independent demand of 500 quantity is placed at FG @ DC. The stock available is about to drop to below zero, so the supply is needed on the same date. The Calculate Master Plan process ensures that there is no coverage duration seven days before and after 28th April. Therefore, the DT solver tries to plan the minimum order of 200 on 28th April as there is no minimum order created. The DT solver creates a plan order of 500 units (200+75*4) on 28th April and the coverage duration starts on 28th April.

There is a demand of 500 units on 23rd April (Priority 2) at the Plant and supply is needed on the same date. The Supply Need Date falls in the coverage duration that starts on 28th April, where the minimum quantity is already created. Therefore, seven incremental quantities of 75 each are created on 28th April which is 525 (75*7).

There is a plan order for a supply method for each coverage duration. While publishing, all the supplies (minimum and increments) that are created with the same supply method within the coverage duration is aggregated to a single plan order as the AggregateCovDurSupplies property is set to TRUE . The scheduled date of a single supply is the coverage duration scheduled date, irrespective of the resource loading end date for different supplies within a coverage duration. This logic works at all levels of the supply chain.

