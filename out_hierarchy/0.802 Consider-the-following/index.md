## 0.802 Consider the following:

- l SKUPlanningParam:MPSRule=1
- l SKUPlanningParam:MPSCovDur = 4 days
- l ProductionMethod:MinQty=100
- l ProductionMethod:IncQty=75
- l Meet Early Duration for all independent demands = 4 Days

Note: All plan orders displayed in the previous illustration are the aggregated plan orders.

In this scenario, there is a demand (priority1) of 100 units on 9/7. The stock available is about to drop below zero, so the supply is needed on the same date. Calculate Master Plan ensures that there is no coverage duration starting before four days from 9/7 first and then after four days from 9/7. Therefore, it tries to plan the minimum order on 9/7 as there is no minimum order created. It creates a plan order of 100 units on 9/7 and the coverage duration starts on 9/7.

There is a demand of 100 units on 9/8 (priority 2) and supply is needed on the same date. The supply need date falls in the coverage duration that starts on 9/7 where the minimum quantity is already created. Therefore, two incremental quantities of 75 each are created on 9/7. For the demand of 50 units on 9/9 (priority 3), the plan order is not created, because 50 units from the previous increment order are consumed by this demand.

There is a demand of 100 units on 9/13 (priority 4) and Calculate Master Plan ensures that there is no coverage duration starting before four days from 9/13 first and then after four days from 9/13. However, due to the resource capacity constraint, on 9/13, it can create plan order of 100 units on 9/12.

Coverage duration start Coverage duration Start

175

100

As the supply need date and scheduled date of a plan order are different, Calculate Master Plan ensures that there is no coverage duration starting after four days from 9/12 first and then before four days from 9/12. It does not find any and therefore the coverage duration starts on 9/12. When the next demand of 100 units on 9/14 (priority 5) is processed, it creates two incremental quantities of 75 each on 9/12 in the same way as explained previously for the demand on 9/8.

On 9/4 there is a demand of 100 units (priority 6). Calculate Master plan ensures that there is no coverage duration starting before four days from 9/4. However there is coverage duration starting on 9/7. Therefore, it cannot create the supply on 9/4. As meet early duration is specified, the independent demand steps early to 9/3 and ensures that there is no coverage duration starting four days before and after 9/3. Therefore, it tries to plan the minimum order on 9/3 as there is no minimum order created. It creates a plan order of 100 units on 9/3 and the coverage duration starts on 9/3. When the next demand of 75 units on 9/5 (priority7) is processed, an incremental quantity of 75 units is created on 9/3 in the same way as explained previously for the demand on 9/8.

Using the same logic, for demands of 100 and 125 quantities on 9/17 (priority 8) and 9/18 (priority 9) respectively, plan orders of 100 units (minimum) and 75 (incremental) are created on 9/17 since 50 units are available in the previous plan order created on 9/12. On 9/22 (priority 10), there is a demand of 75 units and no coverage duration starting four days before and after this date. It tries to plan the minimum order of 100 units on 9/22 as there is no minimum order created. However, due to the resource capacity constraint, supply can be created only on 9/17. Here, the supply need date and the plan order scheduled date are different. The coverage duration has already started on 9/17, so in this case the plan order is confined to 75 units in the form of an incremental quantity in this duration as the minimum order is already created.

With the same logic explained previously, for the demands of 100 and 75 on 9/23 and 9/24 (priority11 and 12), Calculate Master Plan creates plan orders of 100 units (minimum) and 75 units (increment) on 9/23 respectively. This coverage duration has started from 9/23. While processing the next demand of 75 on 9/28 (priority 13), there is no coverage duration starting four days before and after 9/28. It tries to plan minimum quantity on 9/28. However, due to the resource capacity constraint, supply can be created only on 9/25 by loading the resource 9/24. The supply need date and the plan order scheduled date are different. Therefore, it ensures that there is no coverage duration starting four days after 9/25 first. While ensuring that there no coverage duration started before 9/25, the Calculate Master Plan finds a coverage duration on 9/23. It determines if coverage duration can be started after four days from 9/23, which is on 9/27 by ensuring that no coverage duration has started within four days after 9/27. In this case it does not find any. Therefore, it retains this plan order of 100 units (minimum order) and starts the coverage duration after four days from 9/23, that is on 9/27.

However in this case, loading of the resource starts from 9/23 and ends on 9/24. But the plan order scheduled date is published as 9/27 instead of 9/24 since the coverage duration has started on 9/27. While analyzing the plan in plan analysis, you can view this plan order on the coverage duration start date.

There is one plan order for a supply method for each coverage duration. While publishing, all supplies (minimum and increments if any) that are created with the same supply method within the coverage duration are aggregated to a single plan order. The scheduled date of a single supply is the coverage duration start date, irrespective of resource loading end date for different supplies within a coverage duration.

Plan order

Demand

Demand Priority

Capacity: PM1

Coverage duration start

300:PM1

Coverage duration start

200:PM1

This explained logic works at all levels of supply chain.

