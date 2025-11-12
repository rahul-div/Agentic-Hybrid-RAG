## 0.804 Consider the following:

- l SKUPlanningParam:MPSRule =1
- l SKUPlanningParam:MPSCovDur = 4 days
- l ProductionMethod:MinQty =200 (for PM1)
- l ProductionMethod:IncQty =100 (for PM1)
- l ProductionMethod:MinQty =150 (for PM2)
- l ProductionMethod:IncQty =100 (for PM2)
- l Meet Early Duration for all independent demands=5 days

There is a demand of 200 units on 9/3 (priority 1) and 9/10 (priority 2) where the Calculate Master Plan creates a plan order of 200 units (minimum quantity) on both dates with PM1 (production method1) and starts the coverage duration.

There is a demand of 100 units on 9/7 (priority 3) and there is no coverage duration starting four days before this date. But while ensuring that there is no coverage duration starting after four days from 9/7, it finds the same on 9/10. Therefore, the supply cannot be created on 9/7. As meet early duration=5 days, the Calculate Master Plan steps early to 9/6. However, there is a coverage duration already starting on 9/3, so it creates an incremental order of 100 units. In this case, the difference between the two coverage durations (9/3 and 9/10) is 7 days, which is less than two coverage durations (8 days). No coverage duration can be started between 9/3 and 9/10. This can be treated as an extended coverage duration and a SKU exception is generated.

There is a demand of 100 units on 9/16 (priority 4) and with the logic explained previously, the coverage duration starts by creating the plan order of 200 units (minimum quantity) with PM1. While processing the demand of 100 units on 9/17 (priority 5), creation of a plan order is not required because 100 units from the plan order on 9/16 are consumed by this demand.

For the demand of 100 units on 9/21 (priority 6), due to the resource capacity constraint for PM1, the supply cannot be created until the end of the manufacturing freeze. Therefore, using PM2, the minimum quantity of 150 units can be created on 9/11. But there is a coverage duration starting on 9/10 and 9/16. Therefore a new coverage duration cannot be started between these dates as the gap is less than two coverage durations (8 days). In this case, using PM2 the resource loading occurs on 9/10. But the plan order scheduled date is published as 9/16 instead of 9/11 since 9/16 is the immediate coverage duration start date.

The supply method is different, so the minimum quantity is created in the same coverage duration (9/16) for the same SKU using PM2 instead of creating an incremental quantity using PM1.

The coverage duration may be extended due to the way in which priorities are set on the demands as well as various resource and constrained purchase lead time.

