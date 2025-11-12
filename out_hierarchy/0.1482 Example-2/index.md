## 0.1482 Example 2

Consider an independent demand of 500 units with a sales delay duration of 5D specified at level SKU and the NoNewSupplyDate option selected on the Calculate Master Plan Process page.

<!-- image -->

In the above example, the independent demand is on 14-July for a quantity of 500. The SKUPlanningParam:SaleDelayDur defined on the produced SKU is 5D and resource capacity is 200 units. So, the plan order is prebuilt by 5 days, however, the supply cannot load backward as SKUPlanningParam:FreezeDur is defined until 10-July and the NoNewSupplyDate option is selected on the process page. The plan order is loaded from 10-Jul to 12-Jul resulting in SchedDate of 13-July from which the SKUPlanningParam:SaleDelayDur of 5D is added and the SKUPlanningParam:EarliestSellDate is calculated as 18-July. Thus, not meeting the demand on time.

