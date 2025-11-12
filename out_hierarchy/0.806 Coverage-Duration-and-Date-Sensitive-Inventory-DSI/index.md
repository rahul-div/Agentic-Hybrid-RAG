## 0.806 Coverage Duration and Date Sensitive Inventory (DSI)

When using Coverage Duration with DSI items, Supply will be created by taking into account the Expiration date of that SKU.

When SREProperty: AGGREGATECOVDURSUPPLIES is set as FALSE, all the PlanOrders will have the same Expiration Date as Expiration date of all the individual PlanOrders will be calculated from the CovDurSchedDate and not from the individual PlanOrder SchedDate.

