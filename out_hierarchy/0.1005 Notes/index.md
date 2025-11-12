## 0.1005 Notes :

- l If SKUPlanningParam:SKULotsizeEnableSw is 1 and there are no values defined in SKUPlanningParam:MinMPSQty and SKUPlanningParam:IncMPSQty, irrespective of the lotsizes defined for the supply methods, the Generate Master Plan process plans assuming there are no lot-size constraints.
- l If the capacity to produce, source, or purchase the lot-size of an item is more than the residual capacity or capacity in a bucket, the item is not produced, sourced, or purchased and the corresponding plan orders, plan arrivals, or purchase orders are not created.

