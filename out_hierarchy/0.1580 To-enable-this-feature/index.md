## 0.1580 To enable this feature,

1. Set SKUPlanningParam:TargetEarlySw to 1 for the SKUs.
2. Set SKUDemandParam:TargetEarlyDur to the allowable early duration for build during the planning of the CustOrder or FcstOrder on the SKU.
3. Set SKUDmdGroupParam:TargetEarlyDur to the allowable early duration for build during the planning of the CustOrder or FcstOrder to override the value of SKUDemandParam:TargetEarlyDur at the SKU level.
4. Set CustOrder:TargetEarlyDur to the allowable early duration for build during planning of the customer order to override the value at the SKU + Cust level.
5. Set FcstOrder:TargetEarlyDur to the allowable early duration for build during planning of the forecast order to override the value at the SKU + DmdGroup level.

