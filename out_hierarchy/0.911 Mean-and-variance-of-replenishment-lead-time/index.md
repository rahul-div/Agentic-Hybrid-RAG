## 0.911 Mean and variance of replenishment lead time

To specify these parameters, you must populate the following columns:

SKUSafetyStockParam:AvgLeadTime: The average (or mean) lead time for a replenishment. If this column is not populated, the Statistical Safety Stock process uses SKUPlanningParam:PlanLeadTime for DRP SKUs (SKU:ReplenType 1) or SKUPlanningParam:MfgLeadTime for MPS SKUs (SKU:ReplenType 2). For SKU:ReplenTypes 3, 4, or 5, you must specify AvgLeadTime or the system generates an exception and stops processing for the SKU.

SKUSafetyStockParam:LeadTimeSD: The lead time standard deviation. You must estimate the standard deviation of the replenishment lead time for this SKU externally, based on statistics of actual observed replenishment lead times.

