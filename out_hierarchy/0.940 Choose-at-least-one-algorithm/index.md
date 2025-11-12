## 0.940 Choose at least one algorithm

Select one or more of the following algorithms to run with the Calculate Statistical Safety Stock process.

- l Average Demand: The Calculate Statistical Safety Stock process computes the average demand and populates the AvgDmd table.

Note : If the average demand calculated is negative, the system sets it to 0, and therefore the statistical safety stock is 0.

- l SKU MSE: The Calculate Statistical Safety Stock process computes the Mean Squared Error (MSE) and populates the MSE table. (SKU MSE is included in systems that have Demand plus Fulfillment/Distribution)
- l Demand Variable: The Calculate Statistical Safety Stock process computes the demand variance and populates the DmdVar table.
- l Statistical Safety Stock: The Calculate Statistical Safety Stock process calculates and adjusts statistical safety stock values and populates the StatSS and/or the SKUSafetyStockParam:SSCov.
- l Economic Order Quantity (EOQ): The Calculate Statistical Safety Stock process calculates Economic Order Quantity values determined by your selection from the Type drop-down menu, as follows:
- o Type : The type of economic order quantity values you want to calculate:
- n Incremental DRP Qty / Incremental MPS Qty: Populates the SKUPlanningParam:IncDRPQty and IncMPSQty columns.
- n Minimum DRP Qty / Minimum MPS Qty: Populates the SKUPlanningParam:MinDRPQty and MinMPSQty columns.
- n Maximum On Hand: Populates the SKUPlanningParam:MaxOH column.
- n Maximum Coverage Duration: Populates the SKUPlanningParam:MaxCovDur column.
- n DRP Coverage Duration / MPS Coverage Duration: Populates the SKUPlanningParam:DRPCovDur and MPSCovDur.

