## 0.927 Adjust safety stock quantities

After safety stock has been calculated for a SKU, you can adjust the results with time-phased increase or reduction factors and apply them to that SKU. The adjustment factors can be either manually populated in the SeasonError table or calculated by the system. The Seasonal Error feature is used to calculate adjustment factors that allow you to address the problem of overstock situations during periods of low demand and stock shortage conditions during periods of high demand.

Whether and how these safety stock adjustments are made depends on the option you select in the SKUSafetyStockParam:StatSSAdjOpt. The following options are available:

- l Do not adjust (StatSSAdjOpt = 1). The preadjusted statistical safety stock calculated for the associated SKU is not adjusted using the adjustment factors in the SeasonError table.
- l Adjust using adjustment factors (StatSSAdjOpt = 2). See Adjust statistical safety stock using adjustment factors.
- l Adjust by increasing only (StatSSAdjOpt = 3). See Adjust safety stock by increasing only.

