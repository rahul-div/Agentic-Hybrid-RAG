## 0.915 To use this option:

- l Verify the values in the following columns:
- o DFU:NetFcstMSESmConst (Net Forecast Mean Squared Error Smoothing Constant) must have a value between 0 and 1. Higher values give more weight to the new DFU:NetFcstMSE.
- o SKUSafetyStockParam:NetFcstMSESmConst (Net Forecast Mean Squared Error Smoothing Constant) must have a value between 0 and 1. Higher values give more weight to the new MSE:MSE.
- o DFUToSKU:ConvFactor (Conversion Factor) and DFUtoSKU:AllocFactor (Allocation Factor) adjust the value in DFU:NetFcstError for each DFU mapped to a SKU.
- l Run the Calculate Net Forecast Error process immediately after posting demand and updating DFU:DmdPostDate and before running a Calculate Model process. (If DFU:DmdPostDate is updated in batch, include CalcNetFcstError as the next instruction in the batch instruction list.) The Calculate Net Forecast Error process captures the residual forecast error and stores it in DFU:NetFcstError. It also smooths the DFU-level Mean Squared Error (DFU: NetFcstMSE), which the system does not use in inventory management. (If your system includes Demand but not Fulfillment/Distribution, you may want to export DFU:NetFcstMSE to another planning system.)
- l Ensure the SKU MSE option on the Calculate Statistical Safety Stock process is selected in order to map the DFU-level errors into SKU-level errors and smooth the Mean Squared Error for the SKU .

If there is no row in the MSE table, the SKU MSE process changes it to the statistical MSE. It does that by mapping values in the statistical MSE at the DFU level through the DFUtoSKU table. To map DFU errors into SKU errors, the system uses this calculation, including all DFUs mapped to the SKU at DFU: DmdPostDate:

MSE:MSE = (Summation (DFU:StatMSE × DFUToSKU:ConvFactor DFUtoSKU:AllocFactor))

