## 0.929 Adjust statistical safety stock using adjustment factors

You can adjust statistical safety stock to address the season variance of forecast error. When you select SKUSafetyStockParam:StatSSAdjOpt 2 or 3, the system adjusts the statistical safety stock using the adjustment factor in the SeasonError table. The following are the prerequisites for populating the SeasonError table:

- l You have defined a Demand calendar (DFU:DmdCal) for the number of forecast periods you want to refer (Cal:NumFcstPer).
- l You have run the Calculate Statistical Safety Stock process to populate the value in StatSS:Qty.
- l You have set values in the NumYears, SEOutlierOpt, SeasonErrorLag, and SEOutlierFactor columns of the DFU table, and you have run the Calculate Season Error process to populate the SeasonError table with top level DFUs (for example, with location of US).
- l You have run the Transfer History process with the Transfer Historical Forecast option selected to map the seasonality factor of the top-level DFUs to the second-level DFUs (for example, with a location of CHI).

When the SeasonError table is fully populated with mapped Season Error data, you can open the SKUProjStatic table to view the weighted statistical safety stock that has been mapped, via the DFUToSKUSeasonErr table, for a particular SKU (You must run the Store SKU Projections process to update the data in the SKUProjStatic table.

