## 0.1141 Prorate the forecast

To calculate the accurate start date and duration for the mapped forecast, you must prorate it by setting SKUDemandParam:ProrateSw to Yes. The Enterprise Supply Planning system uses the SKUDemandParam:DmdToDate value to prorate the forecast by demand to date.

To prorate the forecast by demand to date, the system:

1. Subtracts the value in SKUDemandParam:DmdToDate from the forecasted demand.
2. Adds the result to the allocated forecast from the on hand post date (OHPost) through the end of the proration period.
3. Spreads this quantity based on the Allocation Weight (CalData:AllocWgt) defined for the Allocation Calendar of SKU (SKUDemandParam:AllocCal).

If SKUDemandParam:DmdToDate is larger than the forecasted demand, then the quantity added to the remaining forecast is negative. In this case, the allocated forecast beyond OHPost decreases instead of increases, but does not become negative.

You can review the prorated forecast for a SKU by viewing the Allocated Total Forecast (AllocToFcst) column in a SKUProjStatic Flexible Editor page after running the Store SKU Projection process or by using the Plan Analysis tool.

The SKU External Forecast before OHPost is also prorated. If there is no data for proration, it is prorated by time.

For example, if:

- l SKU External Fcst StartDate = 1/1/2003
- l Qty= 700
- l Dur = 7D
- l OHPost = 1/4/2003

The forecast after SKU:OHPost is 400 for 4D. If you create (Generate Forecast Orders process page) forecast orders for each day you have four forecast orders for four days for 100 each.

