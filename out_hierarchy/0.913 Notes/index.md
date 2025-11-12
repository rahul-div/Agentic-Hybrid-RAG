## 0.913 Notes :

- l The mean demand per unit time is used to estimate the average replenishment quantity (which is needed to calculate the safety stock if you select either Order Fill or Unit Fill as the customer service metric; see Types of customer service metric). Therefore, instead of writing the mean demand per unit time into the AvgDmd table, the system writes the estimated average replenishment quantities into the AvgDmd table. The system performs this logic by multiplying the mean demand per unit time that was calculated above for each bucket by the average time between replenishments (estimated as the number of minutes in a year divided by SKUSafetyStockParam:NumReplenYr in number of minutes). The start date of each bucket is populated in AvgDmd:Eff.
- l The process may also calculate AvgDmd = 0, if either TotDmd or TotFcst do not have any values.
7. If time-phased average demand was not calculated as described in Steps 4 through 6, performs one of the following:
- l If SKUSafetyStockParam:AvgDmdCal is populated, but its value does not correspond to a valid Type 3 calendar, the system generates an error message.
- l If SKUSafetyStockParam:AvgDmdCal is not populated, the system does not calculate timephased average demand. Instead, the system calculates a single value that is applicable to the entire planning horizon. Go to Step 8.
8. Performs the following steps to calculate time-invariant average demand:
- a. Sums up history for the SKU as follows: Looks backward (AvgDmdLookBwdDur) from the on hand post date (OHPost) and maps the history for the SKU from the SKUHist table (populated by the Transfer History process with the Transfer History option selected).
- b. To the resulting sum, adds total demand (TotDmd) in the duration defined by (OHPost, OHPost + AvgDmdLookFwdDur).
- c. Divides the resulting sum by the number of minutes in AvgDmdLookBwdDur + AvgDmdLookFwdDur to arrive at the mean demand per unit time.
- d. Multiplies the mean demand per unit time by the number of minutes in a year divided by SKUSafetyStockParam:NumReplenYr.
- e. Populates the resulting average demand in AvgDmd:Qty.

Repeats steps 3-8 for the next SKU in the data search.

