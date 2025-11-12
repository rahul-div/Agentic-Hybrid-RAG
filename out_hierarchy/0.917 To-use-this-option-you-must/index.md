## 0.917 To use this option, you must:

- l Run the Transfer History process to transfer demand history and historical forecast data from the DFU level to the SKU level (see Transfer History process page, SKUHist, and SKUHistFcst).
- l Populate SKUSafetyStockParam:MSELag and MSEPer columns. MSELag provides the Statistical Safety Stock process with the lag to be used while calculating the forecast error, and MSEPer provides the number of demand periods used in calculating MSE.

The system uses the following calculation to populate the MSE:MSE column:

<!-- image -->

- o i=1 means the total demand quantity as recorded for this SKU on a date that is one period earlier than SKUSafetyStockParam:DmdPostDate.
- o i=2 means the total demand quantity as recorded for this SKU on a date that is two periods earlier than DmdPostDate.
- o i=N means the total demand quantity as recorded for N periods earlier than DmdPostDate.
- l SKUHistFcst(i,j) = Historical forecast quantity for a time period with a start date that is i periods earlier than the demand post date, and which has a forecast date i + j periods before the demand post date.

For example, assume that both the historical forecast and history are in monthly buckets. Also, assume that the demand post date is 12/1/03 and you have selected a lag of 3 months for calculating the forecast error. In this case, j = 3 months. Some of the terms in the previous equation are:

- l The difference between the actuals in November and the forecast generated in August (because of the 3-month lag) for the month of November.
- l The difference between the actuals in October and the forecast generated in July for the month of October
- l Calculate centralized MSE (CalcMSERule = 4). If you specify this option, the Calculate Statistical Safety Stock process calculates MSE at a central location, for example, at the distribution center of a retail chain, instead of at individual stores. This option addresses the issue of the positioning of safety stock in a distribution network, so the appropriate service level is achieved with the minimal investment in inventory. In this case, the inventory management solution calculates the safety stock on the distribution center based on the forecast errors at the stores. This option is supported only for one level of a distribution network (in other words, one distribution center serving multiple retail outlets).

To use this option, ensure the following:

- l You have run the Transfer History process with the Transfer History and Transfer Historical Forecast options selected.
- l The demand post date (SKUSafetyStockParam:DmdPostDate) on all destination SKUs and the centrally located SKU are the same.
- l The durations for history (SKUHist:Dur) and historical forecast (SKUHistFcst:Dur) for all destination SKUs share the same calendar pattern.
- l The StartDates stored in SKUHist and SKUHistFcst are consistent across multiple destination SKUs.

Calculate aggregated MSE (CalcMSERule = 5). If you specify this option, the MSE of subordinate echelons are summed and multiplied by their corresponding demand correlation factor values (SKUSafetyStockParam:DmdCorrelationFactor). Demand correlation factor less than 1, equal to 1, and greater than 1 corresponds to negative correlation, no correlation, and positive correlation respectively.

