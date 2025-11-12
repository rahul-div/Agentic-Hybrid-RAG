## 0.921 Approximate replenishment quantity

If you want the system to calculate the average replenishment quantity, you must run the Calculate Statistical Safety Stock process with the Average Demand option selected. Fulfillment uses mean demand per unit time in order to approximate replenishment quantity. The mean demand over an average replenishment period can be used to approximate the replenishment quantity.

If you want the system to approximate a time-variant replenishment quantity profile (for example, if the SKU has seasonal demand), you must define a SKUSafetyStockParam:AvgDmdCal that specifies the periodicity at which time-phased replenishment quantities are calculated. Therefore, the time-variant replenishment quantity for any time bucket (as specified in AvgDmdCal) is given by:

Mean demand per unit time for that time bucket * Number of minutes in a year

Num ReplenYr

Mean demand per unit time

Number of minutes in a year

NumReplenYr

On the other hand, if you want the system to calculate a time-invariant replenishment quantity profile, you do not specify a calendar in AvgDmdCal. In this case, the replenishment quantity is given by:

The average replenishment quantity is stored by the system in the AvgDmd:Qty column. If you want to use externally calculated replenishment quantities as input to the system:

- l Populate the calculated values into the AvgDmd table.
- l Specify an approximate number of replenishments in a year for the SKU in the SKUSafetyStockParam:NumReplenYr column. Alternatively, you can import replenishments.

