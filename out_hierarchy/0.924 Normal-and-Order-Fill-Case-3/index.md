## 0.924 Normal and Order Fill (Case 3)

In Case 3, the system transforms the customer service target (which is expressed in terms of the order fill rate) to an equivalent unit fill rate. This transformation is performed using the following approximation

<!-- image -->

where the Order Factor is the average number of lines on an order

(SKUSafetyStockParam:AvgNumLines).

When the Order Fill customer service target has been converted to the equivalent Unit Fill rate, the system then uses the same calculation described in Normal and Unit Fill (Case 2) to calculate the amount of safety stock necessary to achieve the calculated target Unit Fill rate.

Poisson and Order Fill (Case 4)

(SKUSafetyStockParam:AvgNumLines x SKU lead time x NumReplenYr)

StatSS:Qty = u(a +z x SQRT(al)

AvgDmd: Qty for that time bucket u for a given time bucket = SkUSafetyStockParam:Avg NumLines

a =

Number of minutes in a year

In Case 4, the Safety Factor (z) ID derived from the following table is based on the Order Fill rate value defined in SKUSafetyStockParam:StatSSCSL. Intermediate values are derived by linear interpolation.

| SKUSafetyStockParam:StatSSCSL   |   Safety Factor (z) |
|---------------------------------|---------------------|
| <= 0.5                          |                 0   |
| 0.75                            |                 0.7 |
| 0.80                            |                 0.8 |
| 0.85                            |                 1   |
| 0.90                            |                 1.3 |
| 0.95                            |                 1.7 |
| 0.98                            |                 2.1 |
| 0.99                            |                 2.3 |
| 0.999                           |                 3.1 |

When the Safety Factor is derived using this table, the statistical safety stock required is calculated as follows:

