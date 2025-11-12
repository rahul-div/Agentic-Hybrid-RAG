## 0.1525 Example: Calculate shortage quantities

This example illustrates how shortage is calculated for five periods extending from the On Hand Post date (SKU:OHPost) to the end of the Dynamic Deployment horizon. In the example, Safety Stock Duration Forward Cover (SKUSafetyStockParam:SSCov) for this SKU is set to 2 days. ShortageSSFactor is 0.4 percent. Dynamic Deployment Quantity (Item:DynDepQty) equals 10, and SKU projections TotShip and RecShip are both 0.

Dynamic Deployment calculates these values:

- l SKUProjStatic: AltConstrProjOH
- l Minimum safety stock: ShortageSSFactor × SS
- l Shortage: SKU projection AltConstrProjOH - minimum safety stock
- l Rounded shortage: shortage rounded up to units of the Dynamic Deployment Quantity (Item:DynDepQty).

|                     | Day 1   | Day 2   | Day 3   | Day 4   | Day 5   |
|---------------------|---------|---------|---------|---------|---------|
| SKU:OH              | N/A     | N/A     | N/A     | N/A     | N/A     |
| Demand              | 15      | 14      | 17      | 21      | 15      |
| AltConstrProjOH     | 10      | -4      | -21     | -42     | -57     |
| SKU projection SS   | 31      | 38      | 36      | 49      | 69      |
| Min Safety Stock    | 12.4    | 15.2    | 14.4    | 19.6    | 27.6    |
| Cumulative Shortage | -2.4    | -19.2   | -35.4   | -61.6   | -84.6   |
| Period Shortage     | -2.4    | -9.2    | -15.4   | -21.6   | -14.6   |
| Rounded Shortage    | -10     | -10     | -20     | -30     | -20     |

The following diagram is a graphical representation of the values in this example. For each period, Dynamic Deployment extracts the shortage quantity as it exists at the last minute of the period. Dynamic Deployment rounds shortage values up to units of the Dynamic Deployment Quantity (Item:DynDepQty).

Note : Shortage calculations in Dynamic Deployment are not cumulative if they are instantaneous values by period. The next days shortage (Day 2) is calculated based on the previous periods rounded shortage (-10) and not the period shortage (-2.4).

30

20

10

U

-10

-20

-30

-40

OHPost

1

Legend :

<!-- image -->

