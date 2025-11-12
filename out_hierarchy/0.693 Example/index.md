## 0.693 Example:

<!-- image -->

|                   |                 | 01- Apr   | 02- Apr   | 03- Apr   | 04- Apr   | 05- Apr   | 06- Apr   | 07- Apr   | 08- Apr   | 09- Apr   | 10- Apr   | 11- Apr   | 12- Apr   | 13- Apr   |
|-------------------|-----------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
| RecShipPushOpt: 3 | FG@PL1          |           |           |           |           |           |           |           |           |           |           |           |           |           |
| SLD:14D           | PlanShip        |           |           |           |           |           |           |           |           |           |           |           |           |           |
| SLD:14D           | PlanOrder       |           |           |           |           |           |           |           |           |           |           |           |           |           |
| SLD:14D           | RecShip         |           |           |           |           |           |           |           |           |           |           |           |           |           |
| RecShipPushOpt: 3 | FG@WH2          |           |           |           |           |           |           |           |           |           |           |           |           |           |
| RecShipPushOpt: 3 | Inventory       | 300       |           |           |           |           |           |           | 300       | 100       |           |           |           |           |
| RecShipPushOpt: 3 | FG@WH1          |           |           |           |           |           |           |           |           |           |           |           |           |           |
| MSL:7D            | SSOrder         | 300       | 300       | 300       | 300       | 300       | 300       | 300       | 300       | 300       | 300       | 300       | 300       |           |
| MSL:7D            | Inventory       | 200       |           |           |           |           |           |           |           |           | 300       |           |           |           |
| SLD:14D           | ProxyPlanArri v | 100       |           |           |           | 100       |           |           | 300       | 100       |           |           |           |           |
| SLD:14D           | PlanShip        |           |           | 100       |           | 100       |           |           |           | 100       |           |           |           |           |
| SLD:14D           | RecShip         |           |           | 100       |           | 100       |           |           |           |           | 100       |           |           | 200       |
| SLD:14D           | RecArriv        |           |           |           |           |           |           |           |           |           |           |           |           |           |
| SLD:14D           | PlanArriv       |           |           |           |           |           |           |           |           |           |           |           |           |           |
| SLD:14D           | UnuseOH         |           |           |           |           |           |           |           | 300       |           |           |           |           |           |
| SLD:14D           | FG@DC1          |           |           |           |           |           |           |           |           |           |           |           |           |           |
| MSL:7D            | RecArriv        |           |           | 100       |           | 100       |           |           |           |           | 100       |           |           | 200       |
| SLD:14D           | PlanArriv       |           |           | 100       |           | 100       |           |           |           | 100       |           |           |           |           |
| SLD:14D           | FcstOrder       |           |           | 100       |           | 100       |           |           |           | 100       |           |           |           |           |

In the above example, there are three levels that is, for a given FG, supply flows from Plant (PL1) to WareHouse (WH1) to Distribution Centre (DC1).

WH1 and WH2 are cross transfer locations and are defined in DynDepSrc table for FG

The Network lead time is 0 day from PL1 to WH1, WH1 to DC1 and WH2 to WH1. InvTransferSw is set to true between FG@WH1 and FG@WH2.

The MinShelfLifeDur for FG1 is 7 days and ShelfLifeDur is 14 days at all locations. Inventory of quantity 300, 300 and 100 is available on 1st April, 8th April and 9th April respectively for FG@WH2 with the expiry dates as 15th April, 22nd April and 23rd respectively. Inventory of quantity 200 and 300 for FG@WH1 is available on 1st April and 10th April with the expiry dates as 15th April and 24th April respectively.

There are forecast orders of quantity 100, 100, 100 on 3rd April, 5th April and 9th respectively. There are Safety Stock orders of quantity 300 on each day starting from 1st April to 12th April for FG@WH1. In this example, the demand priority rule is NeedDate ascending and then Demand type ascending.

While processing the first demand that 300 SafetyStockOrder of FG@WH1 on 1st April, DeepTree first consumes its own inventory of quantity 200 available on 1st April and then it places demand at FG@WH2. ProxyPlanArriv of quantity 100 is created for the remaining quantity of 100 for SafetyStockOrder. This SafetyStock quantity is released on 2nd April and consumed by the SafetyStockOrder. Similarly, SafetyStock is released on 3rd April. On 3rd April, there is a forecast order of quantity 100 for FG1@DC1 and it places distribution demand for FG@WH1 it consumes 100 quantity of released SafetyStock. The remaining 200 quantity of released SafetyStock is consumed by the SafetyStockOrder of 300 at FG@WH1. For the remaining 100 quantity of SafetyStockOrder FG@WH1, it places demand at FG@WH2, and it places ProxyPlanArriv of quantity 100 and this continues till 12th April and below are the ProxyPlanArrivals and PlanArrivals created for the demands.

