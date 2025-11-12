## 2.1507 Access data using Demand and Supply Links

Depending on the column selected, the Demand and Supply Links feature allows you to select a supply order and view the demand the supply order satisfies and vice-versa. This data is available in the IndDmdLink and OrderLink tables that are populated by the Generate Supply and Demand Links process (see Generate supply and demand links). The Independent Demand Link table associates independent demand orders (forecast, customer orders, and safety stock orders) with all supply orders that satisfy some or all of their demand while the OrderLink table describes a true supply chain by linking each demand with the supply that fulfills it.

See the following table for a list of SKU projection columns that a planner can access through the Demand and Supply Links feature.

| Column Name   | Description                                   | Independent Demand Links   | Order Links   | Pegging   |
|---------------|-----------------------------------------------|----------------------------|---------------|-----------|
| MPDmdTotal    | Enterprise Supply PlanningDemand Total        | No                         | No            | Yes       |
| MPIndDmd      | Enterprise Supply Planning Independent Demand | Yes                        | Yes           | Yes       |
| CONeedUnit    | Customer Order Need Units                     | Yes                        | Yes           | Yes       |
| FONeedUnit    | Forecast Order Need Units                     | Yes                        | Yes           | Yes       |
| SSNeedUnit    | Safety Stock Need Units                       | Yes                        | Yes           | Yes       |
| TotSupply     | Total Supply                                  | Yes                        | Yes           | Yes       |
| Inventory     | Inventory                                     | Yes                        | Yes           | Yes       |
| SchedRcpts    | Scheduled Receipts                            | Yes                        | Yes           | Yes       |
| PlanOrders    | Plan Orders                                   | Yes                        | Yes           | Yes       |
| FirmPlanOrder | Firm Plan Orders                              | Yes                        | Yes           | Yes       |
| TotArriv      | Total Arrivals                                | Yes                        | Yes           | Yes       |
| PlanArriv     | Plan Arrivals                                 | Yes                        | Yes           | Yes       |
| FirmPlanArriv | Firm Plan Arrivals                            | Yes                        | Yes           | Yes       |
| TotIntransIn  | Total Intransits In                           | Yes                        | Yes           | Yes       |
| PlanPurch     | Plan Purchases                                | Yes                        | Yes           | Yes       |
| FirmPlanPurch | Firm Plan Purchases                           | Yes                        | Yes           | Yes       |
| PurchOrder    | Purchase Orders                               | Yes                        | Yes           | Yes       |
| SSInventory   | Safety Stock Inventory                        | Yes                        | Yes           | Yes       |
| DepDmd        | Dependent Demand                              | No                         | Yes           | Yes       |
| TotIntransOut | Total Intransit Out                           | No                         | Yes           | Yes       |

| Column       | Description Independent   | Demand Links   | Order Links   | Pegging   |
|--------------|---------------------------|----------------|---------------|-----------|
| TotShip      | Total Shipped Quantity    | No             | Yes           | Yes       |
| PlanShip     | Plan Shipments            | No             | Yes           | Yes       |
| FirmPlanShip | Firm Plan Shipments       | No             | Yes           | Yes       |

