## 2.263 Audit Log

This feature provides the information to determine the actions that are performed on a scenario. It displays the data associated with an action. Audit log data is used to monitor unauthorized activities and also helps to update or modify the changes.

Audit Log Screen lists the following details for each log:

- l Date Time : The date and time at which the scenario is modified by the user in their local time zone.
- l Scenario : The name and description of the modified scenario.
- l Data point : The data entity that is being modified. For example, Demand on date 1/1/2000 was increased for Item1 at Location1 for CustomerA then Data point displays 'Item1:Location1: CustomerA:1/1/2000'

| Activity               | Activity                           | Data point                                                                |
|------------------------|------------------------------------|---------------------------------------------------------------------------|
| Network Simulations    | Production Method                  | ProductionMethod@Item@Location                                            |
| Network Simulations    | Sourcing                           | Sourcing@Item@Source@Dest                                                 |
| Network Simulations    | Purchase Method                    | PurchMethod@Item@Location                                                 |
| Network Simulations    | Production Step Lead Time          | ProductionMethod@DBStepNum@Item@Locatio                                   |
| Network Simulations    | Production Step Priority/Prod Rate | ProductionMethod@DBStepNum@Resource@Item@Location                         |
| Network Simulations    | BOM                                | ProductionMethod@Subord@Item@Location                                     |
| Adjust Capacity        | Pivot Edit                         | Resource Hrcy Level Member@Location Hrcy Level Member@ Time Hrcy Member   |
| Modify Demand          | Pivot Edit                         | Product Hrcy Member@Loc Hrcy Member@Customer Hrcy Member@Time Hrcy Member |
| Modify Demand          | Sales Order Qty/Priority Change    | OrderId@Item@Location@Customer@DueDate                                    |
| Modify Demand          | Sales Order DueDate Change         | OrderId@Item@Location@Customer                                            |
| Modify Demand          | Sales Order DueDate Change         | OrderId@Item@Location@Customer@DueDate                                    |
| Modify Demand          | Forecast Qty/Priority Change       | Seqnum@Item@Location@Customer@DueDate                                     |
| Modify Demand          | Forecast DueDate Change            | Seqnum@Item@Location@Customer                                             |
| Rebalance Supply Plans | Stock Transfer                     | (Firm/Plan)@Item Hrcy Member@Dest Loc Hrcy Member@Time Hrcy Member        |
| Rebalance Supply Plans | Production                         | (Firm/Plan)@Item Hrcy Member@ Loc Hrcy Member@Time Hrcy Member            |
| Rebalance Supply Plans | Purchase                           | (Firm/Plan)@Item Hrcy Member@Loc Hrcy Member@Time Hrcy Member             |

| Activity                   | Activity            | Data point                                                                                                                     |
|----------------------------|---------------------|--------------------------------------------------------------------------------------------------------------------------------|
| Demand Exception           | Add On Hand         | Item@Location@Date                                                                                                             |
| Resolution                 | Add Purchase Order  | Item@Location@Supplier@Date                                                                                                    |
| Resolution                 | Add Capacity        | Resource@Location@Date                                                                                                         |
| Resolution                 | Expedite Purchase   | Item@Location@Supplier                                                                                                         |
| Resolution                 | Expedite Production | Item@Location@ProductionMethod                                                                                                 |
| Resolution                 | Expedite Intransit  | Item@Source@Destination@Transmode                                                                                              |
| Resolution                 | Reallocate Material | Multiple                                                                                                                       |
| Resolution                 | Reallocate Capacity | Multiple                                                                                                                       |
| Resolution                 | Demand Swap         | Multiple                                                                                                                       |
| Demand Unplans and Replans | Pivot Edit          | List of (Product Hrcy Member @Loc Hrcy Member@ Customer Hrcy Member @Time Hrcy Member) that were selected for Unplan or Replan |
| Demand Unplans and Replans | Details selection   | List of Demand IDs that are selected to be unplanned or replanned                                                              |

| Activity            | Activity                      | Data point                     |
|---------------------|-------------------------------|--------------------------------|
| Adjust Supply Plans | Qty change in Stock Transfer  | Item@Source@Dest@Date          |
| Adjust Supply Plans | Qty change in Production      | Item@Loc@ProductionMethod@Date |
| Adjust Supply Plans | Qty change in Purchase        | Item@Loc@Supplier@Date         |
| Adjust Supply Plans | Qty change in Inventory       | Item@Loc@Store@Date            |
| Adjust Supply Plans | Date change in Stock Transfer | Item@Source@Dest               |
| Adjust Supply Plans | Date change in Production     | Item@Loc@ProductionMethod      |
| Adjust Supply Plans | Date change in Purchase       | Item@Loc@Supplier              |
| Adjust Supply Plans | Date change in Inventory      | Item@Loc@Store                 |

- l Type : The action performed on the scenario such as Add, Edit or Delete.
- l Measure/Attribute : The attribute of the data point that was modified. For example, quantity, date, or measure.

| Activity        | Measure/Attribute   |
|-----------------|---------------------|
| Adjust Capacity | Qty                 |
| Modify Demand   | Qty                 |
| Modify Demand   | Date                |
| Modify Demand   | Priority            |

| Activity                    | Activity                                          | Measure/Attribute   |
|-----------------------------|---------------------------------------------------|---------------------|
| Network Simulations         | Network Simulations                               | Priority            |
|                             |                                                   | Yield               |
|                             |                                                   | Release Fence       |
|                             |                                                   | Lead Time           |
|                             |                                                   | Step Lead Time      |
|                             |                                                   | Prod Rate           |
|                             |                                                   | BOM Yield           |
|                             |                                                   | Draw Qty            |
| Rebalance Supply Plans      | Rebalance Supply Plans                            | Qty                 |
| Demand Exception Resolution | Add On Hand                                       | Qty                 |
| Demand Exception Resolution | Add PO                                            |                     |
| Demand Exception Resolution | Add Capacity                                      |                     |
| Demand Exception Resolution | Expedite Purchase                                 | Due Date            |
| Demand Exception Resolution | Expedite Production                               |                     |
| Demand Exception Resolution | Expedite Intransit                                |                     |
| Demand Exception Resolution | Reallocate Material                               | Not applicable      |
| Demand Exception Resolution | Capacity                                          |                     |
| Demand Exception Resolution | Demand Swap                                       |                     |
| Demand Unplans and Replans  | Demand Unplans and Replans                        | Not applicable      |
| Adjust Supply Plans         | Qty Change in Firm Supplies Tab                   | Qty                 |
| Adjust Supply Plans         | Date Change in Firm Supplies Tab or Expedite Plan | Date                |
| Adjust Supply Plans         | Lock Supply Plan                                  | Lock                |

- l New Value : This is the recent or updated value of the Network parameter.
- l Old Value : This was the last value of the Network parameter before it was updated or modified.
- l Editor : The planner who modified the scenario.
- l Category : Displays the category which depends on the type of attribute that is modified.

l Subcategory : The sub type of the category and measure.

| Activity                    | Activity                   | Category       |
|-----------------------------|----------------------------|----------------|
| Adjust Capacity             | Adjust Capacity            | Purchase       |
|                             |                            | Production     |
|                             |                            | Stock Transfer |
| Modify Demand               | Modify Demand              | Demand         |
| Network Simulations         | Network Simulations        | Purchase       |
|                             |                            | Production     |
|                             |                            | Stock Transfer |
| Rebalance Supply Plans      | Rebalance Supply Plans     | Purchase       |
|                             |                            | Production     |
|                             |                            | Stock Transfer |
| Demand Exception Resolution | Add On Hand                | Inventory      |
|                             | Add Purchase Order         | Purchase       |
|                             | Add Capacity               | Capacity       |
|                             | Expedite Purchase          | Purchase       |
|                             | Expedite Production        | Production     |
|                             | Expedite Intransit         | Stock Transfer |
|                             | Reallocate Material        | Swap           |
|                             | Capacity                   | Swap           |
|                             | Demand Swap                | Swap           |
| Demand Unplans and Replans  | Demand Unplans and Replans | Demand         |
| Adjust Supply Plans         | Adjust Supply Plans        | Purchase       |
|                             |                            | Production     |
|                             |                            | Stock Transfer |
|                             |                            | Inventory      |

| Activity               | Activity        | Subcategory               |
|------------------------|-----------------|---------------------------|
| Adjust Capacity        | Adjust Capacity | Capacity                  |
| Modify Demand          | Modify Demand   | Forecast                  |
|                        |                 | Customer Order            |
|                        |                 | Safety Stock              |
| Network Simulations    | Purchase        | Lead Time                 |
|                        |                 | Release Fence             |
|                        | Production      | Lead Time                 |
|                        |                 | Release Fence             |
|                        |                 | BOM Qty Per               |
|                        |                 | Resource Consumption Rate |
|                        |                 | Yield                     |
|                        | Stock Transfer  | Lead Time                 |
|                        |                 | Release Fence             |
|                        |                 | Resource Consumption Rate |
| Rebalance Supply Plans | Purchase        | Firm Purchase             |
|                        |                 | Purchase Plan             |
|                        | Production      | Firm Production           |
|                        |                 | Production Plan           |
|                        | Stock Transfer  | Firm Stock Transfer       |
|                        |                 | Stock Transfer Plan       |

| Activity                    | Activity            | Subcategory         |
|-----------------------------|---------------------|---------------------|
| Demand Exception Resolution | Add On Hand         | Inventory           |
| Demand Exception Resolution | Add Purchase Order  | Purchase Order      |
| Demand Exception Resolution | Add Capacity        | Capacity            |
| Demand Exception Resolution | Expedite Purchase   | Purchase Order      |
| Demand Exception Resolution | Expedite Production | Schedrcpts          |
| Demand Exception Resolution | Expedite Production | Firm Production     |
| Demand Exception Resolution | Expedite Intransit  | VLL                 |
| Demand Exception Resolution | Expedite Intransit  | Firm Stock Transfer |
| Demand Exception Resolution | Reallocate Material | Swap                |
| Demand Exception Resolution | Capacity            | Swap                |
| Demand Exception Resolution | Demand Swap         | Swap                |
| Demand Unplans and Replans  |                     | Customer Order      |
| Demand Unplans and Replans  |                     | Forecast            |
| Demand Unplans and Replans  |                     | Safety Stock        |
| Adjust Supply Plans         | Inventory           | Inventory           |
| Adjust Supply Plans         | Purchase            | Purchase Order      |
| Adjust Supply Plans         | Purchase            | Firm Purchase       |
| Adjust Supply Plans         | Purchase            | Purchase Plan       |
| Adjust Supply Plans         | Production          | SchedRcpts          |
| Adjust Supply Plans         | Production          | Firm Production     |
| Adjust Supply Plans         | Production          | Production Plan     |
| Adjust Supply Plans         | Stock Transfer      | VLL                 |
| Adjust Supply Plans         | Stock Transfer      | Firm Stock Transfer |
| Adjust Supply Plans         | Stock Transfer      | Stock Transfer Plan |

- l Page : Application user interface, where the change was made, or the event was triggered. For example, Instances of Flexible Editor and Work Benches, SCPO pages like scenario manager, process manager.

In the Audit log screen, you can filter the data on a column in the grid. You can sort the data based on multiple columns in this screen.

You can also configure by the number of records that can be displayed per page. You can export the data in this grid to an excel based on the data type on the UI. If the grid is filtered, only filtered data will be exported.

