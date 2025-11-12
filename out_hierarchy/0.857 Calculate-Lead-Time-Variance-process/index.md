## 0.857 Calculate Lead Time Variance process

The Calculate Lead Time Variance process enables you to calculate the Transportation Lead Time parameters based on the available shipment data. The Transportation Lead Time parameter is stored in the TransLeadTimeParam table.

The process groups the orders based on the order ID to calculate the lead time and lead time variance. For example, the HistTransPlan table contains the following planned orders to be fulfilled based on the actuals.

|   OrderID | SchedShipDate   |   SchedQty |
|-----------|-----------------|------------|
|         1 | 01 Jan 2018     |        200 |
|         2 | 04 Jan 2018     |        200 |
|         2 | 08 Jan 2018     |        400 |

The actuals (HistTransActual) for the planned orders are grouped as follows:

|   OrderID | ActualArrivDate   |   ActualQty |
|-----------|-------------------|-------------|
|         1 | 02 Jan 2018       |         100 |
|         2 | 05 Jan 2018       |         100 |
|         2 | 10 Jan 2018       |         200 |

The penalty is calculated as Network:LeadTime * Penalty.

The Global Order Partial Fulfillment Penalty Factor on the planned actual orders is applicable only if Sourcing is not modeled. If the penalty on a planned order is modeled in Sourcing, then that penalty is considered for calculation.

Based on this, if the Network:LeadTime is set to 10 days, Global Order Partial Fulfillment Penalty Factor is set to 0.5, then the penalty for an actual unfulfilled planned order is 5 days. In line with this, the orders based on the actuals are fulfilled as follows:

For Order 1:

|   OrderID | SchedShipDate                        | SchedQty                             | ActualArrivDate                      |   ActualQty |   LeadTime | Weighted Average Lead Time   |
|-----------|--------------------------------------|--------------------------------------|--------------------------------------|-------------|------------|------------------------------|
|         1 | 01 Jan 2018                          | 200                                  | 02 Jan 2018                          |         100 |          1 | (100*1+100*5)/               |
|         1 | Penalty for not fulfilling the order | Penalty for not fulfilling the order | Penalty for not fulfilling the order |         100 |          5 | (100+100) = 3 days           |

