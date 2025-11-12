## 0.1491 where,

Blue line - Plan Arrivals

Orange line - RecShips

Green line - RecShips creted for excess push quantity

The solver creates RecShips for the available demand in a similar way described in Example:1.

The excess remaining quantity of 37, which is a non-lot sized quantity, is pushed to the location with the lowest SKUDeploymentParam:LocPriority. Since WH1 has the least priority, the excess is pushed to the WH1 location.

Note : For locations with the same priority, the solver considers the destinations alphabetically.

