## 0.1352 Scenario 1

100

1

200

2

Creation of plan arrivals and recommended shipments when Source:RecShipPushOpt is set to 1 (Do not push) and Dest:PushOpt is either 1 or 0.

There is a one-to-one conversion of all plan arrivals (diagonal blue lines in the following figure) into recommended shipments (diagonal orange lines). In this case, the plan arrivals that are created respect the NoNewSupplyDate (NNSD) and Open ShipCal, Close ShipCal, Open ArrivCal and Close ArrivCal. When Source:RecShipPushOpt is set to 1 (Do not push), the plan arrivals are the same as the recommended shipments (see the following PlanArrival and RecShip data for details).

<!-- image -->

