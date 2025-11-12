## 0.1355 Scenario 2

Creation of plan arrivals and recommended shipments when Source:RecShipPushOpt is set to 2 (Push to flagged destinations) and Dest:PushOpt is either 1 or 0.

When Source:RecShipPushOpt is set to 2 and Dest:PushOpt to 1 (for item A), the RecShip:SchedShipDate is calculated based on the AvailToShipDate of plan arrivals. When Dest:PushOpt is set to 0 (for item B), the RecShip:SchedShipDate remains the same as the SchedShipDate of plan arrivals (see the following PlanArrival and RecShip data for details).

5/4/2012

5/4/2012

7/4/2012

7/4/2012

RecShip

200

3/4/2012

3/4/2012

5/4/2012

5/4/2012

5/4/2012

5/4/2012

100

100

100

200

Sourcing

MajorShipQty - 1,

MinorShipQty - 1

ITEM

ITEM

Inventory

A

A

Inventory

B

B

A-500

SOURCE DEST

SOURCE DEST

AVAILTOSHIPDATE SCHEDSHIPDATE SCHEDARRIVDATE NEEDSHIPDATE | NEEDARRIVDATE |QTY

A-500

Plant

Plant

WH

WH

Plant

Plant

Plant

Plant

Replen type SSKUs

Replen type SSKUs

LT - 2D

LT - 2D

Warehouse

Warehouse

Replen type SSKUs

Replen type SSKUs

Demand SKU

Demand Units

Demand SKU

Demand Units

Dest:PushOpt

Priority

Dest:PushOpt

Priority

Time

Time

<!-- image -->

