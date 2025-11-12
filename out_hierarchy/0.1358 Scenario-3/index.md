## 0.1358 Scenario 3

Creation of plan arrivals and recommended shipments when Source:RecShipPushOpt is set to 3 (Push to all destinations) and Dest:PushOpt is either 1 or 0.

When Source:RecShipPushOpt is set to 3 and Dest:PushOpt to 1 (for item A) and 0 (for item B), the RecShip:SchedShipDate is calculated based on the AvailToShipDate of plan arrivals (see the following PlanArrival and RecShip data for details).

<!-- image -->

WH

WH

AVAILTOSHIPDATE SCHEDSHIPDATE SCHEDARRIVDATE NEEDSHIPDATE NEEDARRIVDATE QTY

B-500

8-500

1/4/2012

1/4/2012

1/4/2012

1/4/2012

1/4/2012

3/4/2012

5/4/2012|

5/4/2012

B

5/4/2012

3/4/2012

7/4/2012

7/4/2012

3/4/2012

3/4/2012

5/4/2012

5/4/2012

5/4/2012

5/4/2012

100

100

ITEM

ITEM

A

SOURCE DEST

SOURCE DEST

Plant

WH

Plant

WH

Plant

WH

Plant

WH

