## 2.397 Generate Recommended Shipments

When enabled, it populates records in the RecShip table, which is a replication of the PlanArriv table. It is one-to-one entries from PlanArriv to RecShip table for MAP and LPOpt solvers.

These columns in the RecShip table are populated by MAP/LPOpt solver: Item, Source, Dest, Type, SeqNum, NeedArrivDate (same as SchedArrivDate), SchedArrivDate, NeedShipDate (same as SchedShipDate), SchedShipDate, Qty, TransMode, PrimaryItem, DepartureDate, DeliveryDate, Sourcing, PrimaryItemQty

Note : For other columns, LPOpt and MAP solvers do not write any data. They are populated with default values.

