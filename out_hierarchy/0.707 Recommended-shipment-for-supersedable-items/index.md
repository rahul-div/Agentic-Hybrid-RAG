## 0.707 Recommended shipment for supersedable items

This feature enables push logic for alternate items which generates the recommended shipment when demand of the primary item is fulfilled by an alternate item.

Consider the following prerequisites:

- l Recommended shipment is created for alternate items, if supersession is modeled between primary and alternate items based on the PlanProxyInventory and push it based on RecShipPush option.
- l If supersession is defined between primary and alternate items, then substitute quantity in PlanArrival is populated based on the PlanProxyInventory for the alternate item.

For example, if the plan ship quantity is 100 at source and a quantity of 60 plan proxy inventory is created for an alternate item at source and 40 quantity of primary item inventory is consumed then plan arrival of 100 is created with SubstQty as 60.

- l If conversion from primary item to alternate item unit is not 1:1, Supersession:DrawQty can be used to specify the number of units of an alternate item that is consumed for every unit of supersedable demand on the primary item. The value of PrimaryItemQty on the PlanProxyInventory, RecSubInventory, RecShip and VehicleLoadLine table is equal to Qty / Supersession:DrawQty.
- l Primary item and primary item qty is populated in RecShip when RecShip is created with an alternate item with specific quantity then it will provide a visibility for which primary item and how much primary item quantity is being satisfied with the RecShip.

For example, if the draw quantity is defined as 2 in supersession then RecShip will be generated as 200 however primary item need quantity is 100 only so Qty is populated as 200 and primary item Qty is populated as 100 in the RecShip table.

- l Group lot size to be respected by creating old item and new item recships respecting new item (Sourcing) lot size by assigning same HeaderSeqNum.

For example, sourcing lot size from PLANT to DC of FG1 is defined as 100. There is a demand of 100 at FG1@DC so PlanShip demand of 100 is created at PLANT and inventory available for FG2, FG3 and FG4 is 10, 20 and 30 quantity respectively. So four Recommended Shipments are created from PLANT to DC for FG2, FG3 and FG4 with 10, 20 and 30 quantity each and FG1 with 40 quantity, as fresh supply is created at PLANT with same HeaderSeqNum which groups the RecShip to respect the lot size of the new item FG1 which is 100.

- l Excess supply of old item which is not used after planning is sent through RecShip by respecting the old item lot size only.
- l Calculation of SchedShipDate, DepartureDate, DeliveryDate and SchedArrivDate is based on the sourcing parameters of the new item even though RecShip is created for Alternate item.
- l For excess push, all the sourcing parameters are considered from old item sourcing.

- l Plan analysis TVQ calculation, PROXYDEMAND, PROXYSUPPLY, PLANSHIP, RECSHIP, ALTSUPSDCONSTRPOH, ALTCONSTRPOH, PROXYRECSHIP, SUPSDPROJOH and SUPSDPROJAVAIL TVQs should be examined while analyzing the output from this feature.
- l If a supersedable demand is met by an alternate item supply, which is a local demand then RecSubInventory is created or else SupsdRecShip is created. Local demands includes Forecast, CustOrder, Dependent Demands, and Proxy Demands.
- l When an alternate supply is allocated for supersedable safety stock, and later if a portion of the supply is released due to reduction in safety stock then it is considered as new item supply and will be available for supersedable as well as non-supersedable demands.

