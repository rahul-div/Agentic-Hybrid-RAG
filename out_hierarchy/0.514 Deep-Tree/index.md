## 0.514 Deep Tree

Supports calendar modeling. You can attach calendars to the following supply methods:

- l Production method: Define a production calendar (Cal:Type is 9) to specify the period when a SKU is produced using a specific production method. Enter the calendar name in the ProductionMethod:ProductionMethod column to associate this calendar with the production method (ProdcutionMethod:ProductionMethod).
- l Sourcing method: Define an arrival calendar (Cal:Type is 6) to specify the period when a location is open to receive a SKU. Enter the calendar name in the Sourcing:ArrivCal column to associate this calendar with a sourcing method (Sourcing:Sourcing). Define a shipping calendar to specify the period when a location is open to ship a SKU. Enter the calendar name in the Sourcing:ShipCal column to associate this calendar with a sourcing method (Sourcing:Sourcing).
- l Purchase method: Define an arrival calendar (Cal:Type is 6) to specify the period when a location is open to receive the supply associated with a specific purchase method. Enter the calendar name in the PurchMethod:PurchMethod column to associate this calendar with the purchase method (PurchMethod:PurchMethod).

