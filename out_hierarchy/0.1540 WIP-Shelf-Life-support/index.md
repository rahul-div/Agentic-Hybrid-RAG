## 0.1540 WIP Shelf-Life support

There are many products that have lumpy demand and are manufactured in excess till the demand occurs. For such products, there is a possibility that even though the Shelf Life of the equipment or subassemblies is high, that is greater than 2 to 3 years there can be obsolete stock available.

This functionality is to enable SPARQ solver to support MinShelfLifeDur for a product while considering expiry date of WIP, WIP include all the components (RM, INT, and FG).

Perform the following steps to configure MinShelfLifeDur with ExpDate:

- l Model the ExpDate in all Supply tables that is, Inventory, SchedRcpts, VehicleLoadLine and PurchOrder.
- l Model the MinShelfLifeDur (MSL) either in CustOrder for order specific MSL or in SKUDmdGroupParam for customer specific MSL or in SKUPerishableParam for SKU specific MSL.
- l SKUDmdGroupParam.MinShelfLifeDur overrides the SKUPerishableParam.MinShelfLifeDur for the Forecast.
- l CustOrder.MinShelfLifeDur overrides the SKUDmdGroupParam.MinShelfLifeDur which overrides the SKUPerishableParam.MinShelfLifeDur for Customer Orders.

