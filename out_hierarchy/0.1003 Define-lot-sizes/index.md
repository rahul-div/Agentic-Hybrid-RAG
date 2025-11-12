## 0.1003 Define lot-sizes

Certain operations in the supply chain are constrained by the material size. Modeling such operations, considering the material size restrictions, is termed lot-sizing. For example:

- l In the semiconductor industry, the fabrication operation is modeled in large minimum lots and multiple lots.
- l Paint manufacturing is typically in large batches which are then packed into smaller cans.
- l Transportation operations between different locations are in multiple lots or pallets.
- l Certain packing lines in the consumer goods industry operate in specific multiple sizes.

In ESP, lot-sizes are defined either at the SKU level or for the supply method of a SKU.

- l To define a lot-size at the SKU level, enter a minimum lot-size in SKUPlanningParam:MinMPSQty and an incremental lot-size in SKUPlanningParam:IncMPSQty.
- l To define a lot-size for a production method, enter a minimum lot-size in ProductionMethod:MinQty and an incremental lot-size in ProductionMethod:IncQty.
- l To define a lot-size for a purchase method, enter a minimum lot-size in PurchMethod:MinOrderQty and an incremental lot-size in PurchMethod:IncOrderQty.
- l To define a lot-size for a sourcing method, enter a minimum lot-size in Sourcing:MajorShipQty and an incremental lot-size in Sourcing:MinorShipQty.

