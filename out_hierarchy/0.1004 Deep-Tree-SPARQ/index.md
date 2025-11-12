## 0.1004 Deep Tree, SPARQ

Supports modeling minimum, incremental, and maximum lot-sizes on the supply methods. Use the following fields to model maximum lot-sizes:

- l ProductionMethod:MaxQty
- l PurchMethod:MaxOrderQty
- l Sourcing:MaxShipQty

Does not support modeling lot-sizes at the SKU level.

MAP, LPOpt, SPARQ

Do not support modeling maximum lot-sizes.

If SKUPlanningParam:SKULotsizeEnableSw is 1 , the Generate Master Plan (MAP) and Generate Master Plan (LpOpt) processes consider the SKU level lot-sizes defined in SKUPlanningParam over the lot-sizes defined for the supply methods.

If SKUPlanningParam:SKULotsizeEnableSw is 0 , the Generate Master Plan (MAP) and Generate Master Plan (LpOpt) processes consider the lot-sizes defined for the supply methods over the lot-sizes defined in SKUPlanningParam.

