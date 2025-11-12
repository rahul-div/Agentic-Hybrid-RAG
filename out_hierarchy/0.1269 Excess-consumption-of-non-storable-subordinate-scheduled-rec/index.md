## 0.1269 Excess consumption of non-storable subordinate scheduled receipts

The SchedRcpts defined for a non-storable subordinate are considered for excess consumption and are consumed into its parents within ExcessConsumDur. The production requirements of parents are based on the defined SKUMatAllocParam:ExcessConsumRule, and the excess SchedRcpt is consumed within ExcessConsumDur.

The duration in which SchedRcpts are consumed is calculated as the sum of SchedRcpts:SchedDate and SKUMatAllocParam:ExcessConsumDur.

When ActionAllowedSw=0, the SchedRcpts are considered at the SchedDate and parent is packed out from SchedDate. When ActionAllowedSw=1, the SchedRcpts are considered at the RevisedDate and parent is packed out from RevisedDate.

Note : The current release supports only the SchedRcpts on non-storable SKUs. If SchedRcpts exist either on parent SKU or on both parent and non-Storable SKUs, excess consumption does not hold good and the inventory is carried over.

BOM

FG

5-Jul

BOM = 50000

