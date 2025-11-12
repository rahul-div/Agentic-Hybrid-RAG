## 0.1220 PlanOrder

| Item   | Loc   | StartDate   |   Qty | Scheddate   | NeedDate   |   OrderType |
|--------|-------|-------------|-------|-------------|------------|-------------|
| BOM    | X     | 7/2/2015    |  2000 | 7/3/2015    | 7/3/2015   |           0 |
| FG     | X     | 7/3/2015    |  1000 | 7/4/2015    | 7/4/2015   |           0 |
| FG     | X     | 7/4/2015    |  1000 | 7/5/2015    | 7/9/2015   |           1 |

From the ProductionMethod table, it is seen that the Min Qty for item BOM is 2000. The SKU:StorableSw defines if an item is an excess consumption item. The SKU:StorableSw is set to 0 only for the non-storable subordinate.

From the SKUMatAllocParam:ExcessConsumDur and SKUMatAllocParam:ExcessLookAheadDur columns it can be determined in how much time the bulk is to be consumed and the duration within which requirements are to be pulled ahead and prebuilt.

The Calculate Requirement process which is a mandatory preprocess for the excess consumption process, populates the ProdRequirement table. When the Calculate Master Plan process is run, during independent demand planning the demand with ShipDate as 7/4/2015 is considered based on the NeedDate priority. Bulk production is scheduled on 7/3/2015. The ExcessConsumDur for the BOM is 2 days the bulk becomes unusable after 7/5/2015. The remaining excess bulk is consumed by forward loading the plan order, before 7/5/2015. ExcessLookAheadDur for FG is 7days; the ProdRequirement on 7/9/2015 is within the ExcessLookAheadDur and is pulled ahead and scheduled on 7/5/2015.

The PlanOrder:OrderType value of 1 indicates that it is an excess production order.

