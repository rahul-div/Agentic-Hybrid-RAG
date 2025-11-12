## 0.1278 Scenario 2

MasterPlanning.DeepTree.OverloadResWhileConsumingExcess = FALSE

Daily capacity for Bulk = 100 with production rate as 1000 and MinQty = 50000

Consider that parents FG1, FG2, FG3, FG4, and FG5 have a hard constraint with daily capacity of 100 quantity until 07/20 with production rate = 10

Parent Priority: FG1 = 1, FG2 = 2, FG3 = 3, FG4 = 4 and FG5 = 5

<!-- image -->

When the bulk is consumed and parent supplies are created, for a situation where there are multiple parents, the parent with the highest cumulative requirements is considered first.

After the requirements inside the ExcessLookAheadDur are finished and there is bulk remaining, the parent priorities defined in the SKUMatAllocParam table are considered for packing the remaining bulk.

In this use case, the parents FG1, FG2, FG3, FG4, and FG5 share the same subordinate as specified in the BOM.

For the item BOM, ExcessConsumDur is defined as 1 day and ExcessLookAheadDur is defined as 7 days for all the parents.

The orders are processed based on the need dates. The FG1 order with scheduled date on 13th July will be planned by independent demand planning therefore creating a quantity of 5000 on 13th July. The subordinate BOM for the quantity of 50000 which is scheduled on 12th July, is created from non-

Schedrcpt

BOM =10000

storable subordinate scheduled date which is on 12th July within the look ahead duration of the respective parent SKUs. FG1 has demand quantity of 5000 and FG2 has a demand quantity of 5000. As the need date of FG1 is earlier in time, the requirements of FG1 are processed first by forward loading from the BOM scheduled date. The plan order of 5000 for FG1 will be created with the scheduled date as 13th July.

Likewise, requirements for FG2, FG3, FG4 and F5 are processed and Planorder for these requirements are created on 07/13 of 5000 quantity.

SchedRcpts of 10000 quantity is on 07/20 which would get wasted as no requirement is placed on 07/20 which is reported as NonStorableWastageqty.

SKU

| Item   | Loc   | OHPost   |   StorableSw |
|--------|-------|----------|--------------|
| BOM    | X     | 7/1/2015 |            0 |
| FG1    | X     | 7/1/2015 |            1 |
| FG2    | X     | 7/1/2015 |            1 |
| FG3    | X     | 7/1/2015 |            1 |
| FG4    | X     | 7/1/2015 |            1 |
| FG5    | X     | 7/1/2015 |            1 |

