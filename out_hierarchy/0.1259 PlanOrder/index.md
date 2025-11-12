## 0.1259 PlanOrder

| Item   | Loc   | StartDate        |   Qty | Scheddate   | NeedDate   |   OrderType |   SeqNum |
|--------|-------|------------------|-------|-------------|------------|-------------|----------|
| BOM    | X     | 7/2/2017         |  1500 | 7/3/2017    | 7/3/2017   |           0 |        1 |
| 1FG    | X     | 7/4/2017 12.00PM |   200 | 7/5/2017    | 7/5/2017   |           0 |        1 |
| 1FG    | X     | 7/3/2017 12.00PM |   200 | 7/4/2017    | 7/8/2017   |           1 |        2 |

| Item   | Loc   | StartDate        |   Qty | Scheddate   | NeedDate   |   OrderType |   SeqNum |
|--------|-------|------------------|-------|-------------|------------|-------------|----------|
| 1FG    | X     | 7/3/2017         |   200 | 7/4/2017    | 7/11/2017  |           1 |        3 |
| 1FG    | X     | 7/3/2017 12.00PM |   200 | 7/4/2017    | 7/14/2017  |           1 |        4 |
| 2FG    | X     | 7/3/2017 6.00PM  |   200 | 7/4/2017    | 7/7/2017   |           1 |        1 |
| 2FG    | X     | 7/3/2017 12.00PM |   200 | 7/4/2017    | 7/10/2017  |           1 |        2 |
| 2FG    | X     | 7/3/2017 6.00AM  |   200 | 7/4/2017    | 7/13/2017  |           1 |        3 |

From the ProductionMethod table, the Min Qty for item BOM is 1500. The SKU:StorableSw defines if an item is an excess consumption item. The SKU:StorableSw is set to 0 only for the non-storable subordinate.

From the SKUMatAllocParam:ExcessConsumDur and SKUMatAllocParam:ExcessLookAheadDur columns it can be determined in how much time the bulk is to be consumed and the duration within which requirements are to be pulled ahead and prebuilt.

The pack resources are separate for the parents. The demand for 1FG on 5D is planned first that results in generation of non-Storable subordinate of 1500 units on 3D. The remaining excess non-storable subordinate of 1200 units is considered for packout in the increasing order of need date.

If the combination of Parent, NeedDate, and Quantity is denoted as (Parent, Day, Qty), the excess subordinate is consumed based on need date in the following sequence:

(2FG, 7D, 200) &gt; (1FG, 8D, 200) &gt; (2FG, 10D, 200) &gt; (2FG, 13D, 200) &gt; (1FG, 11D, 200) &gt; (1FG, 14D, 200) &gt; (1FG, 200).

When the resource on 1FG is completely utilized, the remaining non-storable subordinate is,

1. First consumed into 2FG until the ProdRequirements on 2FG are fulfilled.
2. The remaining bulk is consumed into 1FG.
3. Once all the ProdRequirements on parents are completed, the remaining bulk is consumed into the parent with highest priority.

