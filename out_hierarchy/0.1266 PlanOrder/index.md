## 0.1266 PlanOrder

| Item   | Loc   | StartDate        | SchedDate   | NeedDate   |   Qty |   SeqNum |
|--------|-------|------------------|-------------|------------|-------|----------|
| BOM    | X     | 7/2/2017         | 7/3/2017    | 7/3/2017   |  1500 |        1 |
| 1FG    | X     | 7/3/2017 4.48 AM | 7/6/2017    | 7/6/2017   |   200 |        2 |
| 1FG    | X     | 7/3/2017         | 7/4/2017    | 7/11/2017  |   200 |        6 |
| 1FG    | X     | 7/3/2017 4.48 AM | 7/4/2017    | 7/15/2017  |   200 |        7 |
| 2FG    | X     | 7/3/2017 9.36 AM | 7/4/2017    | 7/7/2017   |   200 |        3 |
| 2FG    | X     | 7/3/2017 7.12 PM | 7/4/2017    | 7/11/2017  |   200 |        5 |

| Item   | Loc   | StartDate        | SchedDate   | NeedDate   |   Qty |   SeqNum |
|--------|-------|------------------|-------------|------------|-------|----------|
| 2FG    | X     | 7/3/2017 9.36 AM | 7/4/2017    | 7/16/2017  |   200 |        8 |
| 3FG    | X     | 7/4/2017 4.48 AM | 7/5/2017    | 7/5/2017   |   200 |        1 |
| 3FG    | X     | 7/3/2017 2.24 PM | 7/4/2017    | 7/9/2017   |   200 |        4 |
| 3FG    | X     | 7/3/2017 2.24 PM | 7/4/2017    | 7/18/2017  |   200 |        9 |

From the ProductionMethod table, it is seen that the Min Qty for item BOM is 2000. The SKU:StorableSw defines if an item is an excess consumption item. The SKU:StorableSw is set to 0 only for the non-storable subordinate.

The pack resource capacity is 1000 units/day and the resource is shared by 1FG, 2FG and 3FG. During planning, the demand on 5D is considered and dependent demand is placed on 4D. The BOM is offset by its ExcessConsumDur and is loaded in 2D with SchedDate as 3D. The ProdRequirement are considered in the ascending order of NeedDate.

If the combination of Parent, NeedDate, and Quantity is denoted as (Parent, Day, Qty ), the remaining of 1800 units non-storable subordinate is packed into the parent in following sequence :

(1FG, 6D, 200) &gt; (2FG, 7D, 200) &gt; (3FG, 9D, 200) &gt; (2FG, 11D, 200) &gt; (1FG, 11D, 200) &gt; (2FG, 9D, 200) &gt; (3FG, 9D, 200).

The 1FG demand on 15D is not considered for excess consumption. In absence of demand, the demands (1FG, 11D, 200), (2FG, 16D, 200), (3FG, 18D, 200), and (2FG, 200) are overloaded on the resources. The remaining non-storable subordinate is consumed in absence of demand into the highest priority parent, which in this case is 2FG. The demands (1FG, 11D, 200), (2FG, 16D, 200), (3FG, 18D, 200) and (2FG, 200) are overloaded on the resource in absence of demand.

