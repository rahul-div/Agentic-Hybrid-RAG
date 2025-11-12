## 0.1224 CustOrder

| Item   | Loc   | ShipDate   |   Qty |
|--------|-------|------------|-------|
| FG1    | X     | 7/3/2015   |   100 |
| FG2    | X     | 7/4/2015   |   200 |
| FG2    | X     | 7/7/2015   |   200 |
| FG1    | X     | 7/8/2015   |   100 |
| FG2    | X     | 7/10/2015  |   150 |
| FG1    | X     | 7/13/2015  |   100 |

<!-- image -->

For the item BOM, ExcessConsumDur is defined as 4 days and ExcessLookAheadDur is defined as 13 days and 7 days respectively for FG1 and FG2. From the bulk SchedDate, all requirements falling inside the ExcessLookAheadDur are considered and the total volume for FG2 is higher and therefore, FG2 will be scheduled first followed by FG1.

The orders are processed based on need dates. The 1FG order with scheduled date on 3rd July will be planned by independent demand planning therefore creating a quantity of 100 on 3rd July. The

7150

subordinate BOM for the quantity of 1000 which is scheduled on 2nd July, is created from non-storable subordinate scheduled date which is on 2nd July within the look ahead duration of respective parent SKUs. 1FG has cumulative volume of 200 and 2FG has cumulative volume of 400. As the volume of 2FG is high, the requirements of 2FG are processed first by forward loading from the BOM scheduled date and an aggregated plan order of 400 for 2FG will be created with the scheduled date as 6th July.

For the remaining bulk, 1FG requirements inside the look ahead duration will be processed and the plan order of 200 will be loaded in the forward direction starting from 6th July as both parents use the same resource and will be scheduled on 8th July.

For the remaining bulk quantity of 300, there is only one requirement left which is of 2FG for 150 outside the look ahead duration. This requirement will be processed and loaded starting from 8th July and scheduled on 9th July 12.00PM. There are no further requirements until the plan end and the remaining bulk of 150 will be consumed by the parent that has the highest parent priority defined; in this case 1FG will be loaded starting from 9th July 12.00PM and scheduled on 11th July.

