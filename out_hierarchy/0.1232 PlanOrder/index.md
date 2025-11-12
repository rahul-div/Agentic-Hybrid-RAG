## 0.1232 PlanOrder

| Item   | Loc   | StartDate   |   Qty | ProdMethod   | SchedDate   | NeedDate   |   OrderType |
|--------|-------|-------------|-------|--------------|-------------|------------|-------------|
| BOM    | X     | 10/2/2015   |  4000 | A1           | 10/3/2015   | 10/3/2015  |           0 |
| FG     | X     | 10/3/2015   |  1000 | B1           | 10/4/2015   | 10/7/2015  |           0 |
| FG     | X     | 107/4/2015  |  1000 | B1           | 10/5/2015   | 10/8/2015  |           1 |
| FG     | X     | 10/5/2015   |  1000 | B1           | 10/6/2015   | 10/13/2015 |           1 |
| FG     | X     | 10/3/2015   |  1000 | B1           | 10/4/2015   | 10/20/2015 |           1 |

The capacity for each day is 1000 units. The total cumulative requirements are 4000. ExcessConsumDur is defined as 3 days. The capacity within ExcessConsumDur is insufficient to consume the entire nonstorable subordinate quantity. After the available capacity inside ExcessConsumDur is utilized, the resource is overloaded based on the highest priority production method. The subordinate bulk is consumed into the parent SKU. An exception is generated. When consuming the non-storable SKU into the parent SKU, the resource is always overloaded if the entire capacity inside the consumption duration is utilized even if the resource is hard constrained. Therefore, we can see from the PlanOrder table that the 10/3/2015 bucket is overloaded.

Within the look ahead duration of 7 days starting from the bulk BOM scheduled date there is only one requirement of FG for which there will be one excess production order scheduled on 10/5/2015. Later for the remaining excess bulk, the requirements outside the look ahead duration will be considered for processing.

After the capacity inside the excess consumption duration, which is 3 days starting from 10/3/2015, is utilized, the requirement that is on 10/20/2015 will be overloading the Resources starting from the bulk scheduled date.

