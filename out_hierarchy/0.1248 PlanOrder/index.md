## 0.1248 PlanOrder

| Item   | Loc   | StartDate           | SchedDate   | NeedDate   |   Qty |   Order Type | CovDurSchedDate   |
|--------|-------|---------------------|-------------|------------|-------|--------------|-------------------|
| BOM    | X     | 7/2/2015 2:24:00PM  | 7/3/2015    | 7/3/2015   |  2000 |            0 | 1/1/1970          |
| FG     | X     | 7/3/2015            | 7/4/2015    | 7/4/2015   |  1000 |            0 | 7/4/2015          |
| FG     | X     | 7/4/2015            | 7/5/2015    | 7/9/2015   |  1000 |            1 | 7/16/2015         |
| BOM    | X     | 7/14/2015 2:24:00PM | 7/15/2015   | 7/15/2015  |  2000 |            0 | 1/1/1970          |
| FG     | X     | 7/15/2015           | 7/16/2015   | 7/16/2015  |  1000 |            0 | 7/16/2015         |
| FG     | X     | 7/16/2015           | 7/17/2015   | 7/21/2015  |  1000 |            1 | 7/31/2015         |

MPS rule 1 and coverage duration of 7days is defined on FG. The look ahead duration on FG is defined as 7days. After independent demand planning and supply is scheduled on 7/4/2015, the requirement on 7/9/2015 which falls under the lookahead duration will be pulled and scheduled on 7/5/2015. Similarly, after independent demand planning on 7/16/2015 the requirement on 7/21/2015 which falls under the look ahead duration will be pulled and scheduled on 7/17/2015. For the first independent demand, the

CovDurSchedDate is populated as 7/4/2015. For independent demand on 7/16/2015, new CovDurSchedDate will be populated as 7/16/2015. For the excess production order on 7/5/2015 the CovDurSchedDate will be populated as 7/16/2015, which is the start of next coverage. For the last excess production order on 7/17/2015, the CovDurSchedDate as 7/31/2015 will be populated, which is the PlanEnd date.

