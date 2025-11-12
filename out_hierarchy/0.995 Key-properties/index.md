## 0.995 Key properties:

- l MOVEIN\_SUPPLY\_DAYS : Planner can specify the number of days in the prop\_value to define the maximum number of days from where the supply can be pulled. This is configured in the SRE\_ NODE\_CONFIG\_PROPS table.
- l INCREMENTAL\_SAFETY\_STOCK\_POLICY : This is a property which is used for incremental planning. The values are as shownn below:
- o 1 : Make New: Whenever there is a dip in the SS, SPARQ will trigger Make New which creates new supply.
- o 2 : First Move in is triggered and if it does not satisfy then Make New will be triggered.
- o 3 : None: Neither Make New or Move In is triggered.

Existing Prerequisites for safety stock planning in SPARQ irrespective of Move In or Make New functionality:

Ssrule in SKUSafetyStockParam=11.

SAFETYSTOCKORDER\_SUPPORT = false.

Creation of SS Profiles

Consider the below example of SKUEffInventoryParam:

| ITEM   | LOC   | EFF        |   MINSSQTY |   MAXOHQTY MAXCOVDUR |   MAXOHQTY MAXCOVDUR |   SSCOVDUR |
|--------|-------|------------|------------|----------------------|----------------------|------------|
| FG     | DC    | 04-06-2018 |          0 |            999999999 |              5256000 |       5760 |

With the above input, when the demand is on 12th June, and the SS Covdur is 4320 (=4days), then SS profile will be created from demand date -1 for 4 days that is, till 11th June from 8th June.

|           | 4th June   | 5th June   | 6th June   | 7th June   | 8th June   | 9th June   | 10th June   | 11th June   | 12th June   | 13th June   | 14th June   | 15th June   | 16th June   |
|-----------|------------|------------|------------|------------|------------|------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|
| TotDemand |            |            |            |            |            |            |             |             | 100         |             |             |             |             |
| SS        |            |            |            |            | 100        | 100        | 100         | 100         |             |             |             |             |             |

When there are multiple demands:

<!-- image -->

| TotDemand   | 4th June   | 5th June   | 6th June   | 7th June   | 8th June   | 9th June   |   10th June |   11th June | 12th June 100   | 13th June   | 14th June 120   | 15th June   | 16th June   |
|-------------|------------|------------|------------|------------|------------|------------|-------------|-------------|-----------------|-------------|-----------------|-------------|-------------|
| SS1         |            |            |            |            | 100        | 100        |         100 |         100 |                 |             |                 |             |             |
| SS2         |            |            |            |            |            |            |         120 |         120 | 120             | 120         |                 |             |             |
| SSFinal     |            |            |            |            | 100        | 100        |         220 |         220 | 120             | 120         |                 |             |             |

SPARQ will internally calculate the individual SS for each demand and then the final will be aggregated as shown in the above example.

When there is a mix of SSCovDur (timebased) and MinSSQty (quantity based):

<!-- image -->

| ITEM        | LOC   | LOC   | EFF            | EFF            | EFF   | MINSSQTY MAXOHQTY   | MINSSQTY MAXOHQTY   | MINSSQTY MAXOHQTY   | MAXCOVDUR   | MAXCOVDUR   | MAXCOVDUR   | SSCOVDUR   | SSCOVDUR   | SSCOVDUR   |
|-------------|-------|-------|----------------|----------------|-------|---------------------|---------------------|---------------------|-------------|-------------|-------------|------------|------------|------------|
| FG          | DC    | DC    | 04-06-2018 120 | 04-06-2018 120 |       |                     |                     | 999999999           | 999999999   | 5256000     | 5256000     | 5760       | 5760       | 5760       |
|             | 4th   | 5th   | 5th            | 6th            | 7th   | 8th 9th             |                     | 10th                | 11th        | 12th        | 13th        | 14th       | 15th       | 16th       |
|             | June  | June  | June           | June           | June  | June                | June                | June                | June        | June        | June        | June       | June       | June       |
| Demand      |       |       |                |                |       |                     |                     |                     |             | 200         |             |            |            |            |
| SS (CovDur) |       |       |                |                |       | 200 200             | 200                 |                     | 200         |             |             |            |            |            |
| SS (MinSS)  | 120   | 120   | 120            | 120            | 120   | 120                 | 120                 | 120                 | 120         | 120         | 120         | 120        | 120        | 120        |
| SS final    | 120   | 120   | 120            | 120            | 120   | 200                 | 200                 | 200                 | 200         | 120         | 120         | 120        | 120        | 120        |

When both quantity-based and time-based safety stock are configured, the maximum of these will be considered for planning the safety stock for a particular bucket (SSfinal row in the above table).

