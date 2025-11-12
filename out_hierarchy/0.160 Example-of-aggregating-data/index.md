## 0.160 Example of aggregating data

To aggregate data appropriately, you should only include the columns that you want to focus on in the Flexible Editor page. For example, data aggregation has no affect on the following data because each row has a unique entry in at least one non-quantity column.

|   Item | Loc   | SchedDate   | NeedDate   |   Qty |
|--------|-------|-------------|------------|-------|
|      1 | A     | 10/15/2003  | 9/15/2003  |    10 |
|      1 | A     | 9/15/2003   | 9/15/2003  |    10 |
|      2 | A     | 4/15/2003   | 4/15/2003  |    20 |
|      2 | A     | 4/15/2003   | 4/18/2003  |    20 |
|      1 | B     | 9/20/2003   | 9/21/2003  |    10 |
|      1 | B     | 8/01/2003   | 8/01/2003  |    10 |
|      2 | B     | 4/15/2003   | 4/17/2003  |    10 |
|      2 | B     | 4/15/2003   | 4/17/2003  |    10 |

However, if you eliminate the NeedDate column from this page and turn data aggregation on, the data is aggregated as indicated in bold below:

|   Item | Loc   | SchedDate   |   NeedDate |
|--------|-------|-------------|------------|
|      1 | A     | 10/15/2003  |         10 |
|      1 | A     | 9/15/2003   |         10 |
|      2 | A     | 4/15/2003   |         40 |
|      1 | B     | 9/20/2003   |         10 |
|      1 | B     | 8/01/2003   |         10 |
|      2 | B     | 4/15/2003   |         20 |

Likewise, if you want to determine required quantities only, you can eliminate the SchedDate from the Flexible Editor page and you receive the following data:

|   Item | Loc   |   Qty |
|--------|-------|-------|
|      1 | A     |    20 |
|      2 | A     |    40 |
|      1 | B     |    20 |
|      2 | B     |    20 |

