## 0.167 Example of filter by column

If you had a Flexible Editor with the following columns and data:

|   Item | Loc   | SchedDate   | NeedDate   |
|--------|-------|-------------|------------|
|      1 | A     | 10/15/2003  | 9/15/2003  |
|      1 | A     | 9/15/2003   | 9/15/2003  |
|      2 | A     | 4/15/2003   | 4/15/2003  |
|      2 | A     | 4/15/2003   | 4/18/2003  |
|      1 | B     | 9/20/2003   | 9/21/2003  |
|      1 | B     | 8/01/2003   | 8/01/2003  |

|   Item | Loc   | SchedDate   | NeedDate   |
|--------|-------|-------------|------------|
|      2 | B     | 4/15/2003   | 4/17/2003  |
|      2 | B     | 4/15/2003   | 4/17/2003  |

And if you define the filter criteria as:

| Column    | Operator   | Value     |
|-----------|------------|-----------|
| SchedDate | =          | 4/15/2003 |

You receive the following information in the Flexible Editor page:

|   Item | Loc   | SchedDate   | NeedDate   |
|--------|-------|-------------|------------|
|      2 | A     | 4/15/2003   | 4/15/2003  |
|      2 | A     | 4/15/2003   | 4/18/2003  |
|      2 | B     | 4/15/2003   | 4/17/2003  |
|      2 | B     | 4/15/2003   | 4/17/2003  |

