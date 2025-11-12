## 0.158 Example of sort and merge

If you had a Flexible Editor page with the following columns and data:

|   Item | Loc   | SchedDate   | NeedDate   |
|--------|-------|-------------|------------|
|      1 | A     | 10/15/2003  | 9/15/2003  |
|      1 | A     | 9/15/2003   | 9/15/2003  |
|      2 | A     | 4/15/2003   | 4/15/2003  |
|      2 | A     | 4/15/2003   | 4/18/2003  |
|      1 | B     | 9/20/2003   | 9/21/2003  |
|      1 | B     | 8/01/2003   | 8/01/2003  |
|      2 | B     | 4/15/2003   | 4/17/2003  |
|      2 | B     | 4/15/2003   | 4/17/2003  |

You could specify an ascending sort on Item with merge and the data is displayed in the Flexible Editor page as follows:

| Item   | Loc   | SchedDate   | NeedDate   |
|--------|-------|-------------|------------|
| 1      | A     | 10/15/2003  | 9/15/2003  |
|        | A     | 9/15/2003   | 9/15/2003  |
|        | B     | 9/20/2003   | 9/21/2003  |
|        | B     | 8/01/2003   | 8/01/2003  |

| Item   | Loc   | SchedDate   | NeedDate   |
|--------|-------|-------------|------------|
| 2      | B     | 4/15/2003   | 4/15/2003  |
|        | B     | 4/15/2003   | 4/18/2003  |
|        | B     | 4/15/2003   | 4/17/2003  |
|        | B     | 4/15/2003   | 4/17/2003  |

If you specified an ascending sort on Item and Loc, with merge on both columns, the data is displayed as:

<!-- image -->

| Item   | SchedDate   | NeedDate   |
|--------|-------------|------------|
|        | 10/15/2003  | 9/15/2003  |
|        | 9/15/2003   | 9/15/2003  |
|        | 9/20/2003   | 9/21/2003  |
|        | 8/01/2003   | 8/01/2003  |
|        | 4/15/2003   | 4/15/2003  |
|        | 4/15/2003   | 4/18/2003  |
|        | 4/15/2003   | 4/17/2003  |
|        | 4/15/2003   | 4/17/2003  |

Note : The system evaluates each row from left to right to determine if it can be merged with another row. Therefore, the order in which the columns appear in the Flexible Editor page plays a key role in how fields are merged.

For example, if you use the original data but only sort the SchedDate in ascending order with merge, it does not merge:

|   Item | Loc   | SchedDate   | NeedDate   |
|--------|-------|-------------|------------|
|      2 | A     | 4/15/2003   | 4/15/2003  |
|      2 | A     | 4/15/2003   | 4/18/2003  |
|      2 | B     | 4/15/2003   | 4/17/2003  |
|      2 | B     | 4/15/2003   | 4/17/2003  |
|      1 | B     | 8/01/2003   | 8/01/2003  |
|      1 | A     | 9/15/2003   | 9/15/2003  |
|      1 | B     | 9/20/2003   | 9/21/2003  |
|      1 | A     | 10/15/2003  | 9/15/2003  |

However, if you retain the same sort and merge criteria, but move the SchedDate to be the first column on the page, the data is displayed as follows:

| SchedDate   |   Item | Loc   | NeedDate   |
|-------------|--------|-------|------------|
| 4/15/2003   |      2 | A     | 4/15/2003  |
| 4/15/2003   |      2 | A     | 4/18/2003  |
| 4/15/2003   |      2 | B     | 4/17/2003  |
| 4/15/2003   |      2 | B     | 4/17/2003  |
| 8/01/2003   |      1 | B     | 8/01/2003  |
| 8/01/2003   |      1 | B     | 8/01/2003  |
| 9/15/2003   |      1 | A     | 9/15/2003  |
| 9/20/2003   |      1 | B     | 9/21/2003  |
| 10/15/2003  |      1 | A     | 9/15/2003  |

