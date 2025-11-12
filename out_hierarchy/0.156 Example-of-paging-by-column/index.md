## 0.156 Example of paging by column

If you select column paging (see Display separate pages for each unique column value), the Flexible Editor page displays a separate page for each unique value in the column.

For example, if you had the following data:

|   Item | Loc   | SchedDate   | NeedDate   |
|--------|-------|-------------|------------|
|      1 | A     | 10/15/2003  | 9/15/2003  |
|      1 | A     | 9/15/2003   | 9/15/2003  |
|      2 | A     | 4/15/2003   | 4/15/2003  |
|      2 | A     | 4/15/2003   | 4/18/2003  |

|   Item | Loc   | SchedDate   | NeedDate   |
|--------|-------|-------------|------------|
|      1 | B     | 9/20/2003   | 9/21/2003  |
|      1 | B     | 8/01/2003   | 8/01/2003  |
|      2 | B     | 4/15/2003   | 4/17/2003  |
|      2 | B     | 4/15/2003   | 4/17/2003  |

You could specify column paging for the Item column and the data is grouped in the following pages:

Page 1 - Item: 1

| Loc   | SchedDate   | NeedDate   |
|-------|-------------|------------|
| A     | 10/15/2003  | 9/15/2003  |
| A     | 9/15/2003   | 9/15/2003  |
| B     | 9/20/2003   | 9/21/2003  |
| B     | 8/01/2003   | 8/01/2003  |

Page 2 - Item: 2

| Loc   | SchedDate   | NeedDate   |
|-------|-------------|------------|
| A     | 4/15/2003   | 4/15/2003  |
| A     | 4/15/2003   | 4/18/2003  |
| B     | 4/15/2003   | 4/17/2003  |
| B     | 4/15/2003   | 4/17/2003  |

If, however, you specified column paging for the Loc column, you receive these pages of data:

Page 1 - Loc A

|   Item | SchedDate   | NeedDate   |
|--------|-------------|------------|
|      1 | 10/15/2003  | 9/15/2003  |
|      1 | 9/15/2003   | 9/15/2003  |
|      2 | 4/15/2003   | 4/15/2003  |
|      2 | 4/15/2003   | 4/18/2003  |

Page 2 - Loc B

|   Item | SchedDate   | NeedDate   |
|--------|-------------|------------|
|      1 | 9/20/2003   | 9/21/2003  |

|   Item | SchedDate   | NeedDate   |
|--------|-------------|------------|
|      1 | 8/01/2003   | 8/01/2003  |
|      2 | 4/15/2003   | 4/17/2003  |
|      2 | 4/15/2003   | 4/17/2003  |

And finally, if you specified column paging for both the Item and the Loc columns, you receive these pages of data:

Page 1 - Item 1: Loc A

| SchedDate   | NeedDate   |
|-------------|------------|
| 10/15/2003  | 9/15/2003  |
| 9/15/2003   | 9/15/2003  |

Page 2 - Item 1: Loc B

| SchedDate   | NeedDate   |
|-------------|------------|
| 9/20/2003   | 9/21/2003  |
| 8/01/2003   | 8/01/2003  |

Page 3 - Item 2: Loc A

| SchedDate   | NeedDate   |
|-------------|------------|
| 4/15/2003   | 4/15/2003  |
| 4/15/2003   | 4/18/2003  |

Page 4 - Item 2: Loc B

| SchedDate   | NeedDate   |
|-------------|------------|
| 4/15/2003   | 4/17/2003  |
| 4/15/2003   | 4/17/2003  |

