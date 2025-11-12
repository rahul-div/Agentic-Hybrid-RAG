## 0.162 Notes :

- l Only reporting and demand calendars can be used to view time allocated data.
- l If this reporting calendar definition changes after you have assigned it to this Flexible Editor page, it can deliver unexpected results.
9. If you are using horizontal formatting, specify an Output Format . Indicate if you want the data to be displayed in horizontal format.
10. Specify whether you want to display column totals on the Flexible Editor page. In horizontal format, you can display totals for rows and columns; while in vertical format, you can only display totals for quantity columns.
11. Click Save to return to the Flexible Editor page.

Example of time allocation with and without duration If you had the following demand data in the History table:

| DmdUnit   |   Qty | StartDate   | Dur   |
|-----------|-------|-------------|-------|
| A         |    12 | 1/1/02      | 30 D  |
| A         |    20 | 2/1/02      | 30 D  |

You could allocate this data with the help of weekly calendar and a duration column to get the following results:

| DmdUnit   |   Qty | StartDate   | Dur   |
|-----------|-------|-------------|-------|
| A         |  2.71 | 1/1/02      | 7D    |
| A         |  2.71 | 1/8/02      | 7D    |
| A         |  2.71 | 1/15/02     | 7D    |
| A         |  2.71 | 1/22/02     | 7D    |
| A         |  3.83 | 1/29/02     | 7D    |
| A         |  4.67 | 2/5/02      | 7D    |
| A         |  4.67 | 2/12/02     | 7D    |

| DmdUnit   |   Qty | StartDate   | Dur   |
|-----------|-------|-------------|-------|
| A         |  4.67 | 2/19/02     | 7D    |
| A         |  4.13 | 2/26/02     | 7D    |

However, if you did not specify a duration column, the results are display as follows:

| DmdUnit   |   Qty | StartDate   |
|-----------|-------|-------------|
| A         |    12 | 1/1/02      |
| A         |     0 | 1/8/02      |
| A         |     0 | 1/15/02     |
| A         |     0 | 1/22/02     |
| A         |    20 | 1/29/02     |
| A         |     0 | 2/5/02      |
| A         |     0 | 2/12/02     |
| A         |     0 | 2/19/02     |
| A         |     0 | 2/26/02     |

