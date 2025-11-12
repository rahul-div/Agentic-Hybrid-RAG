## 0.159 Aggregate data

You can use data aggregation on a page to display the sum of quantity columns for like rows or to display a list of unique entries in specific columns. To aggregate data appropriately, you must ensure that only include the columns you want to focus on in the Flexible Editor page. In addition, the columns to be aggregated cannot be sorted or paged. See Example of aggregating data for examples of column selections that do and do not work well at the time of data aggregation.

1. Create the Flexible Editor page using only those columns that contain common fields that you want to aggregate.

Note : If the Default search check box is selected, a Search drop-down list is displayed.

2. On the Flexible Editor page, click More Actions &gt; Properties . The Grid Properties window is displayed.
3. On the Grid Options tab, select the Data Aggregation check box from Search and Data .
4. Click Save . The data on the Flexible Editor page is aggregated to display only unique values in the selected non-quantity columns. If quantity columns are included, the totals for the unique rows are displayed in any quantity columns.

CAUTION : Aggregation of columns with a datatype of "duration" can deliver unexpected results.

