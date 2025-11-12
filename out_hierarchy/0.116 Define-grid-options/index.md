## 0.116 Define grid options

1. From the Directory , select the Flexible Editor page that you created.
2. Select More Actions &gt; Properties . The Grid Properties window is displayed.
3. Click the Grid Options tab to specify the following options:
- a. Specify the following options under Display :
5. l Number of columns to show per page : Number of columns you want to display on the page at once. The columns are as wide as the default setting in the database. This can be changed on the Column Properties window. See Define column properties.
6. l Number of rows to show per page : Number of rows you want to display on a page.
7. l Number of columns to repeat : Number of columns you want repeated on every page. For example, if you select a value of 2, the first two columns on the page are repeated on every page. The values in those columns serve as identities for the row. If there are more columns than can be displayed at one time, this number determines the columns that are fixed.

Note : The default values for these properties are controlled by the FlexEdDefaultNumColumns and FlexEdDefaultNumRow options defined on your system.

- l Enable browser scroll bar : This enables the browser scroll bar rather than the embedded scroll bar in the Flexible Editor grid.
- b. Specify the following options under Time Allocation and Graphing :
- l Time Allocation : Select this check box if you want to allocate quantities over various time periods. This option is available only if the page's primary table supports time allocation. When you select this check box, the additional time allocation options are displayed. See Allocate data over time.
- l Date Column : Select the column from the drop-down list that includes the date information you want to use to allocate the data. The column choices are the appropriate columns from the primary table.
- l Duration Column : If you want the system to allocate quantities based on the duration value, select the duration column from the drop-down list. The column choices are the appropriate columns from the primary table. If you do not specify a duration column, the system allocates the calculated quantity to the first time period. See Data values for duration columns.
- l Start Date : If you want to see only data for a specific time period, enter the start date and duration values. For example, if you want to review information for one year, enter start date value as 5/1/04 and duration value as 365D. The Flexible

Editor page displays only data for 5/1/04 through 4/30/05. You can specify an explicit start date or you can define it with keyword terms such as "First Day of the Month" or "Current Hour and Minute." You can further refine the date with an offset, such as plus or minus a number of days.

- l Duration : If you have entered a start date, enter a duration value to indicate how much data you want to view in the page.
- l Calendar : Select a calendar from the drop-down list to group the quantity data. This field allows you to display the data in time period buckets other than that in which the data is stored. For example, if the data is stored in monthly increments in the database, you can choose a weekly calendar in which to display the data. The calendar choices are those listed in the Cal (Calendars) table.
- l Output Format : Select one of the following options from the drop-down list in which to display the time buckets:
- o First date of each period : Date at the top of each column indicates the first date of each period.
- o Last date of each period : Date at the top of each column indicates the last date of each period.
- o First date plus duration : Date at the top of each column indicates the first date plus or minus a duration (such as 01/23/03 - 7D).
- l Horizontal Format : Select this check box to display the data in horizontal format.
- l Show Totals : Select this check box to add totals to the page. In horizontal format, you can display totals for rows and columns, while in vertical format, you can only display totals for quantity columns.
- l Graph Stack Columns : Stacks all columns that have a chart type of Column. Otherwise, the columns are displayed as separate Columns on the graph.
- l Graph Stack Areas : Stacks all columns that have a chart type of Area. Otherwise, the columns are displayed as separate Areas on the graph.
- c. Specify the following options under Search and Data :
- l Limit Searches : Limits the number of search records to be fetched. The Flexible Editor pages display a text field next to the searches drop down where you can specify the number of records to be displayed. The records returned are random and not based on any measure or metric.
- l Default Search : Configures default search for an FE. When you access that FE instance, the search results for the configured default search is displayed automatically. If a prompted search is configured as a default search, the prompted UI requests for values to be entered before the search is run.

- l Select a Search : Select a search from the list you want to configure as the default search. Only 'Public' searches are displayed.
- l Data Aggregation : Aggregates similar columns when it displays the information on the Flexible Editor pages. See Aggregate data.
- l Show All From Primary Table : Displays all the records/rows from Primary table. This is required only when columns from tables other than the Primary are added to the FE page and these columns have a subset of data compared to the Primary. For example, a Location Primary table that is joined to a Load table where only some Locations have Loads. Select this box to display all Locations along with those that do not have Loads. Otherwise, only those Locations that have corresponding Loads are displayed.

