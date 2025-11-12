## 0.229 Graphical view

The graphical view displays the information for the selected calendar in a monthly format. Select whether to display a single month or up to 12 months. Depending on its type, the calendar also shows capacity hours, open and closed periods, allocation weights, or other information in the cell for each day.

The graphical calendar area contains the following fields and controls:

- l Previous Year , Previous Month , Next Month, and Next Year navigational arrows : Click these arrows to change the month or months that are displayed.
- l Cal , Type , Master , NumFcstPer , and Descr fields : Display the values for these columns from the Cal table for the currently displayed calendar.

Note : The display names of the fields are customizable in Calendar Properties page: Column Settings tab. You can also set whether to display these fields (except Cal) in this tab. The default names are displayed in this topic.

- l Start Date: Determines the first month that is displayed, the date that is highlighted in the monthly calendar, and the first date that is displayed in the Daily View page. Select a start date by doing one of the following:
- o Click Calendar to select a date.
- o Enter a date in the Start Date field.
- l Daily View: Provides detailed information about the particular day selected as the Start Date , and, depending on how general properties are set, information about a specified number of days following. For example, if you have selected Wednesday, April 16, 2003, and 7 days is specified in properties, information about the following days through Tuesday, April 22, 2003 is displayed in a list. You can use this page to perform in-line editing on any data that has a corresponding row in the CalData or CalInterval table.

Note : In-line editing of Pattern calendars is not supported and Pattern calendar displays the information of the default attribute specified in the Properties &gt; Default Attributes tab.

- l Monthly View: The following details are displayed for different calendar models.

- o Rolling or repeat : Attribute value for the calendar is displayed in the day cell.
- o Pattern : Default attribute is displayed in the header of a calendar which has more than one attribute. For more information see "Calendar Properties page: Default attributes tab". When you hover the mouse over the cell of a calendar which has more than one attribute, the attributes which are not selected as default are displayed. For a single attribute calendar, attribute value for the calendar is displayed in the day cell.
- l Calendar cells: Click the date in a cell to display the following options:
- o Show on Daily View: Displays the day you selected in the Daily View.
- o Go to Master Calendar: Displays the master calendar defined for the current calendar. This option is displayed only if a master calendar has been defined for the current calendar.
- o Synchronize Grid: Synchronizes the Calendar Data Row records with the graphical calendar view. The row that controls the selected date is highlighted.
- o Add Row: Adds a row to the grid view where you can enter data that can apply to the current calendar.

Note : The Go toMaster Calendar, Synchronize Grid, and Add Row options are not supported for Pattern calendars.

You can edit values (such as allocation weights) in the cell as long as they have corresponding rows in the CalData or CalInterval table.

Grid view of Repeat or Rolling calendar

The Calendar Data Rows grid area is where you add, edit, or review the actual data values found in the Cal (static calendars) or CalInterval (rolling calendars)table.

The grid area contains the following fields and controls:

- l Select/Deselect: Select all or clear all rows at one time.
- l Checkbox: Select an individual row before applying an action.
- l Copy: Copy a data row.

The following fields can be displayed as column headers in the grid view of the Calendar Manager page. The columns displayed depend on the type of calendar with which you are working.

Note : These fields correspond to the columns in the CalData and CalInterval tables. The display names of the fields are customizable in Calendar Properties page: Column Settings tab. The default names, corresponding to their column names, are displayed in this topic.

- l Eff: Date and time when the calendar period option Opt for this row takes effect.
- l Opt: The option associated with this calendar beginning at the date/time in Eff . Different calendar types support different groups of options. Options are:

- o 1: Closed
- o 2: Open
- o 5: Repeat
- o 6: Reporting, Demand, Allocation, Recommended Shipment, or Availability period

Note : One Opt value (Opt 7, Use Alternate Calendar) is not supported by Calendar Manager. Option 7 activates an alternate calendar. Alternate calendars temporarily override the regular pattern of the calendar with a different pattern. The Opt value 7, and thus alternate calendars, must be added by editing the CalData table directly.

- l Repeat: Specifies the length of time for which the calendar repeats a defined pattern. For example, a Repeat duration of one week might be used for a pattern of five days Open and two days Closed. This field works in conjunction with Opt 5 (Repeat).
- l Avail: Defines the production capacity for a resource during the time period specified in this row. This option is used only for Production Capacity calendars (type 10). This field works specifically in conjunction with Opt 6 (Availability period).
- l Descr: A description of the event defined for this calendar period. For example, if Opt is 1 (Closed), the description might explain why this period is closed.
- l PerWgt: Defines a weight for this period. This option allows you to weight a forecast and is used only for Demand calendars (type 5).
- l AllocWgt: Defines the weight to use when spreading the forecasted demand to periods in a different duration (weekly to daily), with a different allocation weight for each day, or with a different open or closed shipping status. Any value greater than zero is considered open.
- l Interval : Defines the sequence number of an interval in a rolling calendar.
- l Dur : Defines the length of an interval in a rolling calendar. The units are specified by DurType.
- l DurType : A numeric value defining the units of the duration in a rolling calendar as follows: 1 = minutes, 2 = hours, 3 = days, 4 = weeks, 5 = months, 6 = quarters, 7 = years.
- l Value = Specifies different information depending on calendar type as shown:

| Calendar type        | Value defines:                                         |
|----------------------|--------------------------------------------------------|
| Reporting (3)        | repeat = 5 reporting period = 6                        |
| Demand (5)           | period weight (Similar to PerWgt in the CalData table) |
| Arrival/Shipping (6) | open or closed closed = 1 open = 2                     |

| Calendar type                | Value defines:                                                    |
|------------------------------|-------------------------------------------------------------------|
| Allocation (7)               | allocation weight (Similar to AllocWgt in the CalData table)      |
| Recommended Shipments (8)    | repeat = 5 recommended shipment period = 6                        |
| Production (9)               | open or closed closed = 0 open = 0                                |
| Production Capacity (10)     | daily production capacity (Similar to Avail in the CalData table) |
| Working/ Transportation (11) | open = 2 closed = 1 repeat = 5                                    |
| Review (12)                  | reporting period= 6 repeat = 5                                    |
| Order review calendar(13)    | closed = 1 as needed = 12 forced = 13 repeat = 5                  |

- l RepeatTimes : Number of times to repeat the interval.

