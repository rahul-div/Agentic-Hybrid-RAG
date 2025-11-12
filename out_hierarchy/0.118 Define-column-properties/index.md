## 0.118 Define column properties

The default column properties are set in the Settings page. You can define the default display formats for the number, date, and duration columns in the Flexible Editor page. However, after you define the columns, you can override these settings for individual columns in the Column Properties window. For more information, see Override default display formats for individual columns.

Note : The Flexible Editor pages do not use the Pad decimal with zeros setting on the Settings page.

1. Select More Actions &gt; Properties from a Flexible Editor page. The Grid Properties window is displayed.
2. From the selected column grid, select the column for which you want to define properties.
3. Click Column Properties . The Column Properties window is displayed.
4. Click the Data Format tab to specify the following options:
- a. Specify the following options under General :
6. l Relationship : Lists all available relationships between the primary table of the Flexible Editor instance and the table of the selected column. This feature is useful if you want to view the data for a relation that is not the default relation. From the

Relationship drop-down list, select the name of a table relationship to associate with the column.

Note : This drop-down becomes invisible when you take a view of column properties for an expression.

- l Use for time allocation or aggregation : Indicates whether this column is available for time allocation or data aggregation. This field is read-only unless the column is used for time allocation or aggregation.
- l Horizontal Alignment and Vertical Alignment : Select the horizontal and vertical alignment for this column. For example, you might want a horizontal alignment of Left for text columns and a horizontal alignment of Right for numeric columns.
- l Merge cells when sorting : Have the system merge like values to help clarify the grid display. See Specify a sort order and use merge.
- l Wrap text : Stacks text values in the column. The white spaces between words get wrapped. Rows that contain wrapped text are taller. Rows without wrapped text do not become taller to match the height of rows which contain wrapped text. The default is no wrap.

Note : If the width of a word is wider than the column width, the word is truncated and the text continues wrapping at the next word.

- l Column width : Enter a column width (in pixels) up to a maximum of 1024 pixels. A value of 0 indicates a default column width as defined in the Flexible Editor system properties accessible in the Administration utilities. The setting in this field is also important when fixed-width export is used.
- l Font and Font size : Sets the column's font and font size. Font and color settings do not affect the color of editable cells. Select the display properties you want to apply to this column from the drop-down lists.
- l Type : Select the type of the graph from Line, Dashed Line, Plot Line, Column and Area.
- l Color : Select the color for the graph.
- l Auto : If enabled, each instance of the type, selected in the Type drop-down list, is automatically assigned a unique color from the Color drop-down list in a chronological order. The first instance of the type selected in the Type drop-down list is assigned the first color. The second instance of this type is assigned the second color and so on. If the instances of this type are more than 12, the cycle is repeated as the number of colors available in the Color list is limited to 12.

- b. Specify the following options under Data Format :
2. l Use default user settings : Overrides the number of digits after the decimal settings on this page. The system uses the settings specified on the Settings page.

Note : This field is not displayed when you format an integer column.

- l Number of digits after the decimal : Specify how many digits to display to the right of the decimal point.

Note : This field is not displayed when you format an integer column.

- l Show leading zeros : Inserts zeros in front of the number if the value has fewer digits to the left of the decimal than specified in the Number of digits before the decimal field. If you do not select this box, the system displays the exact value in the column.
- l Display : Specify the date and time components to display:
- l Date : Date values display in the format that you specify in the Date Formats field on this tab. For example, if Date Format is set to M/D/YY, then a date of May 31, 2004 is displayed as 5/31/04.
- l Date plus Day of Week : Date values display in the format that you specify in the Date Formats field and the day of the week displays as a three-letter abbreviation after the date, like this: 5/31/04 Mon.
- l Date plus Time : Date values display in the format that you specify in the Date Formats field and the time displays in the format that you specify in the Time Formats and Hour Format fields. For example, if you set the time format to HH:MM and the hour format to 12 hours, a date/time is displayed as 5/31/04 02:30 PM.
- l Date plus Week Number : Date values display in the format that you specify in the Date Formats field and the two-digit week number displays after the date, like this: 5/31/04 23. The week number is the number of the week in the fiscal year. By default, the fiscal year begins January 1. To adjust the fiscal year start date, change the FiscYrStart value in the System Properties &gt; General User Interface page.
- l Week Only : Displays only the two-digit week number, like this: 23. The week number is the number of the week in the fiscal year. By default, the fiscal year begins January 1. To adjust the fiscal year start date, change the FiscYrStart value in the System Properties &gt; General User Interface page.
- l Week and Year : Displays the two-digit week number and the two-digit year, like this: 23 04.
- l Month and Year : Displays the month number (1-12) and the two-digit year (with no date), like this: 05 04.

Note : If a date field has a display format of Week Only, Month and Year, or Week and Year, and you edit that field, you must ensure that you enter the correct format of the date, even if you use the calendar aside. This is because calendars enter data in Month, Day, and Year format. For example, if the display format is Month and Year, you must enter 12 03 (for December 2003). If you click Calendar to select a date but do not convert the date to the correct format, you receive an error message, and the date field contains an invalid date value.

- l Use fiscal year start : If enabled, the instance uses the system property Fiscal Year Start as the Fiscal year start date when weeks are calculated.
- l Note : January 1 of the current year is considered as the fiscal year start when an invalid date or no date is provided in the FiscYrStart (MM-dd-yyyy) property.
- l Date Formats : Displays and exports date components, where D=Day, M=Month, and Y=Year.

Note : The setting of the Date Formats field has an effect on the display of date/time values only when the Display field is set to:

- o Date
- o Date plus Day of Week
- o Date plus Time
- o Date plus Week Number
- l Time Formats : Displays and exports time components, where H=Hour and M=Minute. The punctuation displayed in Date Formats and Time Formats is part of the displayed format. The system uses the total length of the specified date and time format patterns to determine the width of entry fields. If you want to use date values that include separators, select formats that include separators. If you want to display or report a date/time without separators after you entered it, apply formats with no separators.
- i. Select Add . The Add Conditional Format window is displayed.
- ii. From the Operators drop-down list, select one of the operators (less than, greater than, equal to, less than or equal to, greater than or equal to).
- iii. In the Value field, enter a numerical value for the column.
- iv. Note : Enter an integer value for the integer column.
- v. From the Background color drop-down list, select a color for the column background.

