## 2.758 Display

Specify the date and time components to be displayed in this column:

- l Date : Date values are displayed in the format specified in the Date Formats field (also on this tab). For example: if Date Format is set to M/D/YY, then the date May 31, 2004 is displayed as: 5/31/04.
- l Date plus Time : Date values are displayed in the format specified in the Date Formats field and the time is displayed in the format specified in the Time Formats and Hour Format fields. For example: if time format is set to HH:MM, and hour format is set to 12 hours, then the date/time is displayed as: 5/31/04 02:30 PM
- l Date plus Week number : Date values will display in the format that you specify in the Date Formats field and the two-digit week number displays after the date, like this: 5/31/04 23. The week number is the number of the week within the fiscal year. By default, the fiscal year begins January 1; you can set the fiscal year date (MM/DD/YYYY) through FiscYrStart filed in System Properties.
- l Week Only : Displays only the two-digit week number, like this: 23. The week number is the number of the week within the fiscal year. By default, the fiscal year begins January 1; you can set the fiscal year date (MM/DD/YYYY) through FiscYrStart filed in System Properties.
- l Week and Year : Displays the two-digit week number and the two-digit year, like this: 23 04.
- l Month and Year : Displays the month number (1-12) and the 2-digit year (with no date), like this: 05 04.

CAUTION : If a date field has a display format of Week Only, Month and Year, or Week and Year, and you edit that field, you must ensure that you enter the correct format of the date, even if you use the adjacent calendar. This is because calendars enter data in Month, Day, Year format. For example, if the display format is Month and Year, then you must enter 12 03 (for December 2003). If you click Calendar to select a date but do not convert the date to the correct format, you will receive an error message and the date field will contain an invalid date value.

