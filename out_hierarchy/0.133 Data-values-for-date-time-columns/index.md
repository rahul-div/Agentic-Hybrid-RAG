## 0.133 Data values for date/time columns

The values you enter in a date/time column must be in the sequence defined by the date format. For example, if you select the MM/DD/YY date format, the input values must be in month-day-year sequence. The range of valid values for dates and times in Blue Yonder products is 1/1/1970 00:00 to 1/18/4011 23:59. Dates outside this range produce inconsistent results.

When you enter values in the year format (Y or YY), Blue Yonder application interprets and adjusts the entered value within 80 years before and 20 years after the current system date and time. For example, when you are using the MM/DD/YY date format and the current system date and time is 06/01/2013, the entered value "01/11/32" is interpreted as 01/11/2032, while the value "05/04/34" is interpreted as 05/04/1934.

