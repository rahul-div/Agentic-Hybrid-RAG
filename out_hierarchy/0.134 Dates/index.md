## 0.134 Dates

If the value for a date/time has a date but no time, the system considers the time to be midnight at the beginning of that day.

If you use a separator character between any two parts of a date, you must use separators between all three parts. You can join the values together or separate them with a slash (/), hyphen (-), or period (.), as seen in the following examples:

| Date format   | Input value   | Result   |
|---------------|---------------|----------|
| MM/DD/YY      | 112103        | 11/21/03 |
| MM.DD.YY      | 11.21.03      | 11.21.03 |

If month, date and year are not separated by a slash (/), hyphen (-) or period (.), the date should span six digits. Enter zero before single digit month, date or year.

| Date format   | Input value   | Result   |
|---------------|---------------|----------|
| MMDDYY        | 042104        | 042104   |
| MM/DD/YY      | 4/2/3         | 04/02/03 |
| MM/DD/YY      | 4/02/03       | 04/02/03 |

