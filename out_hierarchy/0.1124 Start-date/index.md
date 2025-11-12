## 0.1124 Start date

The date that marks the beginning period of the data to be displayed. Do one of the following:

- l Select the first option next to Start date to specify a start date. Click the Calendar icon to select a date or enter the date. The values you enter in this field are not saved to the database.
- l Select the second option next to Start date to enter an offset of either plus or minus some duration (for example, Last Monday Plus 7D). Enter an Offset by selecting either Plus or Minus from the drop-down list and entering a duration in the Days field.

Note: The start date must be set to be earlier than the forecast date for all demands you want to include in this calculation and the Store SKU Projections process. For example, if you have three SKUs with the following information:

- o SKU 1's forecast start date is 10/10 and its duration is 90 days
- o SKU 2's forecast start date is 11/11 and its duration is 120 days
- o SKU 3's forecast start date is 12/12 and its duration is 120 days

Then, if you specify a start date of 11/1, all of SKU 2 and 3's information would be included in the calculation, but only the last 69 days of SKU 1's forecast would be included. To include all of SKU 1's forecast data, as well as SKU 2 and 3's, you should set the start date to be 10/10 or earlier.

