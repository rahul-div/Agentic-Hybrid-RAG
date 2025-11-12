## 0.537 Transfer CalData process

The process is used to transfer the calendar data based calendars to pattern and attribute based calendar. The records in Cal and CalData tables for supported calendar types are converted into corresponding CalPattern and CalAttribute tables.

- l Supported Calendar Types : Master, Shipping or Arrival, Allocation, Production Finish, Production Capacity, and Reporting.
- l In CalPattern, the converted calendars are updated as Everyday pattern calendars that is, Calpattern.Pattern = 2.

To transfer the CalData records:

1. Open the Transfer Caldata process page from the directory.
2. Select an Option Set specifying the required start date and duration.
3. Select a search for the calendar against which the process is run.
4. Click Actions &gt; Run .

Field descriptions

| Field      | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
|------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Start date | The date that marks the beginning period of the calendar data for transferring to pattern calendars. Do one of the following: l Select the first option next to Start date to specify a start date. Click the Calendar icon to select a date or enter the date. The values you enter in this field are not saved to the database. l Select the second option next to Start date to enter an offset of either plus or minus some duration (for example, Last Monday Plus 7D). Enter an Offset by selecting either Plus or Minus from the drop-down list and entering a duration in the Days field. |
| Duration   | The length of time of the process that transfers the Calendar data records to CalPattern and CalAttribute records. The value of duration is calculated in days.                                                                                                                                                                                                                                                                                                                                                                                                                                   |

