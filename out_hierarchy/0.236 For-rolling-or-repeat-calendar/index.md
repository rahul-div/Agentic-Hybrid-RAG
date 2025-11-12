## 0.236 For rolling or repeat calendar:

- a. The Calendar Data Rows grid shows the column headings for the columns from either the CalData (static calendar) or CalInterval table (rolling calendar) that are appropriate for this type of calendar. You can populate the calendar data rows in this area.
- b. In the Calendar Data Rows area, click Add Row .
- c. In the columns provided in the new row, enter the appropriate values for the calendar you are creating. Depending on the type of calendar you chose, different columns are displayed. The following table identifies the columns that apply for each static calendar type. In addition, the table identifies which option (Opt) values are applicable for each calendar type. Option values define additional characteristics for a time period such as whether it is open or closed or whether it should be repeated. The values you specify in the row are used to populate a new row in the calendar.

| Calendar type                      | Supported CalData table columns   | Supported options (Opt column)        |
|------------------------------------|-----------------------------------|---------------------------------------|
| 3 = Reporting Calendar             | Eff, Opt, Repeat                  | 5 and 6 (reporting period)            |
| 4 = Master Calendar                | Eff, Opt, Repeat                  | 1, 2, and 5                           |
| 5 = Demand Calendar                | Eff, Opt, PerWgt, Repeat          | 5 and 6 (demand period)               |
| 6 = Arrival Calendar               | Eff, Opt, Repeat                  | 1, 2, and 5                           |
| 7 = Allocation Calendar            | Eff, Opt, AllocWgt, Repeat.       | 5 and 6 (allocation period)           |
| 8 = Recommended Shipments Calendar | Eff, Opt, Repeat                  | 5 and 6 (recommended shipment period) |
| 9 = Production Calendar            | Eff, Opt, Repeat                  | 1, 2, and 5                           |

| Calendar type                                  | Supported CalData table columns   | Supported options (Opt column)   |
|------------------------------------------------|-----------------------------------|----------------------------------|
| 10 = Production Capacity Calendar              | Eff, Opt, Avail, Repeat           | 5 and 6 (availability period)    |
| 11 = Working Calendar/ Transportation Calendar | Eff, Opt, Repeat                  | 1, 2, and 5                      |
| 12 = Review Calendar                           | Eff, Opt, Repeat                  | 5 and 6                          |
| 13 - Order Review Calendar                     | Eff, Opt, CovDur, Repeat          | 1, 5, 12, and 13                 |

Rolling calendars, regardless of type, require you to add values for the following columns from the CalInterval table: Dur, DurType, Interval, RepeatTimes, and Value.

- d. Continue to add additional rows to define the details of your calendar. See Calendar examples.
- e. Click Save to add your calendar to the database.

Note : One type of Opt value (Opt 7, Use Alternate Calendar) is not supported by Calendar Manager. Option 7 activates an alternate calendar. Alternate calendars temporarily override the regular pattern of the calendar with a different pattern. The Opt value 7, and thus alternate calendars, must be added by editing the CalData table directly.

