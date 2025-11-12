## 0.199 Calendars

In the SCPO applications, calendars define the time periods to display and report time-dependent data. Individual applications use calendars for additional purposes such as defining forecast periods (Demand), when destinations can ship or receive product (Fulfillment/Distribution) or storing time phased price (Enterprise Supply Planning). Calendars are defined in the SCPO database using the Cal, CalData and CalInterval, CalPattern and CalAttribute tables. The Cal table holds general information about a calendar such as its name and type. Associated rows in either the CalData or CalInterval or CalPattern and CalAttribute tables define the details for specific time periods or a range of time periods in the calendar. You can add or edit calendars by adding or editing the information in these five tables.

You can edit calendar information in the calendar-related tables, but the Calendar Manager utility provides a more convenient way to work with calendars.

