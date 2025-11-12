## 0.516 LPOpt

Supports calendar modeling using the Cal, CalPattern, and CalAttribute tables.

For a calendar defined in Cal, you can define variable time periods in the CalInterval table.

Note : If the LP buckets are not daily buckets, all Open/Close Calendars such as, Master Cal, ShipCal, ArrivCal, or WorkingCal should be either closed or open for the entire bucket. For example, it should not be closed on the first day of a weekly bucket and open on the third day. If a master calendar has to be open for a LP weekly bucket, the master calendar must be Open for all seven days; it cannot be closed within the seven day range.

