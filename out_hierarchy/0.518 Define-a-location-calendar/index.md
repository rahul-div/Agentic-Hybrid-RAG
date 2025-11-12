## 0.518 Define a location calendar

The arrival of an item at and shipping of an item from a location is affected by holidays. A location such as a distribution center, if closed on weekends, cannot receive or send items on weekends.

To define the open and closed periods for a location, using the working calendar, perform the following:

1. Define a working calendar (Cal:Type is 11) in the Cal table.
2. Define a pattern for the calendar in the CalPattern table.
3. For the period defined by CalAttribute:StartTime and CalAttribute:EndTime, perform one of the following:
4. l Enter Open in the CalAttribute:Attribute column to specify that the location to which the calendar is associated is open to receive or ship items.
5. l Enter Closed in the CalAttribute:Attribute column to specify that the location to which the calendar is associated is closed to receive or ship items.
4. Enter the calendar name in the Loc:WorkingCal column, to associate the calendar with a location.

To define the open and closed periods for a location, using the arrival and shipping calendars, perform the following:

1. Define an arrival and a shipping calendar (Cal:Type is 6) in the Cal table.
2. Define patterns for the calendars in the CalPattern table.
3. For the arrival calendar, for the period defined by CalAttribute:StartTime and CalAttribute:EndTime, perform one of the following:
4. l Enter Open in the CalAttribute:Attribute column to specify that the destination associated with the sourcing method to which this calendar is attached is open to receive items.
5. l Enter Closed in the CalAttribute:Attribute column to specify that the destination associated with the sourcing method to which this calendar is attached is closed to receive items.
4. For the shipping calendar, for the period defined by CalAttribute:StartTime and CalAttribute:EndTime, perform one of the following:
7. l Enter Open in the CalAttribute:Attribute column to specify that the source associated with the sourcing method to which this calendar is attached is open to ship items.
8. l Enter Closed in the CalAttribute:Attribute column to specify that the source associated with the sourcing method to which this calendar is attached is closed to ship items.
5. Enter the arrival calendar name in the Sourcing:ArrivCal column and the shipping calendar name in the Sourcing:ShipCal column to associate the calendars to a sourcing method.

