## 0.513 Define calendars

Calendars break continuous time into discrete periods (days, weeks, months, or quarters) to generate time-phased plans and aggregate data for reviews or reports. To define a calendar, perform the following:

1. Enter the calendar name and type in the Cal table.
2. Enter the calendar details in the following tables:
3. l CalPattern
4. l CalAttribute

Note : The valid values for CalAttribute:Attribute vary depending on Cal:Type. For more information, see Pattern calendar.

To edit the tables, use Flexible Editor. For more information, see Work with Flexible Editor pages.

For the Deep Tree solver, define the calendar details in the CalPattern and CalAttribute tables or the CalData table. For the Deep Tree solver, if you enter values in the CalPattern and CalAttribute tables, run the Transfer Calendar process to update the data in the CalData table.

You can define an allocation calendar (Cal:Type is 7) for each SKU that has a forecast to allocate. Define an allocation calendar for a SKU and enter the calendar name in the SKUDemandParam:AllocCal column to associate the calendar with the SKU.

For information on using calendars to define the resource capacities, see Define regular and overtime resource capacity.

