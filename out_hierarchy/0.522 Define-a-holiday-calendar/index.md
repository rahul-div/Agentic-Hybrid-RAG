## 0.522 Define a holiday calendar

Support holiday calendars. Certain production and sourcing operations do not happen on certain days. For example, in a production operation certain machinery may be switched off on weekends or in a sourcing operation a transport company may not work on weekends. Such operations must be stretched over these holidays.

1. In the Cal table, enter appropriate values to define a Lead Time Efficiency calendar (Cal:Type is 21 ).
2. In the CalPattern table, enter appropriate values to define a pattern for the Lead Time Efficiency calendar.
3. In the CalAttribute:Attribute column, enter 33 - Lead Time Efficiency and in the corresponding CalAttribute:Value column, enter 0 to model a holiday.

Note : In CalAttribute:Value, you can also specify non-zero efficiencies. The lead time of the associated operation is compressed or stretched based on this value.

4. To associate this calendar with a production method, in the ProductionMethod:LeadTimeEffcnyCal column, enter the Lead Time Efficiency calendar name.
5. To associate this calendar with a sourcing method, in the Network:LeadTimeEffcnyCal column, enter the Lead Time Efficiency calendar name.

