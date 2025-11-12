## 0.1348 Select a vessel schedule

For transportation modes (vessels) that have one or more carriers associated with them, relevant vessel schedules should be specified in the TransportSched table. The value in the Sourcing:Priority column determines the sourcing method that is chosen. You can select a vessel schedule only if the transportation mode associated with the sourcing method has transport schedules defined in the TransportSched table. The carriers are prioritized based on the alphabetical order of the TransportSched:TransName column.

When the system tries to meet demand, it finds the priorities of all available sourcing methods, including those that do not use Vessel Scheduling.

Set up database parameters to enable vessel scheduling

1. Set up sourcing methods.
2. Identify the transportation modes that have multiple carriers associated with them.
3. For each carrier, define a record in the TransportSched table. Specify values for the following columns:

- l Source:

Source location of carrier

- l

- Dest:

Destination location of carrier

- l

- TransMode:

Transportation mode from the TransMode table

- l

- TransName:

Name of the specific carrier

- l

- ArrivDate:

Arrival date for the schedule defined in this row

- l DepDate: Departure date for the schedule defined in this row

