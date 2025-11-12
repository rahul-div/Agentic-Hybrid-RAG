## 0.62 Time-zone information

The display of time-zone information varies by application, as summarized in the following table.

- l Honors time-zone preference : Converts the date and time to the user time zone on display (stored in GMT in the database).
- l Assumes GMT in all dates : Time-zone preference is ignored.
- l Assumes value entered in user interface : The value stored in the database is displayed without regard to time-zone Settings.

| Product                      | Assumes GMT   | Assumes value entered in user interface   |
|------------------------------|---------------|-------------------------------------------|
| Calenda r Manage r           | X             |                                           |
| Demand                       | X             |                                           |
| Enterpri se Supply Plannin g | X             |                                           |
| Flowcas ting                 | X             |                                           |
| Fulfillm ent                 | X             |                                           |

| Product                                 | Honors time-zone preference                                         | Assumes GMT   | Assumes value entered in user interface                        |
|-----------------------------------------|---------------------------------------------------------------------|---------------|----------------------------------------------------------------|
| Markdo wn Optimiz ation                 |                                                                     | X             |                                                                |
| Order Promise r                         | NA                                                                  | NA            | NA                                                             |
| Product ion and Sourcin g Optimiz ation |                                                                     | X             |                                                                |
| Promoti ons Manage ment                 | X For time stamps, such as the date and time when a process was run |               | X For user-specified dates, such as the start date of an offer |
| Strategi c Pricing                      |                                                                     | X             |                                                                |

