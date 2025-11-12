## 2.1518 Mode 2: Prioritize and build loads

In the prioritize and build loads mode, the system does not write recommended shipments with priorities and Must Go information to the database. Instead, the system runs both the prioritization and the load building portions of the process together and outputs the vehicle load and vehicle load line information (which may comprise multiple recommended shipments) to the database. Only unassigned recommended shipments (those that can be only partially loaded or not loaded at all) are written to the database. The final priority (priority as seen by the system at the end of the execution of the process) of unassigned recommended shipments (which may change if days of supply is used as a criterion) is written to the database.

