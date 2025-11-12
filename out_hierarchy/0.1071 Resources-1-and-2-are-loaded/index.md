## 0.1071 Resources 1 and 2 are loaded:

|          | Load per day   | Load per day   | Load per day   | Load per day   | Load per day   | Load per day   |   Load per day | Load per day   | Load per day   | Load per day   |
|----------|----------------|----------------|----------------|----------------|----------------|----------------|----------------|----------------|----------------|----------------|
| Resource | 1              | 2              | 3              | 4              | 5              | 6              |              7 | 8              | 9              | 10             |
| 1        | 4              | 8              | 8              |                |                | 8              |              2 |                |                |                |
| 2        |                |                |                |                |                |                |              6 | 8              | 8              | 8              |

Enterprise Supply Planning starts with the supply order need date (the end of Day 10). It plans the order using backward loading, stopping when the entire load has been planned or when the plan start date is reached. If the plan start date is reached before the load is completely planned, the system generates an exception. It may then plan the supplies later based on the value in the MaxLateDur column for that independent demand.

The supply order lead time is calculated as:

(Need date - Start of first step) + the buffered lead time of SKU

In this example, the supply order lead time is:

<!-- formula-not-decoded -->

You must set values in the following database columns in order to use variable lead times:

- l For each production method step, specify ProductionStep:ProdRate, the rate of production for the step.
- l For the resource associated with each production method step, specify a production calendar in Res:Cal.
- l For each Res:Cal, specify the resource capacity available in each time period on the resource by providing values in CalData:Avail.

