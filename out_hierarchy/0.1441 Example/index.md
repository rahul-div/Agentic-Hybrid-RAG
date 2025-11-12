## 0.1441 Example:

There are seven production families (F1, F2, F3, F4, F5, F6, and F7) and SKUs associated with each production family. All SKUs or production families are loaded on the same critical resource X. The capacity of the resource is 100 units per day. The Calculate Master Plan process runs for 30 days. The OPC and publish OPC processes run for seven days.

The families are loaded in the following manner.

| Resource   | Prod Family   | CHGOverProdFamily   | StartDate   |   Load |   ChangeOverLoad |   AllocCap |   Dur |
|------------|---------------|---------------------|-------------|--------|------------------|------------|-------|
| x          | F1            |                     | 9/1/2008    |    100 |                0 |        100 |  1440 |
| x          | F2            | F1                  | 9/2/2008    |    100 |                0 |        100 |  1440 |
| x          | F3            | F2                  | 9/3/2008    |    100 |                0 |        100 |  1440 |
| x          | F4            | F3                  | 9/4/2008    |    100 |                0 |        100 |  1440 |
| x          | F5            | F4                  | 9/5/2008    |    100 |                0 |        100 |  1440 |
| x          | F6            | F5                  | 9/6/2008    |    100 |                0 |        100 |  1440 |
| x          | F7            | F6                  | 9/7/2008    |    100 |                0 |        100 |  1440 |

When Publish OPC runs, it creates the capacity calendars as follows:

| Cal       | Eff      | Opt           |   Repeat |   Avail |
|-----------|----------|---------------|----------|---------|
| LIVE_X_F1 | 9/1/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F1 | 9/2/2008 | 6 (Available) |        0 |       0 |
| LIVE_X_F2 | 9/2/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F2 | 9/3/2008 | 6 (Available) |        0 |       0 |
| LIVE_X_F3 | 9/3/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F3 | 9/4/2008 | 6 (Available) |        0 |       0 |
| LIVE_X_F4 | 9/4/2008 | 6 (Available) |        0 |     100 |

| Cal       | Eff      | Opt           |   Repeat |   Avail |
|-----------|----------|---------------|----------|---------|
| LIVE_X_F4 | 9/5/2008 | 6 (Available) |        0 |       0 |
| LIVE_X_F5 | 9/5/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F5 | 9/6/2008 | 6 (Available) |        0 |       0 |
| LIVE_X_F6 | 9/6/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F6 | 9/7/2008 | 6 (Available) |        0 |       0 |
| LIVE_X_F7 | 9/7/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F7 | 9/8/2008 | 6 (Available) |        0 |       0 |

The family resources created by the Publish OPC process are parallel dependent to the critical resource. From the previous table, the available capacity for LIVE\_X\_F1 is 100 units on 9/1/2008. From 9/2/2008, the capacity is 0. Similarly for other resources, capacities are available on a single day and 0 from the next day onwards.

When you perform the follow on master plan run for 30 days, the family logic and resource capacities created should be valid up to OPC and publish OPC durations. But, this is not possible in the previous case as the capacity for the LIVE\_X\_F1 resource is 0 from 9/2/2008 onwards. It is the same case for all listed resources with different dates. Any SKU belonging to the previous production families can not be planned by the follow on master plan run as there is no capacity for these parallel dependent resources.

The follow on master plan run should be constrained by changeover and family logic only for OPC and Publish OPC duration. Beyond this duration, the master plan should be unconstrained by the changeover and family logic. In order to achieve that, the Publish OPC process in publish mode creates the capacity for all listed resources immediately on the day after the run (Publish OPC), that is, start date + duration (on 9/8/2008 in this case). To create the capacity, it inserts the CalData: Avail. The CalData:Avail is equal to the max (avail) of critical resource associated with it. With this logic, the follow on master plan would be unconstrained by the changeover and family logic beyond the OPC and publish OPC duration.

| Cal       | Eff      | Opt           |   Repeat |   Avail |
|-----------|----------|---------------|----------|---------|
| LIVE_X_F1 | 9/1/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F1 | 9/2/2008 | 6 (Available) |        0 |       0 |
| LIVE_X_F2 | 9/2/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F2 | 9/3/2008 | 6 (Available) |        0 |       0 |
| LIVE_X_F3 | 9/3/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F3 | 9/4/2008 | 6 (Available) |        0 |       0 |
| LIVE_X_F4 | 9/4/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F4 | 9/5/2008 | 6 (Available) |        0 |       0 |
| LIVE_X_F5 | 9/5/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F5 | 9/6/2008 | 6 (Available) |        0 |       0 |

| Cal       | Eff      | Opt           |   Repeat |   Avail |
|-----------|----------|---------------|----------|---------|
| LIVE_X_F6 | 9/6/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F6 | 9/7/2008 | 6 (Available) |        0 |       0 |
| LIVE_X_F7 | 9/7/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F1 | 9/8/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F2 | 9/8/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F3 | 9/8/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F4 | 9/8/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F5 | 9/8/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F6 | 9/8/2008 | 6 (Available) |        0 |     100 |
| LIVE_X_F7 | 9/8/2008 | 6 (Available) |        0 |     100 |

With this logic and output, the capacities are created after the OPC and publish OPC duration. If you run follow on master plan for 30 days, the SKUs belonging to the production families are planned after the OPC and publish OPC duration.

