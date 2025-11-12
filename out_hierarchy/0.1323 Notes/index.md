## 0.1323 Notes :

- l If a WIP is marked with a match code, the match code is considered in the WIP revision process. However, the process expects match code production to happen upstream. If not, the production plans to meet match coded demands are pushed to the end of the planning horizon. In this case, the match code on demands is ignored.
- l Information in SchedRcptsDetails is considered during WIP revision.
- l If multiple production plans are created during WIP revision, only the scheduled date of the last production plan is output in the RevisedDate column.
- l WIP revision is with respect to capacity and material feasibility. The following variants are not supported:
- o WIP revision with only material feasibility (capacity is considered to be infinite and OFL infeasibilities are permitted)
- o WIP revision with only capacity feasibility (material is considered to be infinite and NOH and NOHAE infeasibilities are permitted)
- l If the required WIP quantity is partially met, the revised quantity is not populated in the corresponding tables.

Example : There is a scheduled receipt for 200 units (quantity) of Item1. The scheduled date is 1st January 2016 and ActionAllowedSw is 1. Item1 is manufactured from raw\_m. A capacity of 100 units every day is available from 10th January 2016 to the plan end date. 200 units of the dependent material raw\_m is available on 15th January 2016. When the Generate Master Plan (MAP) process is run with the WIP revision workflow enabled, the scheduled date of the scheduled receipt is revised to 17th January 2016 considering the material and capacity constraints. As dependent material is available on 15th January 2016 and the daily capacity is 100 units, 100 units can be produced on 16th January 2016 and another 100 units on 17th January 2016.

