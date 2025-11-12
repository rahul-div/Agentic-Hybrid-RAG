## 0.1420 Prioritize production families

While loading ResLoadDetails on the resource, the Optimize Production Changeover process first loads the ResLoadDetails belonging to the Scheduled Receipts(SRs)/Firm Plan Orders(FPOs) on their respective schedule date. See Handling Scheduled Receipts(SRs)/Firm Plan Orders(FPOs).

In the optimize mode, the Optimize Production Changeover process selects production families for loading on a resource based on the following:

- l Selects production families with the earliest ResLoadDetail: WhenLoaded date
- l For production families falling on the same WhenLoaded date, the process selects the production family based on the criteria in the following order of hierarchy.
- l Criteria 1: Production family with maximum percentage of load in the ProductionFamily:MinProdDur and SKUPlanningParam:LookAheadDur duration is loaded on the resource. The percentage of load for each production family is calculated as follows:

- l If there are multiple production families with a maximum percentage of load, or with the maximum percentage of load greater than or equal to 100, the process prioritizes them using the next criteria.
- l Criteria 2: Production family with maximum percentage of load in the ProductionFamily: MinProdDur is loaded on the resource. The percentage of load for each production family is calculated as follows:

- l If there are multiple production families with a maximum percentage of load, or with the maximum percentage of load greater than or equal to 100, the process prioritizes them using the next criteria.
- l Criteria 3: Production family with maximum load on the ResLoadDetail:WhenLoaded date. If a tie exists at this stage, the process prioritizes them based on the next Criteria.
- l Criteria 4: Production family in the alphabetical order.

