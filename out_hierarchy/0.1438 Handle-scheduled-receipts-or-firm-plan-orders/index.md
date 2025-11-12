## 0.1438 Handle scheduled receipts or firm plan orders

While loading ResLoadDetails on the resource, the Optimize Production Changeovers process first loads the ResLoadDetails belonging to the Scheduled Receipts (SRs) or Firm Plan Orders (FPOs) on their respective schedule date from the Start Date until the planning horizon to fill the maximum production capacity of the bucket before loading ResLoadDetails of the POs.

The process loads the SRs/FPOs based on the following logic:

- l Groups the SRs/FPOs belonging to the same production family within the bucket. Prioritizes the ResLoadDetails of the SRs/FPOs belonging to the production family based on the decreasing order of their load and assigns the production family to the bucket.
- l If more than one production family exists in the same bucket, it looks for a production family with the maximum load and assigns the production family to the bucket. If more than one production family with the same load exists in the same bucket, the process selects the production family in the alphabetical order and assigns the production family (whichever comes alphabetically first) to the bucket
- l Determines if the total load quantity of all SRs/FPOs is greater than the production capacity within the bucket. If so, an exception is raised and the process loads the SRs/FPOs (grouped based on their production family) based on the decreasing order of their loads to fill the maximum capacity of the bucket. If the total load quantity of all SRs/FPOs is not greater than the production capacity within the bucket, it selects an assigned production family whose SKUs can

be pulled to utilize the full production capacity of the bucket based on the following logic:

Looks ahead and pulls all SKUs belonging to the assigned production family (if required, violating the look-ahead duration) until the full production capacity of the bucket is utilized.

Note : While loading SRs/FPOs, the ProductionFamily: MinProdDur can be violated.

After loading the SRs/FPOs, the process starts loading the ResLoadDetails of POs in the planning horizon from the Start Date specified in the process page using the Prioritize production families logic.

