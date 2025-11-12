## 0.1067 Scenario 2

A Single Plan order creation using different production rates (overlapped production rates) in January 2010 and February 2010 in variable loading, bucketed variable, contiguous loading option (ProductionMethod:LoadOpt = 1, 4 and 5).

| Item   | Loc   | Resource   | Production Method   | Eff      |   StepNo |   ProdRate |   Resource capacity/day (Caldata:Avail) |
|--------|-------|------------|---------------------|----------|----------|------------|-----------------------------------------|
| A      | X     | R1         | PM1                 | 1/1/2010 |        1 |          4 |                                      16 |
| A      | X     | R1         | PM1                 | 2/1/2010 |        1 |          6 |                                      16 |

Resource capacity (CalData:Avail) is 16 per day.

|   Plan Order |   Qty | SchedDate   |
|--------------|-------|-------------|
|            1 |   768 | 2/7/2010    |

<!-- image -->

The plan order of 768 units is needed on 2/7/2010. While loading backwards, depending on the production rates specified (4 in January 2010 and 6 in February 2010), the Resources are blocked for six days in February 2010 and three days in January 2010.

