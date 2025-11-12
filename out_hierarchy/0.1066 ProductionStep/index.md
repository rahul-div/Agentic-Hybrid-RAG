## 0.1066 ProductionStep

| Item   | Loc   | Resource   | Production Method   | Eff      |   StepNo |   ProdRate |   Resource capacity/day (Caldata:Avail) |
|--------|-------|------------|---------------------|----------|----------|------------|-----------------------------------------|
| A      | X     | R1         | PM1                 | 1/1/2010 |        1 |          8 |                                      16 |
| A      | X     | R1         | PM1                 | 2/1/2010 |        1 |          5 |                                      16 |

Resource capacity (CalData:Avail) is 16 per day.

|   Plan Order |   Qty | SchedDate   |
|--------------|-------|-------------|
|            1 |   640 | 1/31/2010   |
|            2 |   240 | 2/8/2010    |

Resource

Loading

Resource

Loading

Load aty in Jan =

48

Supply dyin

Jan = 192

(16*3*4)

<!-- image -->

The plan orders of 640 units and 240 units are needed on 1/31/2010 and 2/8/2010 respectively. The production rate specified in the month of January 2010 is 8 and in February 2010 is 5. To create a plan order of 640 units on 1/31/2010, the Calculate Master Plan holds the resource for five days according to the production rate mentioned. On 2/8/2010, in order to create the plan order of 240 units, it holds the resource for three days.

