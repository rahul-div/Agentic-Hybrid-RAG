## 0.1068 Scenario 3

Load aty in Feb = 96

Resource Loading

Plan

Order. StartDate

Plan Order. SchedDate

A Single Plan order creation using different production rates in January 2010 and February 2010 in the Fixed loading at start option (Production Method:LoadOpt = 2).

| Item   | Loc   | Resource   | Production Method   | Eff      |   StepNo |   ProdRate | Resource capacity/day (Caldata:Avail)   |
|--------|-------|------------|---------------------|----------|----------|------------|-----------------------------------------|
| A      | X     | R1         | PM1                 | 1/1/2010 |        1 |          4 |                                         |
| A      | X     | R1         | PM1                 | 2/1/2010 |        1 |          6 |                                         |

|   Plan Order |   Qty | SchedDate   |
|--------------|-------|-------------|
|            1 |   320 | 2/4/2010    |

<!-- image -->

For SKU A at X, a production method PM1 is specified with LoadOpt= 2. It also has a production step with Resource R1 for which the production rate varies over the time as mentioned in the previous scenario. ProductionMethod:LoadOpt = 2 (fixed loading at start) loads production or planned orders closer to the beginning of the ScheduledDate - ProductionMethod:LeadTime of the order. In this case ProductionMethod:LeadTime = 5 days and ProductionStep:ProdDur = 4 days. The plan order is needed on 2/4/2010. As ProductionStep:ProdDur specified is 4 days and ProductionMethod:LoadOpt = 2, the loading occurs on 1/30, 1/31, 2/1 and 2/2. Within the loading of the step (from 1/30 to 2/2), the production rate is changed. In this scenario, when production rate or ProductionStep:ProdDur changes within the loading of a production step and when the ProductionMethod:LoadOpt = 2 (load at start), the production rate or ProductionStep:ProdDur, which is effective at the start of the respective step loading (1/30 in this case) is considered.

For example, in this case the loading starts on 1/30 and the production rate or ProductionStep:ProdDur of a production step is considered which is effective on 1/30.

If the production rate or ProductionStep:ProdDur changes within the loading of a production step and when the ProductionMethod:LoadOpt = 3 (load at end), production rate or ProductionStep:ProdDur, which is effective at the end of respective step loading, is considered.

If ProductionStep:FixedResReq and ProductionStep:MaxStartDur change with the time while loading a production step, the way they are considered is as follows:

- l ProductionMethod:LoadOpt =1, 3, 4 and 5: Effective at the end of respective step loading.
- l ProductionMethod:LoadOpt =2: Effective at the start of respective step loading.
- l When FirmSupply constraint on Calculate Master Plan is capacity only or both capacity and material: Effective at the end of respective step loading.
- l When FirmSupply constraint on Calculate Master Plan is material only: Effective at the start of respective step loading.

If the production step's effect is earlier than its production method effect, the production method is still used to create the supply only after the effective date until it is discontinued.

For two defined production steps, each production step has its own time-phased production step. In this case:

- l For the time-phased production step of a particular production step, the different nextsteptiming is specified in the next production step, then the supply method is deleted and an exception is generated.
- l For the different time-phased production step of a particular production step, where the different nextsteptiming and the next production step is not specified, then the production method is considered to be Valid.

The time period between the ProductionMethod:Eff and ProductionStep:Eff is called the in-effective period of a production step. When the supply is required in this period, the supply is created without creating the resource loads, that is, the supply method has no production step associated with it.

