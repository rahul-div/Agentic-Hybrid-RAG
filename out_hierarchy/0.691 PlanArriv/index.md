## 0.691 PlanArriv

| ITE M               | SOUR CE           | DES T                | NEEDARRIV DATE   | SCHEDARRI DATE   | NEEDSHIP DATE   | SCHEDSHIP DATE   |   SEQN UM | QT Y   | AVAILTOSHIP DATE   |
|---------------------|-------------------|----------------------|------------------|------------------|-----------------|------------------|-----------|--------|--------------------|
| M P_ LS_ 7.0 1_ FG1 | MP_ LS_ 7.01_ PL1 | M P_ LS_ 7.0 1_ WH 2 | 06-02-2021       | 06-02-2021       | 05-02-2021      | 05-02-2021       |         1 | 10 0   | 05-02-2021         |
| M P_ LS_ 7.0 1_ FG1 | MP_ LS_ 7.01_ WH2 | M P_ LS_ 7.0 1_ DC1  | 03-02-2021       | 03-02-2021       | 02-02-2021      | 02-02-2021       |         1 | 10 0   | 02-02-2021         |
| M P_ LS_ 7.0 1_ FG1 | MP_ LS_ 7.01_ WH2 | M P_ LS_ 7.0 1_ DC1  | 04-02-2021       | 04-02-2021       | 03-02-2021      | 03-02-2021       |         2 | 10 0   | 03-02-2021         |

| ITE M               | SOUR CE           | DES T               | NEEDARRIV DATE   | SCHEDARRI DATE   | NEEDSHIP DATE   | SCHEDSHIP DATE   |   SEQN UM | QT Y   | AVAILTOSHIP DATE   |
|---------------------|-------------------|---------------------|------------------|------------------|-----------------|------------------|-----------|--------|--------------------|
| M P_ LS_ 7.0 1_ FG1 | MP_ LS_ 7.01_ WH2 | M P_ LS_ 7.0 1_ DC1 | 05-02-2021       | 05-02-2021       | 04-02-2021      | 04-02-2021       |         3 | 10 0   | 04-02-2021         |
| M P_ LS_ 7.0 1_ FG1 | MP_ LS_ 7.01_ WH2 | M P_ LS_ 7.0 1_ DC1 | 06-02-2021       | 06-02-2021       | 05-02-2021      | 05-02-2021       |         4 | 10 0   | 05-02-2021         |
| M P_ LS_ 7.0 1_ FG1 | MP_ LS_ 7.01_ WH2 | M P_ LS_ 7.0 1_ DC1 | 07-02-2021       | 07-02-2021       | 06-02-2021      | 06-02-2021       |         5 | 10 0   | 06-02-2021         |

Cross transfer (Location Supersession) RecShips with delay:

In the above example, RecShipPushOpt is 3 at all the sources and PushOpt is 1 at all the destinations for all the SKUs.

As shown in the below RecShip table, DeepTree creates one RecShip of quantity 100 from FG1@PL1 to FG1@WH2 for the PlanShip of 100 FG1 with SchedShipDate as 5th February and SchedArrivDate as 6th February. There is a quantity of 400 left at FG1@PL1.

As RecShipPushOpt is 3 at FG1@PL1, the remaining supply of quantity 400 will be pushed to destination WH2 from PL1 with SchedShipDate as 5th February and SchedArrivDate as 6th February. There are two RecArriv of quantity 100 and 400 on 6th February at FG1@WH2.

Now there is a 500 quantity of RecArriv at FG1@WH2 with AvailToShipDate as 6th February. DeepTree uses this supply to create RecShips of quantity 100, 100, 100, 100, and 100 for of the PlanShips with needshipdates as 2nd February, 3rd February, 4th February, 5th February, and 6th February respectively. For all these RecShips, the SchedShipDate is 6th February and SchedArrivDate is 7th February.

This means Recships are created later than when planship needed them. This happens since Masterplanning.DeepTree.CreateRecShipForProxyPlanArrival is set to False and Recships are not created based on ProxyPlanArriv.

RecShip

Chapter 3. Set up data

| ITE M               | SOUR CE           | DES                   | NEEDARRIV DATE   | SCHEDARRI DATE   | NEEDSHIP DATE   | SCHEDSHIP DATE   |   SEQN UM | QT Y   | AVAILTOSHIP DATE   |
|---------------------|-------------------|-----------------------|------------------|------------------|-----------------|------------------|-----------|--------|--------------------|
| M P_ LS_ 7.0 1_ FG1 | MP_ LS_ 7.01_ PL1 | T M P_ LS_ 7.0 1_ WH  | 06-02-2021       | 06-02-2021       | 05-02-2021      | 05-02-2021       |         1 | 10 0   | 05-02-2021         |
| M P_ LS_ 7.0 1_ FG1 | MP_ LS_ 7.01_ PL1 | M P_ LS_ 7.0 1_ WH    | 06-02-2021       | 06-02-2021       | 05-02-2021      | 05-02-2021       |         2 | 40 0   | 05-02-2021         |
| M P_ LS_ 7.0 1_ FG1 | MP_ LS_ 7.01_ WH2 | 2 M P_ LS_ 7.0 1_ DC1 | 03-02-2021       | 07-02-2021       | 02-02-2021      | 06-02-2021       |         1 | 10 0   | 06-02-2021         |
| M P_ LS_ 7.0 1_ FG1 | MP_ LS_ 7.01_ WH2 | M P_ LS_ 7.0 1_ DC1   | 04-02-2021       | 07-02-2021       | 03-02-2021      | 06-02-2021       |         2 | 10 0   | 06-02-2021         |
| M P_ LS_ 7.0 1_     | MP_ LS_ 7.01_ WH2 | M P_ LS_ 7.0 1_       | 05-02-2021       | 07-02-2021       | 04-02-2021      | 06-02-2021       |         3 | 10 0   | 06-02-2021         |
| M P_ LS_ 7.0 1_     | MP_ LS_ 7.01_ WH2 | M P_ LS_ 7.0 1_       | 06-02-2021       | 07-02-2021       | 05-02-2021      | 06-02-2021       |         4 | 10 0   | 06-02-2021         |

MP\_LS\_7.01\_FG1 @ MP\_LS\_7.01\_DC1

Export

100

100

0

100

| ITE          | SOUR              | DES          | NEEDARRIV   | SCHEDARRI   | NEEDSHIP   | SCHEDSHIP   | SEQN   | QT   | AVAILTOSHIP   |
|--------------|-------------------|--------------|-------------|-------------|------------|-------------|--------|------|---------------|
| M            | CE                | T            | DATE        | DATE        | DATE       | DATE        | UM     | Y    | DATE          |
| M P_ LS_ 7.0 | MP_ LS_ 7.01_ WH2 | M P_ LS_ 7.0 | 07-02-2021  | 07-02-2021  | 06-02-2021 | 06-02-2021  | 5      | 10 0 | 06-02-2021    |

The following picture displays the Plan Analysis view of the demand and supply for the above example:

RecArriv

ProjOH

0

<!-- image -->

| 0 0 0 0                               | 0 0 0 0                               | 0 0 0 0                               | 0 0 0 0                               | 0 0 0 0                               | 0 0 0 0                               |
|---------------------------------------|---------------------------------------|---------------------------------------|---------------------------------------|---------------------------------------|---------------------------------------|
| ConstrProjOH 0 0 0 -100 0 -200 0 -300 | ConstrProjOH 0 0 0 -100 0 -200 0 -300 | ConstrProjOH 0 0 0 -100 0 -200 0 -300 | ConstrProjOH 0 0 0 -100 0 -200 0 -300 | ConstrProjOH 0 0 0 -100 0 -200 0 -300 | ConstrProjOH 0 0 0 -100 0 -200 0 -300 |
| AltConstrPOH                          | -100                                  | -300                                  |                                       |                                       |                                       |

JMP\_LS\_7.01\_FG1 @ MP\_LS\_7.01\_WH2

Export

\_MP\_LS\_7.01\_FG1@ MP\_LS\_7.01\_PL1

Export

Chapter 3. Set up data

<!-- image -->

