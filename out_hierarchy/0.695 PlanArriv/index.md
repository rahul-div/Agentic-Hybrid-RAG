## 0.695 PlanArriv:

| ITE M              | SOU RCE            | DE ST              | NEEDARR IVDATE   | SCHEDAR RIVDATE   | NEEDSHI PDATE   | SCHEDSH IPDATE   |   SEQ NUM | Q TY   | AVAILTOS HIPDATE   | DMDEX PDATE   | EXPD ATE     |
|--------------------|--------------------|--------------------|------------------|-------------------|-----------------|------------------|-----------|--------|--------------------|---------------|--------------|
| M P_ LS_ 2.6 5_ FG | MP_ LS_ 2.6 5_ WH1 | M P_ LS_ 2.6 5_ DC | 03-04- 2021      | 03-04-2021        | 03-04- 2021     | 03-04- 2021      |         1 | 1 00   | 03-04-2021         | 10-04- 2021   | 15- 04- 2021 |
| M P_ LS_ 2.6 5_ FG | MP_ LS_ 2.6 5_ WH1 | M P_ LS_ 2.6 5_ DC | 05-04- 2021      | 05-04-2021        | 05-04- 2021     | 05-04- 2021      |         2 | 1 00   | 05-04-2021         | 12-04- 2021   | 15- 04- 2021 |

| ITE M    | SOU RCE     | DE ST    | NEEDARR IVDATE   | SCHEDAR RIVDATE   | NEEDSHI PDATE   | SCHEDSH IPDATE   |   SEQ NUM | Q TY   | AVAILTOS HIPDATE   | DMDEX PDATE   | EXPD ATE     |
|----------|-------------|----------|------------------|-------------------|-----------------|------------------|-----------|--------|--------------------|---------------|--------------|
| M P_ LS_ | MP_ LS_ 2.6 | M P_ LS_ | 09-04- 2021      | 09-04-2021        | 09-04- 2021     | 09-04- 2021      |         3 | 1 00   | 09-04-2021         | 16-04- 2021   | 23- 04- 2021 |

In the above example, RecShipPushOpt is 3 at all the sources and PushOpt is 1 at all the destinations.

As shown in the below RecShip table, DeepTree creates one RecShip of quantity 100 from FG@WH1 to FG@DC1 for the PlanShip of 100 FG with NeedArrivDate as 3rd April and SchedArrivDate as 3rd by using the released Safety Stock on 3rd April which was met with the inventory available initially on 1st April.

Similarly, 2nd RecShip of quantity from FG@WH1 to FG@DC1 for the PlanShip of 100 FG with NeedArrivDate as 5th April and SchedArrivDate as 5th April by using released SafetyStock on 5th April. For these two RecShips delay is avoided since the Safety Stock is released.

3rd RecShip of quantity 100 from FG@WH1 to FG@DC1 for the PlanShip of 100 FG with NeedArrivDate as 9th April and SchedArrivDate as 10th April. The SafetyStock which is met with real actual supply is available on 10th April and hence the RecShip is delayed until the real supply is available. Since the RecShip is created using the SafetyStock released on 10th April, the released safety stock on 11th April is 200 and is consumed by SafetyStock Order of quantity 300 on 11th April. Same process takes place on 12th and 200 quantity of SafetyStock is released on 13th April. Since the RecShipPushOpt is 3 at WH1, RecShip of quantity 200 from FG@WH1 to FG@DC1 is created with NeedArrivDate as 13th April and SchedArrivDate as 13th using the released SafetyStock on 13th April. In this case RecShip delay is minimized by delaying one day to meet the RecShip.

