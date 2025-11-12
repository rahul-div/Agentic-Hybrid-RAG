## 0.689 Example:

|                  |                | 01- Feb   | 02- Feb   | 03- Feb   | 04- Feb   | 05-Feb   | 06-Feb    | 07-Feb    | 08- Feb   | 09- Feb   |
|------------------|----------------|-----------|-----------|-----------|-----------|----------|-----------|-----------|-----------|-----------|
|                  | FG1@PL1        |           |           |           |           |          |           |           |           |           |
| RecShipPushOpt:3 | PlanShip       |           |           |           |           | 100      |           |           |           |           |
| MfgLotSize:500   | PlanOrder      |           |           |           |           | 500      |           |           |           |           |
| MfgLotSize:500   | RecShip        |           |           |           |           | 100+400  |           |           |           |           |
| RecShipPushOpt:3 | Inventory      | 400       |           |           |           |          |           |           |           |           |
| TransLeadTime:1D | ProxyPlanSip   | 100       | 100       | 100       | 100       |          |           |           |           |           |
| TransLeadTime:1D | FG1@WH2        |           |           |           |           |          |           |           |           |           |
| RecShipPushOpt:3 | ProxyPlanArriv |           | 100       | 100       | 100       | 100      |           |           |           |           |
| PushOpt:1        | PlanShip       |           | 100       | 100       | 100       | 100      | 100       |           |           |           |
| TransLeadTime:1D | RecShip        |           |           |           |           |          | 4*100+100 |           |           |           |
| TransLeadTime:1D | RecArriv       |           |           |           |           |          | 100+400   |           |           |           |
|                  | PlanArriv      |           | 100       | 100       | 100       | 100      | 100       |           |           |           |
|                  | FG1@DC1        |           |           |           |           |          |           |           |           |           |
| PushOpt:1        | RecArriv       |           |           |           |           |          |           | 4*100+100 |           |           |
| TransLeadTime:1D | PlanArriv      |           |           | 100       | 100       | 100      | 100       | 100       |           |           |
|                  | FcstOrder      |           |           | 100       | 100       | 100      | 100       | 100       |           |           |

In the above example, there are three levels that is, for a given FG, supply flows from Plant (PL1) to WareHouse (WH2) to Distribution Center (DC1).

WH1 and WH2 are cross transfer locations and are defined in DynDepSrc table for FG.

The Network lead time is 1 day each from Plant to WH2, WH2 to DC1 and WH1 to WH2. InvTransferSw is set to true between FG1@WH1 and FG1@WH2.

There is an Inventory of quantity 400 for FG1@WH1 and five forecast orders of quantity 100 each for FG1 on each day starting from 3rd February to 7th February at DC1.

These demands place the distribution demands of quantity 100 each for FG1 at WH2 from 2nd February to 6th February. Since DynDepSrc:InvTransferSW=1 from FG1@WH1 to FG1@WH2, the distribution demands place the demands at FG1@WH1 and ProxyPlanArriv are created for the first four distribution demands as shown in the below ProxyPlanArriv table with AvailToShipDate as 2nd February.

Since all the inventory is exhausted at WH1, distribution demand of FG1@WH2 places distribution demand of FG1@PL1 of quantity 100 on 5th February.

Calculate Master plan creates PlanOrder of quantity 500 to satisfy this distribution demand at FG1@PL1 as ProductionMethod:MinQty=500. Using this PlanOrder supply, DeepTree creates a PlanArriv for last demand.

Below is the modeling in DynDepSrc:

| ITEM           | SOURCE         | DEST           |   INVTRANSFERSW |
|----------------|----------------|----------------|-----------------|
| MP_LS_7.01_FG1 | MP_LS_7.01_WH1 | MP_LS_7.01_WH2 |               1 |
| MP_LS_7.01_FG1 | MP_LS_7.01_WH2 | MP_LS_7.01_WH1 |               1 |

