## 0.683 Forecast for the SKU with Item = OLD-CDP:

| Type              |   1/5 |   1/12 |   1/19 |   1/26 |   2/2 |   2/9 |   2/16 |   2/23 |   3/1 |   3/8 |
|-------------------|-------|--------|--------|--------|-------|-------|--------|--------|-------|-------|
| Supersedable      |     0 |      0 |      0 |      0 |     0 |     0 |      0 |      0 |     0 |     0 |
| Non- Supersedable |    40 |     60 |     30 |     40 |    60 |   110 |      0 |      0 |     0 |     0 |

The SKU-level forecast for NEW-CDP has both supersedable and non-supersedable components.

You must now set up a Supersession relationship between OLD-CDP and NEW-CDP to indicate that the inventory of the OLD-CDP SKU can be used for meeting the demand for the NEW-CDP SKU. Assuming that all excess inventory of OLD-CDP can be used to meet the demand of NEW-CDP, youcan do this by adding a row in the Supersession table as follows:

| Item    | AltItem   | Loc   | Eff   | AltItem Priority   | UseUntil Level   | Respect SSLevels   | Dmd Usage Rule   |
|---------|-----------|-------|-------|--------------------|------------------|--------------------|------------------|
| NEW-CDP | OLD-CDP   |       | 2/16  |                    |                  |                    |                  |

Now, assume that the inventory level of OLD-CDP (on-hand quantity) is 500 units. When Calculate Master Plan runs with the Supersession modeling, it plans the OLD-CDP SKU first and consumes 340 units of on-hand inventory of OLD-CDP to meet the demand of OLD-CDP (until the week starting 2/9) leaving 160 units remaining. This scenario is displayed in the following table.

For SKU:Item = OLD-CDP, with SKU:OH = 500, the results are as follows:

| Type                       |   1/5 |   1/12 |   1/19 |   1/26 |   2/2 |   2/9 |   2/16 |   2/23 |   3/1 | 3/8   |
|----------------------------|-------|--------|--------|--------|-------|-------|--------|--------|-------|-------|
| Demand (Supersedable)      |     0 |      0 |      0 |      0 |     0 |     0 |      0 |      0 |     0 | 0     |
| Demand (Non- Supersedable) |    40 |     60 |     30 |     40 |    60 |   110 |      0 |      0 |     0 | 0     |
| ProxyDemand                |     0 |      0 |      0 |      0 |     0 |     0 |     50 |     60 |    50 |       |
| PlanArriv:Qty              |     0 |      0 |      0 |      0 |     0 |     0 |      0 |      0 |     0 | 0     |
| PlanArriv:SubstQty         |     0 |      0 |      0 |      0 |     0 |     0 |      0 |      0 |     0 | 0     |
| SupsdProjOH                |   460 |    400 |    370 |    330 |   270 |   160 |    110 |     50 |     0 | 0     |

Supersession logic now plans NEW-CDP SKU and uses up the 160 units of OLD-CDP SKU to meet supersedable demand of NEW-CDP. Non-supersedable demand of NEW-CDP is met with planned arrivals, because the inventory of the old product cannot be used to meet the demand. When these planned arrivals create distribution demand on the upstream sources, the entire quantity manifests as supersedable distribution demand on the upstream sources, since the planned arrival was created for a supersedable independent demand.

|                    | 1/5   | 1/12   | 1/19   | 1/26   | 2/2   | 2/9   | 2/16   | 2/23   | 3/1   | 3/8   |
|--------------------|-------|--------|--------|--------|-------|-------|--------|--------|-------|-------|
| Demand             | 0     | 0      | 0      | 0      | 0     | 0     | 50     | 60     | 50    | 20    |
| (Supersedable)     |       |        |        |        |       |       |        |        |       |       |
| Demand             | 0     | 0      | 0      | 0      | 0     | 0     | 50     | 20     | 60    | 20    |
| (Non-supersedable) |       |        |        |        |       |       |        |        |       |       |
| ProxySupply        | 0     | 0      | 0      | 0      | 0     | 0     | 50     | 60     | 50    | 0     |
| PlanArriv:Qty      | 0     | 0      | 0      | 0      | 0     | 0     | 50     | 20     | 60    | 40    |
| PlanArriv:SubstQty | 0     | 0      | 0      | 0      | 0     | 0     | 0      | 0      | 0     | 20    |
| SupsdProjOH        | 0     | 0      | 0      | 0      | 0     | 0     | 0      | 0      | 0     | 0     |

