## 0.1589 l The situation of the demand at DC:

- o The independent demand for FG1 of 500 quantity is placed at DC on 7th January, it translates to dependent demand of 500 quantity at upstream location (WH) on 5th January due to 2 days network lead time between WH and DC.
- o There is inventory of 60 quantity at WH and there are two vehicle load lines arriving at WH of 70 and 80 quantity, the remaining demand of 290 quantity at WH translates to dependent demand at PL on 4th January due to 1 day network lead time between PL and WH.

| Item   | Projection Columns       |   01- Jan |   02- Jan |   03- Jan |   04- Jan |   05- Jan |   06- Jan |   07- Jan |   08- Jan |   09- Jan |   10- Jan |
|--------|--------------------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
| FG1    | TotDmd                   |         0 |         0 |         0 |         0 |         0 |         0 |       500 |         0 |         0 |         0 |
| FG1    | TotSupply                |       110 |        70 |       130 |       200 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1    | ProjOH                   |       110 |       180 |       310 |       510 |       510 |       510 |        10 |        10 |        10 |        10 |
| FG1    | PlanShip                 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1    | IntraNetworkPlanShip     |         0 |         0 |         0 |       290 |       500 |       500 |         0 |         0 |         0 |         0 |
| FG1    | PlanArriv                |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1    | IntraNetworkPlanArriv    |         0 |         0 |         0 |       290 |       500 |       500 |         0 |         0 |         0 |         0 |
| FG1    | RecShip                  |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1    | IntraNetworkRecShip      |       110 |       110 |       170 |       400 |       330 |       200 |         0 |         0 |         0 |         0 |
| FG1    | RecArriv                 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1    | IntraNetworkRecArriv     |       110 |       110 |       170 |       400 |       330 |       200 |         0 |         0 |         0 |         0 |
| FG1    | TotIntransOut            |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1    | IntraNetworkIntransitOut |         0 |        70 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1    | TotIntransIn             |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1    | IntraNetworkIntransitIn  |         0 |        70 |        80 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1    | TotShip                  |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |

| Item   | Projection Columns   |   01- Jan |   02- Jan |   03- Jan |   04- Jan |   05- Jan |   06- Jan |   07- Jan |   08- Jan |   09- Jan |   10- Jan |
|--------|----------------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
| FG1    | IntraNetworkTotShip  |         0 |         0 |         0 |       290 |       500 |       500 |         0 |         0 |         0 |         0 |
| FG1    | TotArriv             |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1    | IntraNetworkTotArriv |         0 |         0 |         0 |       290 |       500 |       500 |         0 |         0 |         0 |         0 |

- l In above case, IntraNetworkPlanShip and IntraNetworkPlanArriv shows movement of 290 quantity starting from PL on 4th January to 6th January to reach DC on 7th January. Similarly, the remaining 210 quantity available as inventory on WH moves on 5th and 6th January to be consumed by total independent demand of 500 quantity at DC on 7th January.
- l IntraNetworkRecShip in aggregated view shows movement of the total RecShips from different locations. For example, 110 quantity of IntraNetworkRecShip on 1st January comprises of 50 quantity of RecShip from PL to WH and 60 quantity of RecShip from WH to DC. Similarly, IntraNetworkRecArriv shows movement of total RecArriv at different locations.
- l IntraNetworkIntransitOut in aggregated view, shows the movement of total committed vehicle load lines leaving different sources. For example, VLL I of 70 quantity leaves PL on 2nd January to reach WH on 3rd January.
- l IntraNetworkIntransitIn in aggregated view, shows the movement of total committed and actual vehicle load lines arriving at destination. For example, VLL II of 80 quantity shows in movement from PL on 3rd January to reach the WH on 4th January.

