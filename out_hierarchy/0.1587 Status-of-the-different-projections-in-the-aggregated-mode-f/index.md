## 0.1587 Status of the different projections in the aggregated mode for FG1:

| Ite   | Projection   | 01-   | 02-   | 03-   | 04-   | 05-   | 06-   | 07-   | 08-   | 09-   | 10-   | 11-   | 12-   | 13-   |
|-------|--------------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| m     | Columns      | Jan   | Jan   | Jan   | Jan   | Jan   | Jan   | Jan   | Jan   | Jan   | Jan   | Jan   | Jan   | Jan   |
| FG1   | TotDmd       | 0     | 0     | 0     | 0     | 0     | 0     | 0     | 0     | 200   | 500   | 0     | 0     | 0     |
| FG1   | TotSupply    | 1000  | 0     | 0     | 0     | 0     | 0     | 0     | 0     | 0     | 0     | 0     | 0     | 0     |

| Ite m   | Projection Columns     |   01- Jan |   02- Jan |   03- Jan |   04- Jan |   05- Jan |   06- Jan |   07- Jan |   08- Jan |   09- Jan |   10- Jan |   11- Jan |   12- Jan |   13- Jan |
|---------|------------------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
| FG1     | ProjOH                 |      1000 |      1000 |      1000 |      1000 |      1000 |      1000 |      1000 |      1000 |       800 |       300 |       300 |       300 |       300 |
| FG1     | PlanArriv              |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1     | IntraNetworkPlanAr riv |         0 |         0 |         0 |       200 |       700 |       700 |       700 |       700 |       500 |         0 |         0 |         0 |         0 |
| FG1     | TotArriv               |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1     | IntraNetworkTotArri v  |         0 |         0 |         0 |       200 |       700 |       700 |       700 |       700 |       500 |         0 |         0 |         0 |         0 |
| FG1     | PlanShip               |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1     | IntraNetworkPlanSh ip  |         0 |         0 |         0 |       200 |       700 |       700 |       700 |       700 |       500 |         0 |         0 |         0 |         0 |
| FG1     | TotShip                |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| FG1     | IntraNetworkTotShi p   |         0 |         0 |         0 |       200 |       700 |       700 |       700 |       700 |       500 |         0 |         0 |         0 |         0 |

In aggregated view, Intra Network Inventory projection shows the movement of supply from the original source to untill the supply is consumed by the independent demand at the ultimate destination.

In above case, the original source is PL where the available inventory which is moved to WH and then to DC to be consumed by the independent demand at DC. Intra Network Inventory Projections shows the movement of the first supply of 200 quantity from PL on 4th January to 8th January to be consumed by the independent demand at DC on 9th January.

Similarly, Intra Network Inventory Projections shows the movement of second supply of 500 quantity from PL on 5th January to 9th January to be consumed by the independent demand at DC on 10th January.

The above case demonstrates the Intra Network Inventory Projections behavior for Plan Ships and Plan Arrivals. Similar behavior is expected in the case of other Intra Network Inventory Projections for Rec Ships, Rec Arrivals, Firm Plan Ships, Firm Plan Arrivals, and Vehicle Load Lines.

