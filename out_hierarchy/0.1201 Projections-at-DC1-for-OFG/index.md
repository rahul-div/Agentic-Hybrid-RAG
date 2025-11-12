## 0.1201 Projections at DC1 for OFG

| Item   | Loc   | Projection Columns   |   01- Jan |   02- Jan |   03- Jan |   04- Jan |   05- Jan |   06- Jan |   07- Jan |   08- Jan |   09- Jan |   10- Jan |   11- Jan |   12- Jan |   13- Jan |
|--------|-------|----------------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
| OFG    | DC1   | IndDmd               |         0 |         0 |         0 |         0 |        30 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| OFG    | DC1   | MetIndDmd            |         0 |         0 |         0 |         0 |        30 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| OFG    | DC1   | SSNeedUnit           |        50 |        50 |        50 |        50 |        50 |        50 |        50 |        50 |        50 |        50 |        50 |         0 |         0 |
| OFG    | DC1   | SSSchedUnit          |        50 |        50 |        50 |        50 |        50 |        50 |        50 |        50 |        50 |        50 |        50 |         0 |         0 |
| OFG    | DC1   | TotSupply            |       100 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |         0 |
| OFG    | DC1   | ProjAvail            |        50 |        50 |        50 |        50 |        20 |        20 |        20 |        20 |        20 |        20 |        20 |        70 |        70 |
| OFG    | DC1   | ProjOH               |       100 |       100 |       100 |       100 |        70 |        70 |        70 |        70 |        70 |        70 |        70 |        70 |        70 |

- l A new incremental scenario is created with the above demands.
- l Now, user adds a new incremental demand of quantity 250 on 10th January at DC1 for NFG with SupersedeSw as 1.
- l User plans this demand by checking the available supplies to meet this incremental demand.
- l DeepTree incremental solver plans the new demand in the following way:
1. Consume 20 units of the OFG inventory at DC1.
2. Consume 50 units of the NFG inventory at DC1.
3. Consume 20 units of the NFG safety stock at DC1 (remaining 30 units are used by the base plan demand on 12th January).
4. Consume 50 units of the OFG safety stock at DC1.
5. Consume 30 units of the NFG inventory at DC2.
6. Consume 50 units of the NFG safety stock consumption at DC2.
7. Creates a new supply of 30 units.
- l The following is the status of the projections at different DCs after executing the incremental plan.

