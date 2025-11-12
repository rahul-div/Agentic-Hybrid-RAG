## 0.604 AltProductionStep

| Item   | Loc     | ProductionMethod       |   StepNum | Res   | ResGroup   |   NextStepTiming |
|--------|---------|------------------------|-----------|-------|------------|------------------|
| Item1  | Plant_1 | Make_Item1_at_ Plant_1 |         1 | R3    | G2         |                1 |
| Item1  | Plant_1 | Make_Item1_at_ Plant_1 |         1 | R4    | G2         |                1 |

| Item   | Loc     | ProductionMethod       |   StepNum | Res   | ResGroup   |   NextStepTiming |
|--------|---------|------------------------|-----------|-------|------------|------------------|
| Item1  | Plant_1 | Make_Item1_at_ Plant_1 |         2 | R4    | G3         |                2 |
| Item1  | Plant_1 | Make_Item1_at_ Plant_1 |         2 | R5    | G3         |                2 |
| Item1  | Plant_1 | Make_Item1_at_ Plant_1 |         2 | R6    | G3         |                2 |

In the above data models, there is one primary group G1 and two alternate groups G2 and G3 with priority 1 and 2 respectively. The groups details are as follows:

G1= (R1,R2)

G2= (R2,R3)

G3= (R4, R5, R6)

While planning a demand, if there is shortage of capacity in any of the resources in G1, based on priority, the solver substitutes G1 with G2 first (priority is 1) and then with G3.

Scenario 2 ProductionStep

| Item   | Loc     | ProductionMethod       |   StepNum | Res   | ResGroup   |   NextStepTiming |
|--------|---------|------------------------|-----------|-------|------------|------------------|
| Item1  | Plant_1 | Make_Item1_at_ Plant_1 |         1 | R1    | G1         |                3 |
| Item1  | Plant_1 | Make_Item1_at_ Plant_1 |         2 | R2    | G1         |                3 |
| Item1  | Plant_1 | Make_Item1_at_ Plant_1 |         3 | R5    | G2         |                3 |
| Item1  | Plant_1 | Make_Item1_at_ Plant_1 |         4 | R6    | G2         |                3 |

