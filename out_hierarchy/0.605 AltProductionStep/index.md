## 0.605 AltProductionStep

| Item   | Loc     | ProductionMethod       |   StepNum | Res   | ResGroup   |   NextStepTiming |
|--------|---------|------------------------|-----------|-------|------------|------------------|
| Item1  | Plant_1 | Make_Item1_at_ Plant_1 |         1 | R3    | G3         |                1 |
| Item1  | Plant_1 | Make_Item1_at_ Plant_2 |         1 | R4    | G3         |                1 |
| Item1  | Plant_1 | Make_Item1_at_ Plant_3 |         3 | R7    | G4         |                1 |

| Item   | Loc     | ProductionMethod       |   StepNum | Res   | ResGroup   |   NextStepTiming |
|--------|---------|------------------------|-----------|-------|------------|------------------|
| Item1  | Plant_1 | Make_Item1_at_ Plant_4 |         4 | R8    | G4         |                2 |
| Item1  | Plant_1 | Make_Item1_at_ Plant_4 |         4 | R9    |            |                3 |

In the above data models, the production method Make\_Item1\_at\_Plant\_1 has parallel dependent resource groups G1and G2 and alternate groups G3 and G4. The group details are as follows:

G1= (R1, R2)

G2= (R5, R6)

G3= (R3, R4)

G4= (R7, R8)

Where, G3 is the alternate resource group to G1 with AltProductionStep:Priority as 1 and G4 is the alternate resource group to G2 with AltProductionStep:Priority as 2. Also, R9 is an alternate resource to G2 primary resource group with AltProductionStep:Priority as 3.

Let us consider that all the resources in ProductionStep and AltProductionStep have production rate as 1 and production duration as 0D. Resources R1,R2,R5,R6,R3,R4 have 10 capacity units, and resources R7, R8, and R9 have 5 capacity units.

For a demand of 20 capacity units on D1, the engine first consumes 10 capacity units from primary resource groups G1 and G2. Then, it consumes 10 capacity units from alternate resource group G3, 5 capacity units from G4 and finally 5 capacity units from R9.

