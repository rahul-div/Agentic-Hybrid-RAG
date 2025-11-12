## 0.1421 Additional criteria for selection of family in case of perishable items :

For perishable items, there will be additional criteria where for calculating the maximum percentage of load in production family:

- l Production families with the earliest ResloadDetail: WhenLoaded date determines which family is loaded first.
- l For the production families falling on the same WhenLoaded date, the process selects the existing criteria by considering the calculation of load as follows:

The additional criteria for calculating the maximum percentage will be to have load in the ProductionFamily: MinProdDur and minimum of SKUPlanningParam: LookAheadDur and SKUPerishableParam: ShelfLifeDur. This is because the percentage of load considered should not be more than the ShelfLifeDur for the family selection.

Once the load quantity is calculated, the existing family selection logic will continue.

Example

The production family details are as follows:

| Production Family   | Item   | Loc   |
|---------------------|--------|-------|
| F1                  | S1     | Phil  |
| F1                  | S11    | Phil  |
| F2                  | S2     | Phil  |
| F2                  | S22    | Phil  |
| F3                  | S3     | Phil  |
| F3                  | S33    | Phil  |

The load details on the resource are as follows:

| Day    |     | 3/3   | 3/3   | 3/3   | 3/3   | 3/3   | 4/3   | 4/3   | 4/3   | 5/3   | 5/3   |    |
|--------|-----|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|----|
| Family | F1  | F1    | F2    | F2    | F3    | F3    | F1    | F2    | F3    | F1    | F2    | F3 |
| SKU    | S1  | S11   | S2    | S22   | S3    | S33   | S1    | S2    | S33   | S11   | S22   | S3 |
| Load   | 100 | 150   | 75    | 100   | 125   | 50    | 75    | 80    | 75    | 25    | 70    | 75 |

Assume that the production capacity for the resource is 350 units, MinProdDur for all production families is set to 1 Day, LookAheadDur for all SKUs is set to 2 Days, and ProductionFamilyChgOver: CapacityLoss is set to 0 for all combinations of FromFamily and ToFamily.

The process selects the production families based on the ResLoadDetail: WhenLoaded date. Three families, F1, F2, and F3, are loaded on the WhenLoaded date 3/3. The process tries to prioritize the family to be loaded using Criteria 1.

Based on Criteria 1, you receive the following results:

| Date   | Family   | SKU   |   Load | Total   | Load%               |
|--------|----------|-------|--------|---------|---------------------|
| 3/3    | F1       | S1    |    100 |         |                     |
| 3/3    | F1       | S11   |    150 |         |                     |
| 3/4    | F1       | S1    |     75 |         |                     |
| 3/5    | F1       | S11   |     25 | 350     | 350/350*10 0 = 100% |
| 3/3    | F2       | S2    |     75 |         |                     |

| Date   | Family   | SKU   |   Load | Total   | Load%                 |
|--------|----------|-------|--------|---------|-----------------------|
| 3/3    | F2       | S22   |    100 |         |                       |
| 3/4    | F2       | S2    |     80 |         |                       |
| 3/5    | F2       | S22   |     70 | 325     | 325/350*10 0 = 92.85% |
| 3/3    | F3       | S3    |    125 |         |                       |
| 3/3    | F3       | S33   |     50 |         |                       |
| 3/4    | F3       | S3    |     75 |         |                       |
| 3/5    | F3       | S33   |     75 | 325     | 325/350*10 0 = 92.85% |

As the load percentage of production family F1 is equal to 100, F1 is loaded on 3/3.

The process selects the production family to be loaded on 3/4. Based on ResLoadDetails: WhenLoaded date, F2 and F3 are considered for loading. F2 and F3 both have backorders before 3/4, so the process also includes the backorders load while calculating the load percentage.

The process prioritizes the production families using Criteria 1. The percentage load of both F2 and F3 is 92.85%, so the process prioritizes them using the next criteria (that is, Criteria 2).

| Date   | Family   | SKU   |   Load | Total   | Load%                 |
|--------|----------|-------|--------|---------|-----------------------|
| 3/3    | F2       | S2    |     75 |         |                       |
| 3/3    | F2       | S22   |    100 |         |                       |
| 3/4    | F2       | S2    |     80 | 255     | 255/350*10 0 = 72.85% |
| 3/3    | F3       | S3    |    125 |         |                       |
| 3/3    | F3       | S33   |     50 |         |                       |
| 3/4    | F3       | S3    |     75 | 250     | 250/350*10 0 = 71.42% |

According to Criteria 2, as the load percentage of F2 is more than F3 within the MinProdDur, the process loads F2 on 3/4.

If at this stage, more than one production family has a load percentage greater than 100 or if there is no production family with a load percentage greater than 100, the process prioritizes them using the next criteria. According to Criteria 3, as the load on ResLoadDetail:Whenloaded (3/3) for both F2 and F3 is 175 (F2:75+100 and F3:125+50), the process prioritizes them using the next criteria (Criteria 4).

According to Criteria 4, the process loads the production families based on the alphabetical order. Therefore, F2 is loaded.

