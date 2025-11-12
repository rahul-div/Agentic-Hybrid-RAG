## 2.25 Example

Let us consider the demand for the SKUs are as follows:

| Item   | Loc   |   Demand |
|--------|-------|----------|
| Item1  | Loc1  |    20000 |
| Item1  | Loc2  |    30000 |
| Item2  | Loc1  |    10000 |
| Item2  | Loc2  |    40000 |
| Item3  | Loc1  |     5000 |
| Item3  | Loc2  |    55000 |
| Item4  | Loc1  |    25000 |
| Item4  | Loc2  |    15000 |

The rules defined for this cumulative based segmentation run are as follows:

| Rule name   |   Value | Rule boundaries   |
|-------------|---------|-------------------|
| HIGH        |      30 | 0-30%             |
| MEDIUM      |      50 | 31-50%            |
| LOW         |      90 | 51-90%            |

Since these rules do not cover the 100% of the cumulative demand, the application defines a rule called as Default with the boundary values of 91-100%. Based on these rules, the application sorts the demands in the descending order as follows:

| Item   | Loc   |   Demand |
|--------|-------|----------|
| Item3  | Loc2  |    55000 |
| Item2  | Loc2  |    40000 |
| Item1  | Loc2  |    30000 |
| Item4  | Loc1  |    25000 |
| Item1  | Loc1  |    20000 |
| Item4  | Loc2  |    15000 |
| Item2  | Loc1  |    10000 |
| Item3  | Loc1  |     5000 |

The application calculates the cumulative percentage using the formula:

Cumulative

%
# 

(Cumulative demand

/

