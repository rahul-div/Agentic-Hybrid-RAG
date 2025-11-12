## 2.2030 InvPlan

This table is used to refresh data for the Inventory Plan report.

| Column Name   |   PK | Included with     | Data Type   | Valid values   | Default value   |
|---------------|------|-------------------|-------------|----------------|-----------------|
| OptionSet     |    1 | ESP (LP, MAP, DT) | VARCHAR2    |                |                 |
| Item          |    2 | ESP (LP, MAP, DT) | VARCHAR2    |                |                 |

| Column Name   | PK   | Included with     | Data Type   | Valid values   | Default value   |
|---------------|------|-------------------|-------------|----------------|-----------------|
| Loc           | 3    | ESP (LP, MAP, DT) | VARCHAR2    |                |                 |
| StartDate     | 4    | ESP (LP, MAP, DT) | DATE        |                | 1/1/1970        |
| Dur           |      | ESP (LP, MAP, DT) | NUMBER      |                |                 |
| ProjOH        |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| SS            |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| TotSupply     |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| PlanOrder     |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| PlanArriv     |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| PlanPurch     |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| FirmArriv     |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| FirmPurch     |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| TotConsum     |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| FirmProd      |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| DaysOfInv     |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| PlanDaysOfCov |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| IndDmd        |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| DepDmd        |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| MetIndDmd     |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |

| Column Name          | PK   | Included with     | Data Type   | Valid values   | Default value   |
|----------------------|------|-------------------|-------------|----------------|-----------------|
| DistDmd              |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| TotDmd               |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| CONeedUnit           |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| FONeedUnit           |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| SupsdProjOH          |      | ESP (LP, MAP,     | FLOAT       |                | 0               |
| ConstMetDmdProjAvail |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| ConstMetDmdProjOH    |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| NetCommittedFcst     |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| NetSurplusFcst       |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| ProcessDate          |      | ESP (LP, MAP, DT) | DATE        |                | 1/1/1970        |
| FirmPlanArriv        |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| ActualIntransIn      |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| CommitIntransIn      |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |

