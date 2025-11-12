## 2.1929 MatPegging

This table is used to refresh data for the Material Pegging report.

| Column Name   | PK   | Included with     | Data Type   | Valid values               | Default value   |
|---------------|------|-------------------|-------------|----------------------------|-----------------|
| SeqNum        | 1    | ESP (LP, MAP, DT) | INTEGER     |                            | 0               |
| SupplyItem    |      | ESP (LP, MAP, DT) | VARCHAR2    |                            | '               |
| SupplyLoc     |      | ESP (LP, MAP, DT) | VARCHAR2    |                            | '               |
| DmdItem       |      | ESP (LP, MAP, DT) | VARCHAR2    |                            | '               |
| DmdLoc        |      | ESP (LP, MAP, DT) | VARCHAR2    |                            | '               |
| DmdNeedQty    |      | ESP (LP, MAP, DT) | FLOAT       |                            | 0               |
| DmdNeedDate   |      | ESP (LP, MAP, DT) | DATE        |                            | 1/1/1970        |
| DmdPegQty     |      | ESP (LP, MAP, DT) | FLOAT       |                            | 0               |
| DmdSeqNum     |      | ESP (LP, MAP, DT) | INTEGER     |                            |                 |
| SupplyPegQty  |      | ESP (LP, MAP, DT) | FLOAT       |                            | 0               |
| Cust          |      | ESP (LP, MAP, DT) | VARCHAR2    |                            |                 |
| Priority      |      | ESP (LP, MAP, DT) | NUMBER      |                            |                 |
| DmdType       |      | ESP (LP, MAP, DT) | NUMBER      | 1,2,3,4,5,6, 7,8,9, and 10 |                 |
| RelatedSeqNum |      | ESP (LP, MAP, DT) | NUMBER      |                            |                 |
| OrderID       |      | ESP (LP, MAP, DT) | VARCHAR2    |                            |                 |

| Column Name           | PK   | Included with     | Data Type   | Valid values                     | Default value   |
|-----------------------|------|-------------------|-------------|----------------------------------|-----------------|
| DmdSchedDate          |      | ESP (LP, MAP, DT) | DATE        |                                  | 1/1/1970        |
| SchedQty              |      | ESP (LP, MAP, DT) | NUMBER      |                                  | 0               |
| SupplyType            |      | ESP (LP, MAP, DT) | NUMBER      | 1,2,4,5,6,7, 8,9,10,11,1 2,13,14 |                 |
| SupplySeqNum          |      | ESP (LP, MAP, DT) | INTEGER     |                                  | 0               |
| SchedStartDate        |      | ESP (LP, MAP, DT) | DATE        |                                  | 1/1/1970        |
| SchedDate             |      | ESP (LP, MAP, DT) | DATE        |                                  | 1/1/1970        |
| SupplyAvailDate       |      | ESP (LP, MAP, DT) | DATE        |                                  | 1/1/1970        |
| LateByDays            |      | ESP (LP, MAP, DT) | NUMBER      |                                  |                 |
| MaxLateDur            |      | ESP (LP, MAP, DT) | NUMBER      |                                  |                 |
| LatenessToleranceDate |      | ESP (LP, MAP, DT) | DATE        |                                  | 1/1/1970        |
| SchedStatus           |      | ESP (LP, MAP, DT) | NUMBER      |                                  |                 |
| Revenue               |      | ESP (LP, MAP, DT) | NUMBER      |                                  | 0               |
| Margin                |      | ESP (LP, MAP, DT) | NUMBER      |                                  | 0               |
| ProductionCost        |      | ESP (LP, MAP, DT) | FLOAT       |                                  | 0               |
| SourcingCost          |      | ESP (LP, MAP, DT) | FLOAT       |                                  | 0               |
| InhandlingCost        |      | ESP (LP, MAP, DT) | FLOAT       |                                  | 0               |
| OuthandlingCost       |      | ESP (LP, MAP, DT) | FLOAT       |                                  | 0               |

| Column Name     | PK   | Included with     | Data Type   | Valid values   | Default value   |
|-----------------|------|-------------------|-------------|----------------|-----------------|
| InvCarryingCost |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| PurchCost       |      | ESP (LP, MAP, DT) | FLOAT       |                | 0               |
| CalcRevenue     |      | ESP (LP, MAP, DT) | NUMBER      |                | 0               |
| CalcMargin      |      | ESP (LP, MAP, DT) | NUMBER      |                | 0               |
| DmdGroup        |      | ESP (LP, MAP, DT) | VARCHAR2    |                |                 |
| Type            |      | ESP (LP, MAP, DT) | NUMBER      |                |                 |

