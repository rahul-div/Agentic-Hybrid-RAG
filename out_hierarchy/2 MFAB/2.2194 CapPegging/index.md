## 2.2194 CapPegging

This table is used to refresh data for the Capacity Pegging report.

| Column Name   | PK   | Included with     | Data Type   | Valid values               | Default value   |
|---------------|------|-------------------|-------------|----------------------------|-----------------|
| SeqNum        | 1    | ESP (LP, MAP, DT) | INTEGER     |                            |                 |
| Res           |      | ESP (LP, MAP, DT) | VARCHAR2    |                            |                 |
| Item          |      | ESP (LP, MAP, DT) | VARCHAR2    |                            |                 |
| LOC           |      | ESP (LP, MAP, DT) | VARCHAR2    |                            |                 |
| CapLoad       |      | ESP (LP, MAP, DT) | FLOAT       |                            | 0               |
| CapAvailDate  |      | ESP (LP, MAP, DT) | DATE        |                            | 1/1/1970        |
| ItemLoad      |      | ESP (LP, MAP, DT) | NUMBER      |                            | 0               |
| DmdPegQty     |      | ESP (LP, MAP, DT) | FLOAT       |                            | 0               |
| SchedQty      |      | ESP (LP, MAP, DT) | NUMBER      |                            | 0               |
| DmdItem       |      | ESP (LP, MAP, DT) | VARCHAR2    |                            |                 |
| DmdLoc        |      | ESP (LP, MAP, DT) | VARCHAR2    |                            |                 |
| Cust          |      | ESP (LP, MAP, DT) | VARCHAR2    |                            |                 |
| OrderID       |      | ESP (LP, MAP, DT) | VARCHAR2    |                            |                 |
| Priority      |      | ESP (LP, MAP, DT) | NUMBER      |                            |                 |
| DmdType       |      | ESP (LP, MAP, DT) | NUMBER      | 1,2,3,4,5,6, 7,8,9, and 10 |                 |

| Column Name     | Included with     | Data Type   | Valid values                     | Default value   |
|-----------------|-------------------|-------------|----------------------------------|-----------------|
| DmdSeqNum       | ESP (LP, MAP, DT) | INTEGER     |                                  |                 |
| DmdSchedDate    | ESP (LP, MAP, DT) | DATE        |                                  | 1/1/1970        |
| SupplyType      | ESP (LP, MAP, DT) | NUMBER      | 1,2,4,5,6,7, 8,9,10,11,1 2,13,14 |                 |
| SupplySeqNum    | ESP (LP, MAP, DT) | INTEGER     |                                  |                 |
| SchedStartDate  | ESP (LP, MAP, DT) | DATE        |                                  | 1/1/1970        |
| SchedDate       | ESP (LP, MAP, DT) | DATE        |                                  | 1/1/1970        |
| Revenue         | ESP (LP, MAP, DT) | NUMBER      |                                  | 0               |
| Margin          | ESP (LP, MAP, DT) | NUMBER      |                                  | 0               |
| WhenLoaded      | ESP (LP, MAP, DT) | DATE        |                                  | 1/1/1970        |
| Produced        | ESP (LP, MAP, DT) | NUMBER      |                                  |                 |
| DmdNeedDate     | ESP (LP, MAP, DT) | DATE        |                                  | 1/1/1970        |
| PlanCONSENDDATE | ESP (LP, MAP, DT) | DATE        |                                  | 1/1/1970        |

