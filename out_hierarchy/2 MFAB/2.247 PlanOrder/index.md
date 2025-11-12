## 2.247 PlanOrder

| ITE M   | LOC   | NEEDDAT E   | STARTDAT E   | SCHEDDAT E   | QT Y          |   COVDURSCHEDDA TE |   SEQNU M HEADERSEQNU |
|---------|-------|-------------|--------------|--------------|---------------|--------------------|-----------------------|
| FG      | A     | 4/28/2022   | 4/26/2022    | 4/28/2022    | 500 4/28/2022 |                  1 |                     1 |
| FG      | A     | 4/28/2022   | 4/24/2022    | 4/27/2022    | 525 4/28/2022 |                  7 |                     1 |

PlanArrival - The above logic is also applicable for creation of the plan arrival.

| ITE   | SOUR   | DES   | SCHEDSHIPD    | SCHEDARRIVD   | QT    | SEQNU   | HEADERSEQN   | COVDURSCHEDD   |
|-------|--------|-------|---------------|---------------|-------|---------|--------------|----------------|
| M FG  | CE A   | T B   | ATE 4/28/2022 | ATE 4/29/2022 | Y 500 | M 1     | UM 1         | ATE 4/29/2022  |
| FG    | A      | B     | 4/28/2022     | 4/29/2022     | 500   | 7       | 1            | 4/29/2022      |
| FG    | B      | C     | 4/29/2022     | 4/30/2022     | 500   | 1       | 1            | 4/30/2022      |
| FG    | B      | C     | 4/29/2022     | 4/30/2022     | 500   | 7       | 1            | 4/30/2022      |

