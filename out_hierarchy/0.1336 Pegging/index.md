## 0.1336 Pegging

| Item    | Location     | Consume Date   |   Consume Quantity | Prod Supply Type   |
|---------|--------------|----------------|--------------------|--------------------|
| WIP_FG1 | WIP_ PLANT01 | 03/14/2022     |                100 | Scheduled receipt  |

| Item    | Location   | Consume Date   |   Consume Quantity | Prod Supply Type   |
|---------|------------|----------------|--------------------|--------------------|
| WIP_FG1 | WIP_DC_ B  | 03/14/2022     |                100 | Intransit in       |

Use Case 2

When SOLVE\_WIP\_INFEASIBILITY is set to 1 (UCALTS - Unconstrained Alternate Planning), resources are made flexible and consumes available supply or capacity first on primary and then on alternate before overloading the primary for WIP planning.

Pegging - For OrderID # 2231

| Item        | Location     | Consume Date   |   Consume Quantity | Prod Supply Type   | Prod Start Date   | Prod End Date   | Prod Supplymethod                 |
|-------------|--------------|----------------|--------------------|--------------------|-------------------|-----------------|-----------------------------------|
| WIP_ FG1    | WIP_ PLANT01 | 03/14/2022     |                100 | Scheduled receipt  | 03/08/22          | 03/08/22        | PM1-WIP_FG1- at-WIP_PLANT01       |
| WIP_ INT1   | WIP_ PLANT01 | 03/08/2022     |                100 | Planned Order      | 03/08/22          | 03/08/22        | PM1-WIP_FG1- at-WIP_PLANT01       |
| WIP_ INT1_1 | WIP_ PLANT01 | 03/08/2022     |                100 | Planned Order      | 03/08/22          | 03/08/22        | PM1-WIP_FG1- at-WIP_PLANT01       |
| RM2         | WIP_ PLANT01 | 03/08/2022     |                 30 | On Hand            | 03/06/22          | 03/06/22        | Add-on-hand- RM2-at-WIP_ PLANT01  |
| RM2         | WIP_ PLANT01 | 03/08/2022     |                 70 | Planned purchase   | 03/07/22          | 03/08/22        | WIP_Supplier- RM2-at-WIP_ PLANT01 |

