## 0.1470 CustOrderAttrib

| Item   | Loc    | OrderId   | ShipDate   | Attrib   | AttribType NumAttribVal   |   AttribType NumAttribVal |
|--------|--------|-----------|------------|----------|---------------------------|---------------------------|
| FG1    | PLANT1 | Order1    | 1/15/2016  | CHINA    | Priority                  |                         3 |
| FG1    | PLANT1 | Order1    | 1/15/2016  | JAPAN    | Priority                  |                         4 |
| FG1    | PLANT1 | Order2    | 1/16/2016  | CHINA    | Priority                  |                         2 |
| FG1    | PLANT1 | Order2    | 1/16/2016  | JAPAN    | Priority                  |                         1 |
| FG1    | PLANT1 | Order3    | 1/17/2016  | CHINA    | Priority                  |                         0 |
| FG1    | PLANT1 | Order3    | 1/17/2016  | JAPAN    | Priority                  |                         1 |

Based on the ProductionMethod:Attrib value and the attribute type (CustOrderAttrib:AttribType is 1 (Priority)) and the corresponding value defined in the CustOrderAttrib table, for Order 1, PROD1 is the primary path and PROD2 is the alternate path. For Order2, PROD2 is the primary path and PROD1 is the alternate path. For Order3, there is only one supply path.

