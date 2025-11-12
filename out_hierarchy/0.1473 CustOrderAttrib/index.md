## 0.1473 CustOrderAttrib

| Item   | Loc    | OrderId   | ShipDate   | AttribType         | Attrib   | DateAttribVal   |   DurAttribVal |
|--------|--------|-----------|------------|--------------------|----------|-----------------|----------------|
| FG1    | PLANT1 | Order1    | 1/25/2016  | Lead time          | CHINA    | 1/1/1970        |              0 |
| FG1    | PLANT1 | Order1    | 1/25/2016  | No new supply date | CHINA    | 1/15/2016       |              0 |
| FG1    | PLANT1 | Order2    | 1/26/2016  | Lead time          | CHINA    | 1/1/1970        |           5760 |
| FG1    | PLANT1 | Order2    | 1/26/2016  | No new supply date | CHINA    | 1/16/2016       |              0 |

In the initial static data defined, the lead time of PURCH1 is 2days and the NoNewSupplyDate is 13th Jan 2016. Using the CustOrderAtrrib table values, for Order1, the lead time is set as 0 days and the NoNewSupplyDate is defined as 15th Jan 2016. For Order2, the lead time is set to 4 days and the NoNewSupplyDate is defined as 16th Jan, 2016.

SPARQ

Does not support this feature.

