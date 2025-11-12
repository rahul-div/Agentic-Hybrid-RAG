## 0.1427 Example :

| RES                         | PROD FAMILY   | CHANGE OVER FAMILY   | START DATE   |   LOAD |   CHANGE OVER OCCUR |   LOAD SEQ NUM |   CHANGEOVER LOAD |   ALLOC CAP |   DUR |
|-----------------------------|---------------|----------------------|--------------|--------|---------------------|----------------|-------------------|-------------|-------|
| Family Size Pack Resour ce  | XX            | YY                   | 9/3/08 20:00 |      0 |                   1 |              3 |                 3 |           1 |   240 |
| Make Resour ce              | XX            | YY                   | 9/3/08 20:00 |      1 |                   1 |              3 |                 3 |           1 |   240 |
| Regular Size Pack Resour ce | XX            | YY                   | 9/3/08 20:00 |      1 |                   1 |              3 |                 3 |           1 |   240 |

| RES                         | PROD FAMILY   | CHANGE OVER FAMILY   | START DATE   |   LOAD |   CHANGE OVER OCCUR |   LOAD SEQ NUM |   CHANGEOVER LOAD |   ALLOC CAP |   DUR |
|-----------------------------|---------------|----------------------|--------------|--------|---------------------|----------------|-------------------|-------------|-------|
| Fun Size Pack Resour        | XX            | YY                   | 9/3/08 20:00 |      0 |                   1 |              3 |                 3 |           1 |   240 |
| Regular Size Pack Resour ce | XX            |                      | 9/4/08 0:00  |      6 |                   0 |              4 |                 0 |           9 |   540 |
| Family Size Pack Resour ce  | XX            |                      | 9/4/08 0:00  |      3 |                   0 |              4 |                 0 |           9 |   540 |
| Make Resour ce              | XX            |                      | 9/4/08 0:00  |      9 |                   0 |              4 |                 0 |           9 |   540 |
| Fun Size Pack Resour ce     | YY            | XX                   | 9/4/08 9:00  |      3 |                   1 |              4 |                 3 |          10 |   780 |
| Family Size Pack Resour ce  | YY            | XX                   | 9/4/08 9:00  |      0 |                   1 |              5 |                 3 |          10 |   780 |
| Make Resour ce              | YY            | XX                   | 9/4/08 9:00  |     10 |                   1 |              5 |                 3 |          10 |   780 |
| Regular Size Pack Resour ce | YY            | XX                   | 9/4/08 9:00  |      7 |                   1 |              5 |                 3 |          10 |   780 |

The changeoverfamily of XX production family is YY and for YY it is XX. For XX,

- l MinProdLoad = 10 units
- l IncProdLoad = 1 unit
- l MaxProdLoad is = 12 units
- l Bucket duration = 1 day
- l Available units per day = 24 (CalData:Avail)

When the XX production family is loaded on 9/3/08 20:00 from the YY production family, the changeover is 3 units. The bucket duration is one day, so available units is 24 per day and changeover loss is 3 units, and 1 unit of capacity still remains in the current bucket (as XX is loaded on 9/3/08 20:00). Now OPC loads 1 unit of the XX production family. At this point of time, the bucket is exhausted and a new bucket starts on 9/4/08 0:00. As the production family load enters a new bucket, a new set of records for the XX production family is displayed on 9/4/08 0:00 within the same MinProdLoad (10 units) of the XX production family. The next production family (YY) is loaded on 9/4/08 9:00 am.

In this example, if the output displays only one record (on 9/3/08 20:00,with load = 10 and ChangeOverLoad = 3, for make resource) instead of two (9/3/08 20:00 and 9/4/08 0:00), it would appear as the bucket capacity (24 units) and will be violated in the following manner.

| RES                         | PROD FAMILY   | CHANGE OVER FAMILY   | START DATE   |   LOAD |   CHANGE OVER OCCUR |   LOAD SEQ NUM |   CHANGEOVER LOAD |   ALLOC CAP |   DUR |
|-----------------------------|---------------|----------------------|--------------|--------|---------------------|----------------|-------------------|-------------|-------|
| Family Size Pack Resour ce  | XX            | YY                   | 9/3/08 20:00 |      3 |                   1 |              3 |                 3 |          10 |   780 |
| Make Resour ce              | XX            | YY                   | 9/3/08 20:00 |     10 |                   1 |              3 |                 3 |          10 |   780 |
| Regular Size Pack Resour ce | XX            | YY                   | 9/3/08 20:00 |      7 |                   1 |              3 |                 3 |          10 |   780 |
| Fun Size Pack Resour ce     | XX            | YY                   | 9/3/08 20:00 |      0 |                   1 |              3 |                 3 |          10 |   780 |

| RES                         | PROD FAMILY   | CHANGE OVER FAMILY   | START DATE   |   LOAD |   CHANGE OVER OCCUR |   LOAD SEQ NUM |   CHANGEOVER LOAD |   ALLOC CAP |   DUR |
|-----------------------------|---------------|----------------------|--------------|--------|---------------------|----------------|-------------------|-------------|-------|
| Fun Size Pack Resour ce     | YY            | XX                   | 9/4/08 9:00  |      3 |                   1 |              4 |                 3 |          10 |   780 |
| Family Size Pack Resour ce  | YY            | XX                   | 9/4/08 9:00  |      0 |                   1 |              4 |                 3 |          10 |   780 |
| Make Resour ce              | YY            | XX                   | 9/4/08 9:00  |     10 |                   1 |              4 |                 3 |          10 |   780 |
| Regular Size Pack Resour ce | YY            | XX                   | 9/4/08 9:00  |      7 |                   1 |              4 |                 3 |          10 |   780 |

In the previous table, XX is loaded on 9/3/08 20:00. Therefore, only 4 hours are remaining in that bucket. Also, as CalData:Avail is 24 per day, 4 units of capacity are left in the bucket. However, ProductionFamilyLoad:AllocCap and ProductionFamilyLoad:Dur exceed the bucket capacity and remaining hours.

Therefore, more than one set of records is populated for a production family when the bucket is changed within the ProductionFamily:MinProdLoad.

