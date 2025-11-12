## 0.1428 Case 2

Consolidation of records if the production family is run beyond ProductionFamily:MinProdLoad (for Res: ProductionFamilyChangeOverOpt= 2 or 3).

When ProductionFamily:MinProdLoad for a particular production family is achieved, OPC chooses the next production family to load. If the same family repeats after every ProductionFamily:IncProdLoad, OPC can run till ProductionFamily:MaxProdLoad. This way, if any production family is loaded, only a single record is displayed for that particular production family instead of showing each record for ProductionFamily:MinProdLoad, ProductionFamily:IncProdLoad and ProductionFamily:MaxProdLoad.

Example:

| RES                          | PROD FAMILY   | CHANGE OVER FAMILY   | START DATE      |   LOAD |   CHANGE OVER OCCUR |   LOAD SEQ NUM |   CHANGEOVER LOAD |   ALLOC CAP |   DUR |
|------------------------------|---------------|----------------------|-----------------|--------|---------------------|----------------|-------------------|-------------|-------|
| Make Resour ce               | YY            | ZZ                   | 10/13/0 8 3:00  |  12    |                   1 |            104 |                 1 |          12 |   780 |
| Fun Size Pack Resour ce      | YY            | ZZ                   | 10/13/0 8 3:00  |   5    |                   1 |             91 |                 1 |          12 |   780 |
| Regula r Size Pack Resour ce | YY            | ZZ                   | 10/13/0 8 3:00  |   3    |                   1 |             92 |                 1 |          12 |   780 |
| Family Size Pack Resour ce   | YY            | ZZ                   | 10/13/0 8 3:00  |   4    |                   1 |             96 |                 1 |          12 |   780 |
| Family Size Pack Resour ce   | XX            | YY                   | 10/13/0 8 16:00 |   3.29 |                   1 |             97 |                 3 |           5 |   480 |
| Make Resour ce               | XX            | YY                   | 10/13/0 8 16:00 |   6    |                   1 |            105 |                 3 |           5 |   480 |
| Regula r Size Pack Resour ce | XX            | YY                   | 10/13/0 8 16:00 |   2.71 |                   1 |             93 |                 3 |           5 |   480 |
| Fun Size Pack Resour ce      | XX            | YY                   | 10/13/0 8 16:00 |   0    |                   1 |             92 |                 3 |           5 |   480 |

The YY production family is loaded on 10/13/08 3:00 am. The changeover load is 1 unit. It has performed the changeover and then loaded 10 units. This completes MinProdLoad of the YY production family at 10/13/08 14:00. At this point of time, the next family is chosen to load. It selects the same production family (YY), runs in ProductionFamily:IncProdLoad, that is, 1 unit. This completes IncProdLoad of YY production family at 10/13/08 15:00. Again a production family is selected to load. It has selected the same production family, runs in ProductionFamily:IncProdLoad, that is, 1 unit. This completes the second IncProdLoad of the YY production family at 10/13/08 16:00.

ProductionFamily:MaxProdLoad is also achieved, in this case, 12 units. Therefore, instead of showing three different set of records (in the previous example, one for ProductionFamily:MinProdLoad and two for ProductionFamily:IncProdLoad), only a single record is displayed with a load of 12 and ProductionFamilyLoad:ChangeOverLoad of 1 (for Make resource).

The next family that should be selected to load is the XX family and it has been loaded. If the same production family (YY) is chosen to load after ProductionFamily:MaxProdLoad, a changeover happens from same family to same family and a new set of records is displayed when ProductionFamily:MaxProdLoad is achieved for that family.

