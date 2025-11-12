## 0.1430 Run OPC in continuous optimization for changeover mode

Using the continuous resource logic, the multiple production families in a single bucket is loaded. In Res:ProductionFamilyChangeOverOpt, there is an option to run OPC in bucketed or continuous mode. Select option 2 to run OPC in continuous mode (Res:ProductionFamilyChangeOverOpt= 2).

Three more columns exist in the ProductionFamily table for the input to the continuous resource logic: ProductionFamily:MinProdLoad, ProductionFamily:IncProdLoad, and ProductionFamily:MaxProdLoad.

For example, if:

- l ProductionFamily:MinProdLoad = 300 units
- l ProductionFamily:IncProdLoad = 0 units
- l ProductionFamily:MaxProdLoad = 0 units
- l Daily bucket capacity = 100 units

When this family is loaded by OPC, it looks-ahead and tries to load 300 units. If OPC can load all 300 units, it starts searching for the next family to load after this. In this case ProductionFamily:MinProdLoad has been achieved. If the load in the look-ahead is only 250 units, then it starts searching for the next production family to load at the point where 250 units of load are completed. Therefore, in this case, multiple production families in the same bucket are loaded.

