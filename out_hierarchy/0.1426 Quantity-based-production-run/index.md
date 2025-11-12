## 0.1426 Quantity based production run

Due to high production rates and relatively small production run length, you have a business requirement where the production run length must be specified in discrete units rather than duration. The production run specified in discrete units rather than duration can be termed as quantity based production run. Quantity based production run works in combination with continuous resource logic, that is, Res:ProductionFamilyChangeOverOpt = 2 or 3.

The quantity based production runs are specified in ProductionFamily:MinProdLoad, ProductionFamily:IncProdLoad, and ProductionFamily:MaxProdLoad.

Res: ProductionFamilyChangeOverOpt decides the type of loading though valid values are present in both ProductionFamily: MinProdDur and ProductionFamily:MinProdLoad. It uses the appropriate value depending upon the Res:ProductionFamilyChangeOverOpt.

If Res:ProductionFamilyChangeOverOpt is 2 or 3, when you choose a production family to load, it runs for MinProdLoad (provided that sufficient load is available in look-ahead).

1. After the completion of MinProdLoad, again a production family is selected to load. If the same family is a selected to load, it runs in IncProdLoad.
2. After every IncProdLoad, a production family is selected to load. If the same family is repeated after every IncProdLoad, it can run until MaxProdLoad.
3. A production family is again selected to load after MaxProdLoad. If the same production family is selected, it runs for MinProdLoad and so on.

In the bucketed resource logic, the LookAheadDur starts at the point where MinProdLoad ends. In continuous resource logic, the start point of look-ahead is determined as follows:

- l The algorithm converts MinProdLoad to MinProdDur internally by using the bucket capacities at those instances. It derives the MinProdDur and starts SKUPlanningParam:LookAheadDur from the end point of time of MinProdDur.

If Res: ProductionFamilyChangeOverOpt = 2 or 3, and MinProdLoad specified for a production family is 0, algorithm considers MinProdLoad = Max (CalData:Avail) for the resource on which this production family is loaded. A ResException is generated for the same.

Consider the following cases in Quantity Based production runs (Res:ProductionFamilyChangeOverOpt = 2 or 3).

Case 1 Multiple set of records for a production family when the bucket is changed within the ProductionFamily:MinProdLoad (for Res:ProductionFamilyChangeOverOpt = 2 or 3).

