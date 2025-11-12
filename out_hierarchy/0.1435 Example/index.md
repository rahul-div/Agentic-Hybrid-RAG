## 0.1435 Example:

| PRODFAMILY   | CHGOVER PROD FAMILY   | RES                        | START DATE   | LOAD    | CHANGE OVER LOAD   | ALLOC CAP   |
|--------------|-----------------------|----------------------------|--------------|---------|--------------------|-------------|
| XX           | YY                    | Regular Size Pack Resource | 1/19/09      | 37,000  | 3,000              | 37,000      |
| XX           | YY                    | Fun Size Pack Resource     | 1/19/09      | 29,600  | 2,400              | 29,600      |
| XX           | YY                    | Family Size Pack Resource  | 1/19/09      | 64,600  | 5,400              | 66,600      |
| XX           | YY                    | Make Resource              | 1/19/09      | 131,200 | 10,800             | 133,200     |

In a continuous logic (Res:ProductionFamilyChangeOverOpt= 2 and 3), multiple production families may be loaded in the same bucket. Therefore, it is an expectation to start changeover or loading the next family in the same bucket where Make Resource has stopped its operation. In the previous case, after 131,200+10,800=142,000 units or after 1420 min.

To start changeover or loading next family at 1420, the capacity should be available for all three pack Resources. This is due to time loss deducted proportionally starting at the same point of time from all pack Resources in order to account for changeover loss on Make Resource. This is the basic parallel dependent resource logic (the next step must begin and end at the same time with the current step). However, in this case, there is no remaining capacity available for Regular Size Pack Resource and Fun Size Pack Resource in the same bucket. Therefore, it moves to the next bucket as all three pack Resources have capacity available. Due to this, you may feel that Make Resource is underutilized as it is also short of 2000 units in order to be utilized entirely.

The following section discusses the need to deduct the time loss proportionally starting at the same point of time, from all the Pack Resources.

In the previous example, the XX family was loaded on 1/19/2009. When the next family, YY, is to be loaded, it requires thorough changeover on Make Resource. Apart from the changeover on Make Resource, cleaning is required on all three Pack Resources in order to change from XX family to YY family. In this case all three Pack Resources are parallel dependent to Make Resource. Also, all three Pack Resources must be on the same timeline to start the changeover or load the family. However, Make Resource is moved ahead of time (to the next bucket) along with Regular Size Pack Resource and Fun Size Pack Resource. Therefore, Family Size Pack Resource is also moved to the next bucket in the previous case.

In such a case it is difficult to determine the resource that is underutilized (bottleneck) by capacity, Make or Pack. Since this is the floating bottleneck situation, when Make Resource is identified as a critical resource from a capacity and changeover perspective, Pack Resource should follow the constraints of Make Resource.

In the previous example, ProductionFamilyLoad:AllocCap is the capacity calculated by subtracting the changeover loss from the maximum capacity of the resource for that period of time. Though ProductionFamilyLoad on Make Resource and Family Size Pack Resource is 64,600 and 131,200 units respectively, ProductionFamilyLoad:AllocCap for both is 133,200 and 666,000 respectively (maximum capacity of the resource for period of time - changeover loss). This is done in order to follow the master plan run (the second run of Calculate Master Plan after running OPC process) that have the optimum capacities after deducting changeover. Therefore, following the master plan run will not underutilize Make Resource and Family Size Pack Resource. Refer to the exception number that is generated.

The following table summarizes the differences in the behavior of OPC between ProductionFamilyChangeOverOpt 2 and 3.

| ProductionFamilyChangeOverOpt 2                                                           | ProductionFamilyChangeOverOpt 3                                                           |
|-------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------|
| Entire plan order loading is not guaranteed.                                              | Entire plan order loading is guaranteed.                                                  |
| MinProdLoad/IncProdLoad/MaxProdLo ad is a hard constraint over entire plan order loading. | Entire plan order loading is a hard constraint over MinProdLoad/IncProdLoad/MaxProdLo ad. |

| ProductionFamilyChangeOverOpt 2                               | ProductionFamilyChangeOverOpt 3                                                                                                                                             |
|---------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Never violates Min/Inc/Max Prod Load.                         | May violate Min/Inc/Max Prod Load on account of loading entire plan order (lets you know about this by creating ResException).                                              |
| Never violates Look ahead duration while loading plan orders. | May violate LookAheadDur while loading the entire plan order if a chunk of plan order load is outside the LookAheadDur (may be a rare case if the look ahead is too short). |

