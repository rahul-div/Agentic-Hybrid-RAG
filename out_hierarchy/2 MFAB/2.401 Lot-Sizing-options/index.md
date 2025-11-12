## 2.401 Lot Sizing options

Note : For more information on lot-sizing heuristic, see Enterprise Supply Planning LPOPT User Guide .

The lot-sizing heuristics, available in ESP, examine the supply chain from the most downstream to most upstream (up) or most upstream to most downstream (down). The Sweep approach is a type of lotsizing.

The following variants of the sweep approach are available to perform lot-sizing:

- l Multi-sweep approach
- l Sweep up with resolves
- l Sweep down
- l Sweep with LP resolves

A combination of the LPOpt options can be used to apply a specific heuristic.

Note : Only a few combinations are tested exhaustively. The other combinations might or might not work properly.

At the least, the Lotsize method option must be set for lot-sizing to happen. You should also select a direction using the Lotsize Direction option. At this point, the sweep approach can probably deliver the best performance.

Multi-stage lot-sizing where there are lot-sized operations that feed lot-sized operations downstream, is a more complex lot-sizing scenario. This ideally requires a certain degree of coordination between the lot-sizing decisions at each of the stages in the chain. An even more complex lot-sizing scenario is when one or more no carry buffers exist between the operations.In such scenarios, the lot-sizing approaches available might fail.

The sweep approaches simply construct a lot-sized solution. They are generally not aware of the various LP objectives, which includes the infeasibilities objective. Furthermore, they are not search heuristics and they do not attempt to look for a better solution.

Common elements : Regardless of the heuristic used, the processing that is common to all approaches is as follows:

Lot-sizing follows the regular LP run; there are many variables fixed (or there can be constraints added) which is the result of solving the hierarchy of objectives. The variables must be unfixed, and any objective constraint added must be deleted.

The lot-sizing requirement itself might actually be a soft constraint. In other words, not all operation plans with lot-sizing data defined necessarily must conform to the requirements. Currently, LPOPT does not know if the requirement is soft for some operations but hard for others. Furthermore, the circumstance under which lot-sizing is to be ignored is not known.

Log file : The lotsize.log file provides a log of the actions performed by LPOpt when applying the lotsizing heuristics.

