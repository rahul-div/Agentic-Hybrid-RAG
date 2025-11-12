## 0.1221 Scenario 2

When the bulk is being consumed and parent supplies are being created, for a situation where there are multiple parents, the parent with the highest cumulative requirements will be considered first.

After the requirements inside the ExcessLookAheadDur are finished and there is bulk still remaining, the parent priorities defined in the SKUMatAllocParam table are considered for packing the remaining bulk. If same priorities are defined, the requirements are scheduled in alphabetical order.

In the use case, the parents FG1 and FG2 share the same subordinate as specified in the BOM.

