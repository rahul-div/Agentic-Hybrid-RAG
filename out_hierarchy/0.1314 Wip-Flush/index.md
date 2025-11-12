## 0.1314 Wip Flush

This feature ensures that firm supplies in all paths are consumed before planning for new supply. If this feature is enabled, when a demand is scheduled the solver searches if inventory, firm supply, or scheduled supply to plan JIT for the demand, is available in the primary path. If sufficient firm supply is unavailable, the solver searches if it is available in any path, within the specified lateness tolerance (CustOrder:MaxLateDur or FcstOrder:MaxLateDur) of the independent demand. If firm supply is available in the alternate paths, it is consumed to plan for the demand.

Deep Tree

Does not support the WIP flush feature.

