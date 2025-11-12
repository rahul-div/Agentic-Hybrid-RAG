## 0.590 Define parallel independent resources

If for any record in the ProductionStep table the ProductionStep:NextStepTiming value is 2 and there is a next step defined, the production step identified by this record has parallel independent Resources. For this production step, the resource associated with a unique ProductionStep:Item, ProductionStep:Loc, and ProductionStep:ProductionMethod combination is the primary resource. The resource associated with the next record with the same ProductionStep:Item, ProductionStep:Loc, and ProductionStep:ProductionMethod combination is the additional resource. This additional resource can be loaded any time after the necessary input material is available.

Deep Tree Supports parallel independent resources MAP, LPOpt, SPARQ Do not support parallel independent resources

