## 0.591 Define sequential resources

If for any record in the ProductionStep table the ProductionStep:NextStepTiming value is 1 and there is a next step defined, the production step identified by this record has sequential resources. For this production step, the resource associated with a unique ProductionStep:Item, ProductionStep:Loc, and ProductionStep:ProductionMethod combination is the primary resource. The resource associated with the next record with the same ProductionStep:Item, ProductionStep:Loc, and

ProductionStep:ProductionMethod combination is the sequential resource. This additional sequential resource cannot be loaded till the primary resource is completely consumed.

