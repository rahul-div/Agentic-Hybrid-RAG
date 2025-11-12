## 0.588 Define parallel dependent resources

If for any record in the ProductionStep table the ProductionStep:ProductionStep value is 3 and there is a next step defined, the production step identified by this record has parallel dependent resources. For this production step, the resource associated with a unique ProductionStep:Item, ProductionStep:Loc, and ProductionStep:ProductionMethod combination is the primary resource. The resource associated with the next record with the same ProductionStep:Item, ProductionStep:Loc, and ProductionStep:ProductionMethod combination is the parallel dependent resource.

For example, if ProductionStep:NextStepTiming of record1 is 3 and ProductionStep:StepNum is 1 and if ProductionStep:StepNum is 2 for the next record (record2) with the same ProductionStep:Item, ProductionStep:Loc, and ProductionStep:ProductionMethod combination, it means the resources of record1 and record2 are parallel dependent resources.

