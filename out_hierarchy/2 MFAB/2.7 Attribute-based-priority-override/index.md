## 2.7 Attribute based priority override :

Attribute based priority override is modeled in MFAB and ASSY stages.

For Demand1, FAB2 is preferred over FAB1 while FAB3 should not be used at MFAB stage; ASSY2 is preferred over ASSY1.

For Demand2, FAB3 is preferred over FAB1 while FAB2 should not be used at MFAB stage; Only ASSY1 should be used.

For Demand1, priority override for FAB3 should be set to 0

For Demand2, priority override for FAB2 should be set to 0 and ASSY2 should be set to 0.

In the above example, Table-1 represents the demand attribute requirements while Table-2 and Table-3 represents the supply plan attributes.

The MFAB attribute based selection in Table-1 is inherited by the Plans on Chip\_A in Table-2 and the attribute based selection of ASSY stage is added on to the plans.

Demand1 first consumes all the capacity at ASSY2 and FAB2 as that is the preference based on the attribute based override.

Demand2 first consumes all the capacity of FAB3 as that is the preference based on the attribute based override.

