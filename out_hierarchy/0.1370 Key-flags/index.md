## 0.1370 Key flags :

The following are the key flags in SRE\_NODE\_CONFIG\_PROPS for controlling this feature.

1. ALLOW\_INVENTORY\_REALLOCATION
2. l NONE : Inventory reallocation executed during planning and root-cause generation
3. l JIT : Inventory reallocation is executed during planning and root-cause generation only if:
4. o Reallocation results in planning the demand on time
5. o Not executed in delay demand mode of planning as it adversely affects performance
6. o During root-cause, inventory reallocation is always triggered as its always on JIT
2. INVENTORY\_REALLOCATION\_WIP\_ONLY
8. l Restricts inventory reallocation based on WIP and ignores inventory reallocation opportunities due to lot size excess
9. l Improved performance at a small cost to optimality
3. INVENTORY\_REALLOCATION\_HORIZON

Suppliers

KM1

KM2

KM3

KM2

Inv Profile

PROC

LT - 50

PROC

LT - 20

PROC

