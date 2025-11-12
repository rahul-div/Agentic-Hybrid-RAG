## 0.600 Notes :

- l If there is more than one resource in a group, define a group name for them.
- l Specify the primary resource groups in the ProductionStep table and alternate resource groups in the AltProductionStep table.

Example : Consider an operation that requires a Handler and a Tester to perform a task in a semiconductor plant. There are two groups with (Tester1, Handler1) in primary group and (Tester2, Handler2) in the alternate resource group. The capacity units of the two groups is given below:

Tester1= 0 capacity units, Handler1= 100 capacity units

Tester2= 50 capacity units, Handler2= 50 capacity units

For a demand of 50 units that needs 50 capacity units, the solver considers the alternate group (Handler2, Tester2) instead of the primary group (Handler1, Tester1) as Tester1 has 0 capacity units, which means it is unavailable. So, the primary group (Handler1, Tester1) remains unutilized and the alternate group (Handler2, Tester2) is fully utilized.

With alternate resource groups, it is not necessary to create multiple production methods, rather use a single production method and attach multiple primary resource groups in ProductionStep with corresponding alternate resource groups defined in AltProductionStep. If there are multiple alternate resource groups in AltProductionStep for a primary resource group, then AltProductionStep:Priority is used to decide the alternate resource group that must be consumed first. The lower the priority number of the alternate resource group, the higher is the rank. If an alternate resource group has three resources R3,R4,R5 and with 1,2,3 as priority respectively, the solver considers the largest of (1,2,3) as the priority of the alternate resource group.

