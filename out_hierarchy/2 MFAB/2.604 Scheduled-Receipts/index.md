## 2.604 Scheduled Receipts

The Calculate Requirement Plan process considers scheduled receipts by copying the ImpResLoadDetail and ImpDepDmdStatic table records to the ResLoadRequirement and DepDmdRequirement tables and then plan them.

If there are ImpResLoadDetail values defined for the scheduled receipts, the process does not reload the resource loads and it respects the loads provided in the ImpResLoadDetail by copying these loads into the ResLoadRequirement table.

If there are ImpDepDmdStatic values defined for the scheduled receipts, the process does not recreate the dependent demand requirements but considers and plans the dependent demands given in the ImpDepDmdStatic table by copying these loads into the DepDmdRequirement table.

