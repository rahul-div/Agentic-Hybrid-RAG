## 0.1083 Deep Tree

To calculate the supply plan for scheduled receipts, you must provide the demand placed on SKUs that have subordinates in a BOM. You can either import the actual dependent demand data (into the ImpDepDmdStatic table) from an external system or have the Calculate Master Plan process generate the dependent demands (in the DepDmdStatic table) for each individual supply order.

For scheduled receipts, you must provide the load that can be placed on a particular resource. You can either import the resource load details (into the ImpResLoadDetail table) from an external system or have the Calculate Master Plan process generate the resource loads (in the ResLoadDetail table) for each individual supply order.

ESP (Deep Tree) uses the imported resource load detail rows as input, without changing or deleting them. For more information, see Match the imported resource loads to scheduled receipts. The imported resource load details are applicable only for scheduled receipts.

Data is imported into the ImpDepDmdStatic and ImpResLoadDetail tables as part of a batch process. For more information, see the Supply Chain Planning and Optimization Installation/Administration Guide .

