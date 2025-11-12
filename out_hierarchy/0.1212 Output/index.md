## 0.1212 Output

The bulk is consumed by parent SKU's based on the following:

Production Requirements volume in the LookAhead duration: After independent demand planning, parent SKUs with descending volumes of the sum of cumulative requirement in the ExcessLookAheadDur are packed out. If more than one SKU have same requirement volume inside excess look ahead duration, then it considers a SKU having highest SKUMATALLOCPARAM: PARENTPRIORITY to consume.

If after the requirements inside the ExcessLookAheadDur are exhausted, the bulk still remains, the remaining bulk considers the requirements till plan end date based on SKUMATALLOCPARAM: PARENTPRIORITY. If the parent SKUs have same priority, the prioritization is based on the ascending order of the item names.

In the absence of requirements near plan end date for all parent SKUs, if the bulk still remains, the remaining bulk supply is consumed by the parent with the highest parent priority. If the parent priorities are not set or the same priority is specified for all parents, the prioritization is based on the ascending order of the item names.

Note : In the absence of demand and resource capacity, the parent production resource is overloaded for consuming production requirements within and outside ExcessLookAheadDur.

