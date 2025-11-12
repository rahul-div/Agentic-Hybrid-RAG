## 0.615 SPARQ

Does not support minimum utilization.

Workaround to support minimum utilization for SPARQ is to split the resource capacity into capacity for two alternate resources. The primary with the minimum capacity required while the other with the remaining capacity. If there is a demand, SPARQ will use the minimum capacity resource and then utilize the alternate resource which will ensure minimum utilization. SPARQ cannot produce additional supply to satisfy the minimum utilization constraint like LPOPT.

