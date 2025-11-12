## 0.1165 SPARQ

Fair Share in SPARQ can be set using the NUMSLICES configuration in SRE\_NODE\_CONFIG\_PROPS. During the order by order planning, SPARQ splits the demand into multiple demand asks specified by this parameter. All the demand asks in the first slice with equal priority will be planned first before planning the demand asks in the second slice. This enables fair share of supply to the demands within the same priority.

