## 0.254 Limitations :

- l Any Calendar Types other than the above mentioned are not supported.
- l CALDATA modeling is not supported in SPARQ.

Production Capacity modeling : SPARQ does not support overtime capacity. All the capacities defined for attributes 6, 7, 8, and 9 will be aggregated in SPARQ to be used as Capacity for the resource. For Overtime capacity, define alternate resources.

Production Capacity Cost modeling : Attributes 11, 12, and 13 are not supported. Regular cost defined for attribute 10 is taken as the resource cost per unit.

Attribute restrictions for Production Capacity calendars : All PatternSeqNums should have the same number of attributes for a particular calendar. There will be anomalies in the capacity if the number of attributes vary between PatternSeqNums for the same calendar.

