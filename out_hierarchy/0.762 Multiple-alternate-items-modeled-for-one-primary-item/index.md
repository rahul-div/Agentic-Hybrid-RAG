## 0.762 Multiple alternate items modeled for one primary item

When multiple alternate items supersession records exists, it considers AltItemPriority. If AltItemPriority is same for more than one record, then it goes by AltItem name in the ascending order for consistency.

1. Ascending order Supersession:AltItemPriority
2. Ascending order Supersession:AltItem
3. If same priority is assigned to multiple supersession records which are determined as circular with FG2 and obsolete with FG3, then obsolete supersession is considered first while consuming the WIPs of FG3 for the demand of FG1.

