## 2.249 Configuration options for Agile Workbench and SPARQ Simulator

The following configurations can be made in the file SRE\_Node\_Config\_Props in &lt;PLATFORM&gt;\config\properties for the Demad Supply MDAP RMI and Agile Workbench RMI processes.

1. DEBUGLEVEL : This indicates the additional level of solver trace logs for incremental planning. It can take one of the following values:
- a. 0 : No additional logging
- b. 1 : Additional overall plan statistics
- c. 2 : Top-level demand plan information for each demand
- d. 3 : Ask-Promise model trace tog for each demand
- e. 4 : Resize log for Demand Resize, WIP Resize, or Capacity Resize
- f. 5 : Flow-level information in the trace log
- g. 6 : Profile for SKU and resource printed in addition to the Ask and Flow trace logs

Note : An additional level of debug slows down application performance.

2. PRECISION : A demand, inventory, or excess below this number is neglected during planning.
3. ALLOW\_INVENTORY\_REALLOCATION : This can take one of the following values:
3. l NONE : Inventory reallocation is not executed during planning and root-cause generation
4. l JIT : Inventory reallocation is executed during planning and root-cause generation only if:
5. o Reallocation results in planning the demand on time
6. o Not executed in delay demand mode of planning as it adversely affects performance
7. o During root-cause, inventory reallocation is always triggered as its always on JIT
4. The following four flags are used to control performance degradation due to inventory reallocation:
- a. INVENTORY\_REALLOCATION\_HORIZON :
10. l Restricts inventory reallocation triggered due to ask date on the SKU
11. l Number of days ahead of plan date when inventory reallocation must be triggered
12. l Earlier demands can benefit more from inventory reallocation than later demands
- b. INVENTORY\_REALLOCATION\_LOT\_HORIZON :
14. l Restricts inventory reallocation based on lot produce time
15. l Lots produced later than this number of days beyond plan current not be considered for inventory reallocation

