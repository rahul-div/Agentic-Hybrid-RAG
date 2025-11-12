## 2.527 Wip Flush Basis Restore

After the WIP Flush objectives are solved, from a performance standpoint, at times it is beneficial to continue the solver workflow with the basis that was available before the start of the WIP flush objectives. At other times it is beneficial to continue the workflow with the basis formed by solving the last objective within the WIP flush set of objectives. The WIP Flush Basis Restore option specifies which basis to use. If the option is true, after the set of WIP flush objectives is solved, all variables that were set during WIP flush are reset, the ending inventories of specific buffers are set to a value determined by solving for WIP flush, and the solver workflow continues.

Default: True

