## 0.385 Note :

- l A pool must have at least one node. Do not use an arbitrary high number. A higher number does not necessarily mean that jobs run faster. Also, a larger number of nodes require more memory resources The number of nodes should be the minimum number required to run the process.
5. In the Nod e Java Options field, enter the required value.
- l Set the minimum and maximum memory allocation for each node in the pool. The default allocation is 32 MB minimum and 128 MB maximum per node. If you are not sure about the allocation to use, accept the default. You can edit the values later. For example: Xms32m -Xmx128m.
- l If you want to reserve a part of the memory that a node consumes for diagnostic purposes, add the parameter -Dsre.RESERVEDNODEMEMORY &lt;Nm&gt; , where N is the amount of memory you want to allocate (for example, -Xms64m -Xmx256m DRESERVEDNODEMEMORY -5m). If you do not specify the memory for this setting, the node uses the default value of 2 MB.
6. Select User Persistence if you configure a node pool for a job that requires specific users to be assigned to a continuous job through a role. This filters the process list and displays the available continuous jobs that can be assigned to the node pool with specific roles. To assign roles to the node pool, first select processes from Available Processes and move them to Assigned Processes . You can then select the roles from Available Roles and move them to Assigned Roles . All the assigned processes have the same set of roles assigned.

Note : If you select User Persistence , you must assign at least one of the available processes to the node pool.

7. Assign processes to the node pool by selecting them from Available Processes for the node pools other than those designated for User Persistence and moving them to Assigned Processes .

Note : Each process has one or more Node Configurations, so each process is listed as ProcessName (NodeConfiguration).

8. Click Done .

IMPORTANT : After you create a node pool, an administrator must start the node pool on the target server where it must run. You cannot start the node pool in the Process Manager.

