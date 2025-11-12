## 0.382 Use Node Pool Summary

The Node Pool Summary tab lists each node pool defined in the system. If you are an administrator, use this tab to create and manage node pools. If you are not an administrator, you can only view the status of node pools defined in the system. You cannot change or view other options of the node pool.

Note : You cannot start a node pool in the Node Pool Summary tab. An administrator must start the node pool from the server.

The following details are displayed for each node pool.

- l Pool Name : Unique name of the pool. A node pool defines the number of nodes and the processes that run in that pool.
- l Host Name : Name of the machine where the pool is running. You can run more than one node pool from the same machine. If the node pool is not running, this is the name of the machine where the pool was last started
- l Last Heartbeat : Last time when the node pool updated its heartbeat. If the node pool is running, this should be a recent date and time.
- l Number of Nodes Defined : Number of nodes configured for the pool.
- l Number of Nodes Running : Number of nodes currently running. For a pool that is not running, the number is 0 (zero).
- l Pool Status : Pool status:
- o RUNNING : Pool is running and can accept jobs.
- o NOTRUNNING : Pool has not been started or has been shut down.
- o SHUTTINGDOWN : Pool finishes the current jobs, but accepts no more work. The status eventually changes to NOT RUNNING.

IMPORTANT : If a continuous job is running against a Node Pool, you must cancel the job to shut down the Node Pool in the Node Pool Summary tab.

You can perform the actions such as Add or Edit , View Status , and Shutdown in the Node Pool Summary.

