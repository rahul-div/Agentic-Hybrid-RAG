## 0.391 Shut down a node pool

You can shut down a running node pool. This action forces the pool to finish the current work. When finished, the pool does not accept new jobs. Before shutting down a running pool, you should first cancel all continuous jobs that are using the pool. Continuous jobs run under the user name Daemon. Otherwise, the pool will not shut down because the continuous job is not completed.

1. From the More Actions drop-down list, select Shutdown to end a running node pool.
2. If any continuous jobs are running against the node pool,go to the Console tab and cancel them. Otherwise, the pool cannot be shut down.

